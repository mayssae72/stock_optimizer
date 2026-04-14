from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config import BUSINESS_CONFIG
from ml.contracts import coerce_numeric_columns, ensure_columns, ensure_non_empty

logger = logging.getLogger(__name__)


def compute_safety_stock(z_value: float, rolling_std_3m: float, lead_time_days: float) -> float:
    lead_time_days = max(float(lead_time_days), 0.0)
    return float(z_value) * float(rolling_std_3m) * np.sqrt(lead_time_days / 30.0)


def compute_reorder_point(qty_predicted: float, lead_time_days: float, safety_stock: float) -> float:
    lead_time_months = max(float(lead_time_days), 0.0) / 30.0
    return float(qty_predicted) * lead_time_months + float(safety_stock)


def compute_eoq(annual_demand: float, order_cost: float, holding_cost: float) -> float:
    annual_demand = max(float(annual_demand), 0.0)
    order_cost = max(float(order_cost), 0.0)
    holding_cost = max(float(holding_cost), 1e-6)
    return float(np.sqrt((2.0 * annual_demand * order_cost) / holding_cost))


def optimize_stock_levels(
    prediction_df: pd.DataFrame,
    last_features_df: pd.DataFrame,
    abc_df: pd.DataFrame,
    last_real_stock: pd.DataFrame | None = None,
    order_cost: float | None = None,
    holding_cost: float | None = None,
) -> pd.DataFrame:
    ensure_columns(prediction_df, ["article_id", "qty_predicted"], "prediction_df")
    ensure_columns(last_features_df, ["article_id", "rolling_std_3m", "stock_calc"], "last_features_df")
    ensure_columns(abc_df, ["article_id", "abc_class", "z_value", "lead_time_days"], "abc_df")
    ensure_non_empty(prediction_df, "prediction_df")
    ensure_non_empty(last_features_df, "last_features_df")
    ensure_non_empty(abc_df, "abc_df")

    order_cost = float(order_cost if order_cost is not None else BUSINESS_CONFIG["default_order_cost"])
    holding_cost = float(holding_cost if holding_cost is not None else BUSINESS_CONFIG["default_holding_cost"])

    pred = prediction_df.copy()
    feat = last_features_df.copy()
    abc = abc_df.copy()
    for frame in [pred, feat, abc]:
        frame["article_id"] = frame["article_id"].astype(str)

    merged = pred.merge(feat[["article_id", "rolling_std_3m", "stock_calc"]], on="article_id", how="left")
    merged = merged.merge(abc[["article_id", "abc_class", "z_value", "lead_time_days"]], on="article_id", how="left")

    merged = coerce_numeric_columns(merged, ["qty_predicted", "rolling_std_3m"], "merged_stock", fill_value=0.0, clip_lower=0.0)
    merged = coerce_numeric_columns(merged, ["stock_calc"], "merged_stock", fill_value=0.0)
    merged = coerce_numeric_columns(merged, ["z_value"], "merged_stock", fill_value=1.65)
    merged = coerce_numeric_columns(merged, ["lead_time_days"], "merged_stock", fill_value=14.0, clip_lower=0.0)
    merged["abc_class"] = merged["abc_class"].fillna("C")

    lead_time_months = merged["lead_time_days"] / 30.0

    # Si qty_predicted == 0 : pas de stock de sécurité, pas de commande
    zero_demand_mask = merged["qty_predicted"] <= 0.0
    merged["safety_stock"] = np.where(
        zero_demand_mask,
        0.0,
        merged["z_value"] * merged["rolling_std_3m"] * np.sqrt(lead_time_months),
    )
    merged["reorder_point"] = np.where(
        zero_demand_mask,
        0.0,
        merged["qty_predicted"] * lead_time_months + merged["safety_stock"],
    )

    merged["annual_demand"] = merged["qty_predicted"] * 12.0
    merged["EOQ"] = np.sqrt((2.0 * merged["annual_demand"].clip(lower=0.0) * order_cost) / max(holding_cost, 1e-6))
    # Utiliser le dernier stock réel de article_stock si disponible, sinon fallback sur stock_calc
    if last_real_stock is not None and not last_real_stock.empty:
        last_real_stock = last_real_stock.copy()
        last_real_stock["article_id"] = last_real_stock["article_id"].astype(str)
        merged = merged.merge(last_real_stock[["article_id", "stock_reel"]], on="article_id", how="left")
        merged["stock_actuel"] = pd.to_numeric(merged["stock_reel"], errors="coerce").fillna(
            pd.to_numeric(merged["stock_calc"], errors="coerce").fillna(0.0)
        )
    else:
        merged["stock_actuel"] = merged["stock_calc"]

    # Forcer décision OK et qty=0 si quantité prédite est 0, quelle que soit la classe ABC
    merged["decision"] = np.where(
        zero_demand_mask,
        "OK",
        np.where(merged["stock_actuel"] < merged["reorder_point"], "COMMANDER", "OK"),
    )
    merged["qty_to_order"] = np.where(merged["decision"] == "COMMANDER", np.ceil(merged["EOQ"]), 0.0)

    cols = [
        "article_id",
        "abc_class",
        "stock_actuel",
        "qty_predicted",
        "rolling_std_3m",
        "z_value",
        "lead_time_days",
        "safety_stock",
        "reorder_point",
        "EOQ",
        "qty_to_order",
        "decision",
    ]
    out = merged[cols].sort_values(["decision", "abc_class", "qty_to_order"], ascending=[True, True, False]).reset_index(drop=True)
    logger.info("Stock optimization completed | rows=%s | to_order=%s", len(out), int((out["decision"] == "COMMANDER").sum()))
    return out