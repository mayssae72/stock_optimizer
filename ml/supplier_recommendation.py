from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from config import BUSINESS_CONFIG
from ml.contracts import ensure_columns, ensure_non_empty

logger = logging.getLogger(__name__)


def _minmax_inverse(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    vmax = float(series.max())
    vmin = float(series.min())
    if np.isclose(vmax, vmin):
        return pd.Series(np.ones(len(series), dtype=float), index=series.index)
    return (vmax - series) / (vmax - vmin)


def _minmax_direct(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    vmax = float(series.max())
    vmin = float(series.min())
    if np.isclose(vmax, vmin):
        return pd.Series(np.ones(len(series), dtype=float), index=series.index)
    return (series - vmin) / (vmax - vmin)


def _resolve_weights(weights: dict[str, float] | None) -> tuple[float, float, float]:
    base_weights = weights or BUSINESS_CONFIG["supplier_weights"]
    w_price = float(base_weights.get("unit_price", 0.40))
    w_lead = float(base_weights.get("lead_time_days", 0.35))
    w_service = float(base_weights.get("service_rate", 0.25))
    total = w_price + w_lead + w_service
    if total <= 0:
        raise ValueError("Supplier weights must have a positive sum.")
    return w_price / total, w_lead / total, w_service / total


def score_suppliers(supplier_offers: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    ensure_columns(supplier_offers, ["article_id", "supplier_id", "unit_price", "lead_time_days", "service_rate"], "supplier_offers")
    ensure_non_empty(supplier_offers, "supplier_offers")

    w_price, w_lead, w_service = _resolve_weights(weights)

    offers = supplier_offers.copy()
    offers["article_id"] = offers["article_id"].astype(str)
    offers["supplier_id"] = offers["supplier_id"].astype(str)
    offers["unit_price"] = pd.to_numeric(offers["unit_price"], errors="coerce").fillna(0.0).clip(lower=0.0)
    offers["lead_time_days"] = pd.to_numeric(offers["lead_time_days"], errors="coerce").fillna(0.0).clip(lower=0.0)
    offers["service_rate"] = pd.to_numeric(offers["service_rate"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)

    scored_chunks: list[pd.DataFrame] = []
    for _, group in offers.groupby("article_id"):
        chunk = group.copy()
        chunk["score_unit_price"] = _minmax_inverse(chunk["unit_price"])
        chunk["score_lead_time"] = _minmax_inverse(chunk["lead_time_days"])
        chunk["score_service"] = _minmax_direct(chunk["service_rate"])
        chunk["score_confiance"] = (
            w_price * chunk["score_unit_price"]
            + w_lead * chunk["score_lead_time"]
            + w_service * chunk["score_service"]
        )
        scored_chunks.append(chunk)

    scored = pd.concat(scored_chunks, ignore_index=True) if scored_chunks else offers
    return scored


def recommend_best_suppliers(supplier_offers: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    scored = score_suppliers(supplier_offers, weights=weights)
    best = (
        scored.sort_values(
            by=["article_id", "score_confiance", "service_rate", "unit_price"],
            ascending=[True, False, False, True],
        )
        .groupby("article_id", as_index=False)
        .head(1)
    )
    out = best[["article_id", "supplier_id", "score_confiance"]].rename(
        columns={"supplier_id": "fournisseur_recommande"}
    )
    logger.info("Supplier recommendation completed | rows=%s", len(out))
    return out
