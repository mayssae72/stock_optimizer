from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import RESULTS_DIR

logger = logging.getLogger(__name__)

LEGACY_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "stock_optimization_prod" / "reports" / "output"
LEGACY_MODEL_RESULTS = Path(__file__).resolve().parents[2] / "results" / "all_models_results.csv"


def _read_csv_safe(path: Path, expected_columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=expected_columns)
    try:
        return pd.read_csv(path)
    except Exception:  # pragma: no cover
        logger.exception("Failed reading %s", path)
        return pd.DataFrame(columns=expected_columns)


def load_results() -> dict[str, pd.DataFrame]:
    predictions = _read_csv_safe(
        RESULTS_DIR / "predictions_m1.csv",
        ["article_id", "mois_predit", "qty_predicted", "flag"],
    )
    if predictions.empty:
        # fallback to any prediction file
        files = sorted(RESULTS_DIR.glob("predictions_*.csv"))
        if files:
            predictions = _read_csv_safe(files[-1], ["article_id", "mois_predit", "qty_predicted", "flag"])

    stock = _read_csv_safe(
        RESULTS_DIR / "stock_recommendations.csv",
        [
            "article_id",
            "abc_class",
            "stock_actuel",
            "qty_predicted",
            "reorder_point",
            "EOQ",
            "qty_to_order",
            "decision",
        ],
    )
    suppliers = _read_csv_safe(
        RESULTS_DIR / "supplier_recommendations.csv",
        ["article_id", "fournisseur_recommande", "score_confiance"],
    )
    models = _read_csv_safe(
        RESULTS_DIR / "all_models_results.csv",
        ["Model", "MAE", "RMSE", "R2", "MAPE", "WMAPE"],
    )
    abc = _read_csv_safe(
        RESULTS_DIR / "abc_classification.csv",
        ["article_id", "qty_sold_total", "cum_share", "abc_class", "z_value", "lead_time_days"],
    )
    walk_forward = _read_csv_safe(
        RESULTS_DIR / "walk_forward_results.csv",
        ["target_month", "MAE", "WMAPE", "Bias"],
    )

    data = {
        "predictions": predictions,
        "stock": stock,
        "suppliers": suppliers,
        "models": models,
        "abc": abc,
        "walk_forward": walk_forward,
    }
    if (
        data["predictions"].empty
        and data["stock"].empty
        and data["suppliers"].empty
        and LEGACY_OUTPUT_DIR.exists()
    ):
        logger.info("No local results found. Loading fallback data from %s", LEGACY_OUTPUT_DIR)
        fallback = _load_legacy_results(LEGACY_OUTPUT_DIR)
        for key, value in fallback.items():
            if key in data and data[key].empty:
                data[key] = value

    if data["models"].empty and LEGACY_MODEL_RESULTS.exists():
        data["models"] = _read_csv_safe(
            LEGACY_MODEL_RESULTS,
            ["Model", "MAE", "RMSE", "R2", "MAPE", "WMAPE"],
        )
    return data


def _load_legacy_results(legacy_dir: Path) -> dict[str, pd.DataFrame]:
    report_files = sorted(legacy_dir.glob("order_report_*.csv"))
    if not report_files:
        return {
            "predictions": pd.DataFrame(columns=["article_id", "mois_predit", "qty_predicted", "flag"]),
            "stock": pd.DataFrame(columns=["article_id", "abc_class", "stock_actuel", "qty_predicted", "reorder_point", "EOQ", "qty_to_order", "decision"]),
            "suppliers": pd.DataFrame(columns=["article_id", "fournisseur_recommande", "score_confiance"]),
            "abc": pd.DataFrame(columns=["article_id", "qty_sold_total", "cum_share", "abc_class", "z_value", "lead_time_days"]),
            "walk_forward": pd.DataFrame(columns=["target_month", "MAE", "WMAPE", "Bias"]),
        }

    report = pd.read_csv(report_files[-1])
    report["article_id"] = report.get("article_id", pd.Series(dtype=str)).astype(str)
    report["forecast_qty"] = pd.to_numeric(report.get("forecast_qty", 0), errors="coerce").fillna(0.0)
    report["stock_on_hand"] = pd.to_numeric(report.get("stock_on_hand", 0), errors="coerce").fillna(0.0)
    report["reorder_point"] = pd.to_numeric(report.get("reorder_point", 0), errors="coerce").fillna(0.0)
    report["order_qty"] = pd.to_numeric(report.get("order_qty", 0), errors="coerce").fillna(0.0)
    report["lead_time_days"] = pd.to_numeric(report.get("lead_time_days", 30), errors="coerce").fillna(30.0)
    report["reliability_score"] = pd.to_numeric(report.get("reliability_score", 0), errors="coerce").fillna(0.0)
    report["need_order"] = report.get("need_order", False).astype(str).str.lower().isin({"true", "1", "yes"})

    predicted_month = str(report.get("forecast_month", pd.Series([""])).iloc[0]) if not report.empty else ""

    predictions = pd.DataFrame(
        {
            "article_id": report["article_id"],
            "mois_predit": predicted_month,
            "qty_predicted": report["forecast_qty"],
            "flag": "",
        }
    )

    stock = pd.DataFrame(
        {
            "article_id": report["article_id"],
            "abc_class": report.get("abc_class", "C"),
            "stock_actuel": report["stock_on_hand"],
            "qty_predicted": report["forecast_qty"],
            "reorder_point": report["reorder_point"],
            "EOQ": report["order_qty"],  # fallback approximation from legacy order quantity
            "qty_to_order": report["order_qty"],
            "decision": report["need_order"].map({True: "COMMANDER", False: "OK"}),
        }
    )

    suppliers = pd.DataFrame(
        {
            "article_id": report["article_id"],
            "fournisseur_recommande": report.get("supplier_name", report.get("supplier_id", "NO_SUPPLIER")),
            "score_confiance": report["reliability_score"],
        }
    )

    abc_base = report[["article_id", "abc_class", "forecast_qty", "lead_time_days"]].copy()
    abc_base = abc_base.sort_values("forecast_qty", ascending=False).reset_index(drop=True)
    total = float(abc_base["forecast_qty"].sum())
    abc_base["cum_share"] = abc_base["forecast_qty"].cumsum() / (total + 1e-6)
    abc_base["qty_sold_total"] = abc_base["forecast_qty"]
    abc_base["z_value"] = abc_base["abc_class"].map({"A": 1.96, "B": 1.65, "C": 1.28}).fillna(1.28)
    abc = abc_base[["article_id", "qty_sold_total", "cum_share", "abc_class", "z_value", "lead_time_days"]]

    return {
        "predictions": predictions,
        "stock": stock,
        "suppliers": suppliers,
        "abc": abc,
        "walk_forward": pd.DataFrame(columns=["target_month", "MAE", "WMAPE", "Bias"]),
    }


def dashboard_kpis(data: dict[str, pd.DataFrame]) -> dict[str, float]:
    predictions = data["predictions"]
    stock = data["stock"]
    abc = data["abc"]

    to_order = float((stock.get("decision", pd.Series(dtype=str)) == "COMMANDER").sum()) if not stock.empty else 0.0
    total_order_qty = float(pd.to_numeric(stock.get("qty_to_order", 0), errors="coerce").fillna(0.0).sum()) if not stock.empty else 0.0
    total_pred = float(pd.to_numeric(predictions.get("qty_predicted", 0), errors="coerce").fillna(0.0).sum()) if not predictions.empty else 0.0

    abc_counts = abc["abc_class"].value_counts().to_dict() if not abc.empty and "abc_class" in abc.columns else {}
    return {
        "articles_predits": float(len(predictions)),
        "demande_totale_predite": total_pred,
        "articles_a_commander": to_order,
        "quantite_totale_a_commander": total_order_qty,
        "abc_A": float(abc_counts.get("A", 0)),
        "abc_B": float(abc_counts.get("B", 0)),
        "abc_C": float(abc_counts.get("C", 0)),
    }
