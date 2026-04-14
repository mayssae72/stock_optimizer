from __future__ import annotations

from pathlib import Path

import pandas as pd
from flask import Blueprint, render_template, request

from app.services import load_results
from config import DATA_DIR


predictions_bp = Blueprint("predictions", __name__)


@predictions_bp.route("/predictions")
def predictions() -> str:
    data = load_results()
    pred_df = data["predictions"].copy()
    if pred_df.empty:
        return render_template(
            "predictions.html",
            predictions=[],
            chart_labels=[],
            chart_values=[],
            selected_article=None,
            rare_count=0,
        )

    pred_df["article_id"] = pred_df["article_id"].astype(str)
    pred_df["qty_predicted"] = pd.to_numeric(pred_df["qty_predicted"], errors="coerce").fillna(0.0)
    pred_df = pred_df.sort_values("qty_predicted", ascending=False)

    selected_article = request.args.get("article_id", str(pred_df.iloc[0]["article_id"]))
    selected_article = str(selected_article)

    monthly_path = DATA_DIR / "df_monthly.csv"
    chart_labels: list[str] = []
    chart_values: list[float] = []
    if monthly_path.exists():
        hist = pd.read_csv(monthly_path)
        hist["article_id"] = hist["article_id"].astype(str)
        hist["month"] = pd.to_datetime(hist["month"], errors="coerce")
        hist["qty_sold"] = pd.to_numeric(hist["qty_sold"], errors="coerce").fillna(0.0)
        series = hist[hist["article_id"] == selected_article].sort_values("month").tail(18)
        chart_labels = [d.strftime("%Y-%m") for d in series["month"].dropna().tolist()]
        chart_values = series["qty_sold"].tolist()

        pred_row = pred_df[pred_df["article_id"] == selected_article].head(1)
        if not pred_row.empty:
            pred_month = str(pred_row.iloc[0]["mois_predit"])
            chart_labels.append(pred_month)
            chart_values.append(float(pred_row.iloc[0]["qty_predicted"]))

    rare_count = int(pred_df["flag"].astype(str).str.contains("rare").sum()) if "flag" in pred_df.columns else 0

    return render_template(
        "predictions.html",
        predictions=pred_df.to_dict(orient="records"),
        chart_labels=chart_labels,
        chart_values=chart_values,
        selected_article=selected_article,
        rare_count=rare_count,
    )

