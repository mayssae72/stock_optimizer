from __future__ import annotations

from flask import Blueprint, render_template

from app.services import dashboard_kpis, load_results


dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
@dashboard_bp.route("/dashboard")
def dashboard() -> str:
    data = load_results()
    kpis = dashboard_kpis(data)
    abc_df = data["abc"]

    abc_counts = {"A": 0, "B": 0, "C": 0}
    if not abc_df.empty and "abc_class" in abc_df.columns:
        counts = abc_df["abc_class"].value_counts().to_dict()
        abc_counts = {k: int(counts.get(k, 0)) for k in ["A", "B", "C"]}

    alerts = []
    stock_df = data["stock"]
    if not stock_df.empty and "decision" in stock_df.columns:
        to_order = stock_df[stock_df["decision"] == "COMMANDER"].copy()
        if not to_order.empty:
            alerts.append(f"{len(to_order)} articles sous le point de commande.")
        rare_count = 0
        pred_df = data["predictions"]
        if not pred_df.empty and "flag" in pred_df.columns:
            rare_count = int(pred_df["flag"].astype(str).str.contains("rare").sum())
        if rare_count:
            alerts.append(f"{rare_count} articles rares detectes (intermittents).")

    return render_template(
        "dashboard.html",
        kpis=kpis,
        abc_counts=abc_counts,
        alerts=alerts,
    )

