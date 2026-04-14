from __future__ import annotations

import pandas as pd
from flask import Blueprint, render_template

from app.services import load_results


stock_bp = Blueprint("stock", __name__)


@stock_bp.route("/stock")
def stock() -> str:
    data = load_results()
    stock_df = data["stock"].copy()
    if stock_df.empty:
        return render_template(
            "stock.html",
            rows=[],
            to_order_count=0,
            total_qty_order=0.0,
            chart_labels=[],
            chart_stock=[],
            chart_reorder=[],
        )

    for col in ["stock_actuel", "reorder_point", "qty_to_order"]:
        stock_df[col] = pd.to_numeric(stock_df.get(col, 0), errors="coerce").fillna(0.0)
    stock_df["article_id"] = stock_df["article_id"].astype(str)
    stock_df = stock_df.sort_values(["decision", "abc_class", "qty_to_order"], ascending=[True, True, False])

    to_order = stock_df[stock_df["decision"] == "COMMANDER"].copy()
    to_order_count = int(len(to_order))
    total_qty_order = float(to_order["qty_to_order"].sum()) if not to_order.empty else 0.0

    top = stock_df.sort_values("reorder_point", ascending=False).head(15)
    chart_labels = top["article_id"].tolist()
    chart_stock = top["stock_actuel"].tolist()
    chart_reorder = top["reorder_point"].tolist()

    return render_template(
        "stock.html",
        rows=stock_df.to_dict(orient="records"),
        to_order_count=to_order_count,
        total_qty_order=total_qty_order,
        chart_labels=chart_labels,
        chart_stock=chart_stock,
        chart_reorder=chart_reorder,
    )

