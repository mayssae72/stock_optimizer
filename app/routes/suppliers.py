from __future__ import annotations

from pathlib import Path

import pandas as pd
from flask import Blueprint, render_template

from app.services import load_results
from config import DATA_DIR
from ml.supplier_recommendation import score_suppliers


suppliers_bp = Blueprint("suppliers", __name__)


@suppliers_bp.route("/suppliers")
def suppliers() -> str:
    data = load_results()
    rec_df = data["suppliers"].copy()
    rec_df["article_id"] = rec_df.get("article_id", pd.Series(dtype=str)).astype(str)
    rec_rows = rec_df.to_dict(orient="records")

    offers_path = DATA_DIR / "supplier_offers.csv"
    scored_rows: list[dict] = []
    if offers_path.exists():
        offers = pd.read_csv(offers_path)
        scored = score_suppliers(offers)
        scored_rows = (
            scored.sort_values(["article_id", "score_confiance"], ascending=[True, False])
            .head(300)
            .to_dict(orient="records")
        )

    return render_template(
        "suppliers.html",
        recommendations=rec_rows,
        scored_offers=scored_rows,
        has_offer_file=offers_path.exists(),
        offer_file=str(Path("data") / "supplier_offers.csv"),
    )

