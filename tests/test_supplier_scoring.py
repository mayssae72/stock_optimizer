from __future__ import annotations

import pandas as pd

from ml.supplier_recommendation import recommend_best_suppliers, score_suppliers


def test_supplier_scoring_columns():
    offers = pd.DataFrame(
        {
            "article_id": ["A1", "A1", "A2"],
            "supplier_id": ["S1", "S2", "S1"],
            "unit_price": [10.0, 9.0, 20.0],
            "lead_time_days": [10, 14, 8],
            "service_rate": [0.95, 0.85, 0.90],
        }
    )
    scored = score_suppliers(offers)
    assert "score_confiance" in scored.columns
    assert scored["score_confiance"].between(0, 1).all()


def test_recommend_best_supplier():
    offers = pd.DataFrame(
        {
            "article_id": ["A1", "A1"],
            "supplier_id": ["S1", "S2"],
            "unit_price": [10.0, 8.0],
            "lead_time_days": [7, 20],
            "service_rate": [0.99, 0.70],
        }
    )
    rec = recommend_best_suppliers(offers)
    assert set(rec.columns) == {"article_id", "fournisseur_recommande", "score_confiance"}
    assert len(rec) == 1
    assert rec.iloc[0]["article_id"] == "A1"

