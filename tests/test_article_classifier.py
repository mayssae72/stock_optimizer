from __future__ import annotations

import pandas as pd

from ml.article_classifier import classify_articles


def test_classify_articles_ignores_leading_zero_padding_for_new_items():
    months = pd.date_range("2024-01-01", periods=8, freq="MS")
    df = pd.DataFrame(
        {
            "article_id": ["A1"] * len(months),
            "month": months,
            "qty_sold": [0, 0, 0, 0, 0, 4, 5, 6],
        }
    )

    out = classify_articles(df)

    assert out.loc[0, "status"] == "nouveau"
    assert int(out.loc[0, "history_months"]) == 3
