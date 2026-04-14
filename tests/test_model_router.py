from __future__ import annotations

import pandas as pd

from ml.model_router import route_and_forecast


def test_route_and_forecast_falls_back_to_naive_for_active_articles_without_artifact():
    months = pd.date_range("2024-01-01", periods=6, freq="MS")
    df_monthly = pd.DataFrame(
        {
            "article_id": ["A1"] * len(months),
            "month": months,
            "qty_sold": [10, 12, 14, 16, 18, 20],
        }
    )
    article_status = pd.DataFrame(
        {
            "article_id": ["A1"],
            "status": ["actif"],
            "is_trainable": [True],
            "recommended_model": ["xgboost_or_lgbm"],
        }
    )

    out = route_and_forecast(
        df_monthly=df_monthly,
        article_status_df=article_status,
        global_artifact=None,
        df_features=None,
    )

    assert len(out) == 1
    assert out.loc[0, "article_id"] == "A1"
    assert out.loc[0, "model_used"] == "naive_mean"
    assert out.loc[0, "qty_predicted"] > 0
