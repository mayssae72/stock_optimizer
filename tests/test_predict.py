from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.contracts import DataValidationError, PersistedModelArtifact
from ml.feature_engineering import FEATURES, create_features
from ml.predict import predict_next_month


class ConstantEstimator:
    def __init__(self, constant: float) -> None:
        self.constant = float(constant)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.constant, dtype=float)


def _build_sample_monthly_df() -> pd.DataFrame:
    months = pd.date_range("2024-01-01", periods=14, freq="MS")
    rows: list[dict[str, object]] = []
    for article in ["A1", "A2"]:
        for index, month in enumerate(months):
            rows.append(
                {
                    "article_id": article,
                    "month": month,
                    "qty_sold": 10 + index if article == "A1" else 5 + index,
                    "sell_price": 100 + index,
                    "reduction_filled": 5 if index % 4 == 0 else 0,
                    "stock_calc": 80 - index,
                }
            )
    return pd.DataFrame(rows)


def _build_artifact(df_features: pd.DataFrame) -> PersistedModelArtifact:
    return PersistedModelArtifact(
        model_name="Dummy",
        estimator=ConstantEstimator(12.0),
        features=list(FEATURES),
    )


def test_predict_next_month_uses_versioned_artifact():
    df_features = create_features(_build_sample_monthly_df(), drop_target_na=False)
    artifact = _build_artifact(df_features)

    pred = predict_next_month(df_features, model_artifact=artifact)

    assert set(pred.columns) == {"article_id", "mois_predit", "qty_predicted", "flag"}
    assert pred["qty_predicted"].eq(12.0).all()
    assert pred["mois_predit"].nunique() == 1


def test_predict_next_month_validates_required_features():
    df_features = create_features(_build_sample_monthly_df(), drop_target_na=False)
    artifact = _build_artifact(df_features)

    with pytest.raises(DataValidationError):
        predict_next_month(df_features.drop(columns=["qty_lag_1"]), model_artifact=artifact)


def test_predict_next_month_accepts_legacy_df_feat_keyword():
    df_features = create_features(_build_sample_monthly_df(), drop_target_na=False)
    artifact = _build_artifact(df_features)

    pred = predict_next_month(df_feat=df_features, model_artifact=artifact)

    assert not pred.empty
