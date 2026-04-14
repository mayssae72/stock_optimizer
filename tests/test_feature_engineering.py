from __future__ import annotations

import numpy as np
import pandas as pd

from ml.feature_engineering import CATEGORICAL_FEATURES, FEATURES, TARGET, create_features


def _build_sample_df() -> pd.DataFrame:
    months = pd.date_range("2024-01-01", periods=14, freq="MS")
    records = []
    for article in ["A1", "A2"]:
        for i, month in enumerate(months):
            qty = (i + 1) * (1 if article == "A1" else 0.5)
            records.append(
                {
                    "article_id": article,
                    "month": month,
                    "qty_sold": qty,
                    "sell_price": 10 + i,
                    "reduction_filled": 0 if i % 3 else 5,
                    "stock_calc": 100 - i * 2,
                }
            )
    return pd.DataFrame(records)


def test_create_features_contains_expected_columns():
    df = _build_sample_df()
    feat = create_features(df, drop_target_na=False)
    for col in [*FEATURES, TARGET]:
        assert col in feat.columns


def test_create_features_no_inf():
    df = _build_sample_df()
    feat = create_features(df, drop_target_na=False)
    numeric = feat[[*FEATURES, TARGET]].select_dtypes(include=[np.number])
    assert np.isfinite(numeric.fillna(0.0).to_numpy()).all()


def test_target_shift_logic():
    df = _build_sample_df()
    feat = create_features(df, drop_target_na=False)
    sample = feat[(feat["article_id"] == "A1")].sort_values("month").reset_index(drop=True)
    assert sample.loc[0, TARGET] == sample.loc[1, "qty_sold"]


def test_create_features_populates_default_categorical_dimensions():
    df = _build_sample_df()
    feat = create_features(df, drop_target_na=False)

    for column in CATEGORICAL_FEATURES:
        assert column in feat.columns
        assert feat[column].astype(str).str.len().gt(0).all()
