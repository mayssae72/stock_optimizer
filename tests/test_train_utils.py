from __future__ import annotations

import pandas as pd

from ml.contracts import PersistedModelArtifact
from ml.train import _build_month_time_series_splits


def test_month_time_series_splits_do_not_mix_same_month_between_train_and_test():
    months = pd.Series(
        pd.to_datetime(
            [
                "2024-01-01",
                "2024-01-01",
                "2024-02-01",
                "2024-02-01",
                "2024-03-01",
                "2024-03-01",
                "2024-04-01",
                "2024-04-01",
                "2024-05-01",
                "2024-05-01",
            ]
        )
    )

    splits = _build_month_time_series_splits(months, n_splits=2)

    for train_idx, test_idx in splits:
        train_months = set(months.iloc[train_idx].dt.to_period("M").astype(str))
        test_months = set(months.iloc[test_idx].dt.to_period("M").astype(str))
        assert train_months.isdisjoint(test_months)


def test_persisted_model_artifact_accepts_legacy_payload():
    payload = {
        "model_name": "RandomForest",
        "estimator": object(),
        "features": ["f1", "f2"],
        "best_params": {"max_depth": 3},
    }

    artifact = PersistedModelArtifact.from_payload(payload)

    assert artifact.artifact_version == "legacy"
    assert artifact.features == ["f1", "f2"]
    assert artifact.best_params == {"max_depth": 3}
