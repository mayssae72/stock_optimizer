from __future__ import annotations

import numpy as np
import pandas as pd

from ml.demand_models import HurdleXGBoostRegressor, apply_prediction_sanity_bounds


def _build_training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "qty_sold": [0, 1, 0, 2, 4, 0, 3, 5, 0, 6],
            "qty_lag_1": [0, 0, 1, 0, 2, 4, 0, 3, 5, 0],
            "qty_lag_12": [0] * 10,
            "rolling_mean_3m": [0, 0.5, 0.3, 1.0, 2.0, 2.2, 2.4, 3.0, 2.7, 3.5],
            "rolling_mean_6m": [0, 0.5, 0.4, 0.8, 1.4, 1.8, 2.1, 2.4, 2.6, 2.9],
            "rolling_std_3m": [0, 0.5, 0.4, 0.8, 1.0, 1.1, 1.3, 1.5, 1.2, 1.7],
            "rolling_max_3m": [0, 1, 1, 2, 4, 4, 4, 5, 5, 6],
            "pct_active_12m": [0.1, 0.2, 0.15, 0.3, 0.45, 0.4, 0.55, 0.65, 0.50, 0.75],
            "avg_positive_qty_12m": [0, 1, 1, 1.5, 2, 2, 2.5, 3, 3, 3.5],
        }
    )


def test_hurdle_xgboost_regressor_predicts_finite_values():
    x = _build_training_frame()
    y = np.array([0, 1, 0, 3, 5, 0, 4, 6, 0, 7], dtype=float)

    model = HurdleXGBoostRegressor(
        classifier_n_estimators=10,
        regressor_n_estimators=20,
        max_depth=2,
        learning_rate=0.1,
    )
    model.fit(x, y)
    pred = model.predict(x)

    assert pred.shape == y.shape
    assert np.isfinite(pred).all()
    assert (pred >= 0).all()


def test_prediction_sanity_bounds_caps_extreme_values():
    x = _build_training_frame()
    raw_pred = np.array([1000.0] * len(x), dtype=float)

    bounded = apply_prediction_sanity_bounds(raw_pred, x)

    assert np.isfinite(bounded).all()
    assert (bounded < 1000.0).all()
