from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor

from config import ML_CONFIG


logger = logging.getLogger(__name__)
ESTIMATOR_N_JOBS = int(ML_CONFIG["estimator_n_jobs"])

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover
    XGBClassifier = None
    XGBRegressor = None


def _as_dataframe(x: Any) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x.copy()
    return pd.DataFrame(x).copy()


def _column_or_default(frame: pd.DataFrame, column: str, default: float = 0.0) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), default, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default).to_numpy(dtype=float)


def _seasonal_anchor(frame: pd.DataFrame, intermittent_mask: np.ndarray) -> np.ndarray:
    qty_current = _column_or_default(frame, "qty_sold")
    qty_lag_1 = _column_or_default(frame, "qty_lag_1")
    qty_lag_12 = _column_or_default(frame, "qty_lag_12")
    rolling_mean_3m = _column_or_default(frame, "rolling_mean_3m")
    rolling_mean_6m = _column_or_default(frame, "rolling_mean_6m")
    avg_positive_qty_12m = _column_or_default(frame, "avg_positive_qty_12m")
    pct_active = _column_or_default(frame, "pct_active_12m")

    active_anchor = (
        0.40 * qty_current
        + 0.20 * qty_lag_1
        + 0.20 * qty_lag_12
        + 0.20 * rolling_mean_3m
    )
    intermittent_anchor = (
        0.50 * rolling_mean_6m
        + 0.30 * qty_lag_12
        + 0.20 * avg_positive_qty_12m * np.clip(pct_active, 0.0, 1.0)
    )
    return np.where(intermittent_mask, intermittent_anchor, active_anchor).clip(min=0.0)


def _prediction_cap(
    frame: pd.DataFrame,
    intermittent_mask: np.ndarray,
    *,
    active_multiplier: float,
    intermittent_multiplier: float,
) -> np.ndarray:
    qty_current = _column_or_default(frame, "qty_sold")
    qty_lag_12 = _column_or_default(frame, "qty_lag_12")
    rolling_mean_6m = _column_or_default(frame, "rolling_mean_6m")
    rolling_std_3m = _column_or_default(frame, "rolling_std_3m")
    rolling_max_3m = _column_or_default(frame, "rolling_max_3m")
    avg_positive_qty_12m = _column_or_default(frame, "avg_positive_qty_12m")

    active_cap = np.maximum.reduce(
        [
            active_multiplier * rolling_max_3m + 2.0 * rolling_std_3m + 2.0,
            1.35 * np.maximum(qty_current, qty_lag_12) + 2.0,
            2.50 * rolling_mean_6m + 2.0 * rolling_std_3m + 2.0,
            np.full(len(frame), 3.0, dtype=float),
        ]
    )
    intermittent_cap = np.maximum.reduce(
        [
            intermittent_multiplier * np.maximum(rolling_max_3m, qty_lag_12) + 2.0,
            2.00 * avg_positive_qty_12m + 2.0,
            1.80 * rolling_mean_6m + 2.0,
            np.full(len(frame), 2.0, dtype=float),
        ]
    )
    return np.where(intermittent_mask, intermittent_cap, active_cap).clip(min=0.0)


def apply_prediction_sanity_bounds(
    predictions: np.ndarray,
    feature_frame: pd.DataFrame,
    *,
    active_threshold: float = 0.35,
    active_multiplier: float = 1.75,
    intermittent_multiplier: float = 1.35,
) -> np.ndarray:
    intermittent_mask = _column_or_default(feature_frame, "pct_active_12m") < float(active_threshold)
    cap = _prediction_cap(
        feature_frame,
        intermittent_mask=intermittent_mask,
        active_multiplier=float(active_multiplier),
        intermittent_multiplier=float(intermittent_multiplier),
    )
    bounded = np.minimum(np.asarray(predictions, dtype=float), cap)
    return np.clip(bounded, a_min=0.0, a_max=None)


@dataclass(frozen=True)
class ChronosBlendSettings:
    enabled: bool
    model_id: str
    device_map: str
    num_samples: int
    active_weight: float
    intermittent_weight: float


class HurdleXGBoostRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        classifier_n_estimators: int = 250,
        regressor_n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        min_child_weight: float = 2.0,
        reg_alpha: float = 0.05,
        reg_lambda: float = 1.2,
        active_threshold: float = 0.35,
        active_baseline_weight: float = 0.15,
        intermittent_baseline_weight: float = 0.65,
        zero_probability_cutoff: float = 0.10,
        active_cap_multiplier: float = 1.75,
        intermittent_cap_multiplier: float = 1.35,
        random_state: int = 42,
    ) -> None:
        self.classifier_n_estimators = classifier_n_estimators
        self.regressor_n_estimators = regressor_n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.active_threshold = active_threshold
        self.active_baseline_weight = active_baseline_weight
        self.intermittent_baseline_weight = intermittent_baseline_weight
        self.zero_probability_cutoff = zero_probability_cutoff
        self.active_cap_multiplier = active_cap_multiplier
        self.intermittent_cap_multiplier = intermittent_cap_multiplier
        self.random_state = random_state

    def fit(self, x: Any, y: Any) -> "HurdleXGBoostRegressor":
        if XGBClassifier is None or XGBRegressor is None:
            raise ImportError("xgboost must be installed to use HurdleXGBoostRegressor.")

        x_frame = _as_dataframe(x)
        y_array = np.asarray(y, dtype=float)
        self.feature_names_in_ = np.array(x_frame.columns.tolist(), dtype=object)

        positive_mask = y_array > 0
        positive_count = int(positive_mask.sum())
        total_count = int(len(y_array))

        if positive_count == 0:
            self.classifier_ = DummyClassifier(strategy="constant", constant=0)
            self.classifier_.fit(x_frame, np.zeros(total_count, dtype=int))
            self.regressor_ = DummyRegressor(strategy="constant", constant=0.0)
            self.regressor_.fit(x_frame, np.zeros(total_count, dtype=float))
            return self

        classifier_target = positive_mask.astype(int)
        if classifier_target.min() == classifier_target.max():
            self.classifier_ = DummyClassifier(strategy="constant", constant=int(classifier_target[0]))
            self.classifier_.fit(x_frame, classifier_target)
        else:
            scale_pos_weight = float((total_count - positive_count) / max(positive_count, 1))
            self.classifier_ = XGBClassifier(
                n_estimators=self.classifier_n_estimators,
                max_depth=max(self.max_depth - 1, 3),
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                min_child_weight=self.min_child_weight,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
                n_jobs=ESTIMATOR_N_JOBS,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=max(scale_pos_weight, 1.0),
            )
            self.classifier_.fit(x_frame, classifier_target)

        if positive_count <= 1:
            constant_value = float(y_array[positive_mask][0]) if positive_count == 1 else 0.0
            self.regressor_ = DummyRegressor(strategy="constant", constant=np.log1p(constant_value))
            self.regressor_.fit(x_frame, np.full(total_count, np.log1p(constant_value), dtype=float))
        else:
            self.regressor_ = XGBRegressor(
                n_estimators=self.regressor_n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                min_child_weight=self.min_child_weight,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
                n_jobs=ESTIMATOR_N_JOBS,
                objective="reg:squarederror",
            )
            self.regressor_.fit(x_frame.loc[positive_mask], np.log1p(y_array[positive_mask]))

        logger.info(
            "HurdleXGBoostRegressor fitted | rows=%s | positives=%s | features=%s",
            total_count,
            positive_count,
            len(self.feature_names_in_),
        )
        return self

    def _predict_positive_probability(self, x_frame: pd.DataFrame) -> np.ndarray:
        if isinstance(self.classifier_, DummyClassifier):
            constant_class = int(self.classifier_.classes_[0])
            return np.full(len(x_frame), float(constant_class), dtype=float)

        classifier_output = self.classifier_.predict_proba(x_frame)
        if classifier_output.ndim != 2 or classifier_output.shape[1] < 2:
            return np.ones(len(x_frame), dtype=float)
        return classifier_output[:, 1].astype(float)

    def predict(self, x: Any) -> np.ndarray:
        x_frame = _as_dataframe(x)
        proba_positive = self._predict_positive_probability(x_frame)
        positive_forecast = np.expm1(np.asarray(self.regressor_.predict(x_frame), dtype=float)).clip(min=0.0)

        intermittent_mask = _column_or_default(x_frame, "pct_active_12m") < float(self.active_threshold)
        baseline = _seasonal_anchor(x_frame, intermittent_mask=intermittent_mask)
        hurdle_prediction = proba_positive * positive_forecast

        baseline_weight = np.where(
            intermittent_mask,
            float(self.intermittent_baseline_weight),
            float(self.active_baseline_weight),
        )
        blended = baseline_weight * baseline + (1.0 - baseline_weight) * hurdle_prediction
        blended = np.where(proba_positive < float(self.zero_probability_cutoff), 0.0, blended)

        prediction_cap = _prediction_cap(
            x_frame,
            intermittent_mask=intermittent_mask,
            active_multiplier=float(self.active_cap_multiplier),
            intermittent_multiplier=float(self.intermittent_cap_multiplier),
        )
        return np.minimum(blended, prediction_cap).clip(min=0.0).astype(float)


class TweedieXGBoostRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.03,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        min_child_weight: float = 2.0,
        reg_alpha: float = 0.05,
        reg_lambda: float = 1.2,
        tweedie_variance_power: float = 1.7,
        active_threshold: float = 0.35,
        active_cap_multiplier: float = 1.75,
        intermittent_cap_multiplier: float = 1.35,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.tweedie_variance_power = tweedie_variance_power
        self.active_threshold = active_threshold
        self.active_cap_multiplier = active_cap_multiplier
        self.intermittent_cap_multiplier = intermittent_cap_multiplier
        self.random_state = random_state

    def fit(self, x: Any, y: Any) -> "TweedieXGBoostRegressor":
        if XGBRegressor is None:
            raise ImportError("xgboost must be installed to use TweedieXGBoostRegressor.")

        x_frame = _as_dataframe(x)
        y_array = np.asarray(y, dtype=float).clip(min=0.0)
        self.feature_names_in_ = np.array(x_frame.columns.tolist(), dtype=object)
        self.regressor_ = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=ESTIMATOR_N_JOBS,
            verbosity=0,
            objective="reg:tweedie",
            tweedie_variance_power=self.tweedie_variance_power,
        )
        self.regressor_.fit(x_frame, y_array)
        logger.info(
            "TweedieXGBoostRegressor fitted | rows=%s | power=%.2f | features=%s",
            len(x_frame),
            self.tweedie_variance_power,
            len(self.feature_names_in_),
        )
        return self

    def predict(self, x: Any) -> np.ndarray:
        x_frame = _as_dataframe(x)
        raw_prediction = np.asarray(self.regressor_.predict(x_frame), dtype=float).clip(min=0.0)
        return apply_prediction_sanity_bounds(
            raw_prediction,
            x_frame,
            active_threshold=self.active_threshold,
            active_multiplier=self.active_cap_multiplier,
            intermittent_multiplier=self.intermittent_cap_multiplier,
        )
