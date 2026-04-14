from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config import ML_CONFIG
from ml.contracts import DataValidationError, coerce_numeric_columns, ensure_columns, ensure_non_empty, normalize_month_column

logger = logging.getLogger(__name__)


FEATURES = tuple(ML_CONFIG["features"])
TARGET = str(ML_CONFIG["target"])
REQUIRED_MONTHLY_COLUMNS = ("article_id", "month", "qty_sold", "sell_price", "reduction_filled", "stock_calc")
CATEGORICAL_FEATURES = ("article_id", "article_type", "family_id", "subfamily_id", "unit")
NUMERIC_SOURCE_COLUMNS = ("qty_sold", "sell_price", "reduction_filled", "stock_calc")


def _replace_inf_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _ensure_optional_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["article_id"] = out["article_id"].astype(str)
    for column in CATEGORICAL_FEATURES:
        if column not in out.columns:
            out[column] = "unknown"
        out[column] = out[column].fillna("unknown").astype(str)
    return out


def _consecutive_zero_history(series: pd.Series) -> pd.Series:
    previous_values = pd.to_numeric(series, errors="coerce").fillna(0.0).shift(1).fillna(0.0).to_numpy(dtype=float)
    counts = np.zeros(len(previous_values), dtype=float)
    current = 0.0
    for index, value in enumerate(previous_values):
        if value <= 0:
            current += 1.0
        else:
            current = 0.0
        counts[index] = current
    return pd.Series(counts, index=series.index)


def _months_since_last_sale(series: pd.Series) -> pd.Series:
    previous_values = pd.to_numeric(series, errors="coerce").fillna(0.0).shift(1).fillna(0.0).to_numpy(dtype=float)
    months = np.zeros(len(previous_values), dtype=float)
    last_positive_index: int | None = None
    for index, value in enumerate(previous_values):
        if value > 0:
            last_positive_index = index
        months[index] = float(index - last_positive_index) if last_positive_index is not None else float(index + 1)
    return pd.Series(months, index=series.index)


def create_features(df_monthly: pd.DataFrame, drop_target_na: bool = True) -> pd.DataFrame:
    ensure_columns(df_monthly, REQUIRED_MONTHLY_COLUMNS, "df_monthly")
    ensure_non_empty(df_monthly, "df_monthly")

    df = normalize_month_column(df_monthly, column="month", frame_name="df_monthly")
    df = _ensure_optional_dimensions(df)
    df = df.sort_values(["article_id", "month"]).reset_index(drop=True)
    df = coerce_numeric_columns(df, NUMERIC_SOURCE_COLUMNS, "df_monthly", fill_value=0.0)

    grp = df.groupby("article_id", group_keys=False)

    df["month_num"] = df["month"].dt.month.astype(float)
    df["year"] = df["month"].dt.year.astype(float)
    df["quarter"] = df["month"].dt.quarter.astype(float)
    df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12.0)

    df["qty_lag_1"] = grp["qty_sold"].shift(1)
    df["qty_lag_2"] = grp["qty_sold"].shift(2)
    df["qty_lag_3"] = grp["qty_sold"].shift(3)
    df["qty_lag_6"] = grp["qty_sold"].shift(6)
    df["qty_lag_12"] = grp["qty_sold"].shift(12)

    df["rolling_mean_3m"] = grp["qty_sold"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["rolling_mean_6m"] = grp["qty_sold"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    df["rolling_std_3m"] = grp["qty_sold"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).std(ddof=0))
    df["rolling_max_3m"] = grp["qty_sold"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).max())
    df["recent_sum_3m"] = grp["qty_sold"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["recent_sum_6m"] = grp["qty_sold"].transform(lambda s: s.rolling(6, min_periods=1).sum())

    df["pct_active_12m"] = grp["qty_sold"].transform(
        lambda s: s.shift(1).gt(0).astype(float).rolling(12, min_periods=1).mean()
    )
    df["zero_run_length"] = grp["qty_sold"].transform(_consecutive_zero_history)
    df["months_since_last_sale"] = grp["qty_sold"].transform(_months_since_last_sale)
    df["avg_positive_qty_12m"] = grp["qty_sold"].transform(
        lambda s: s.shift(1).where(s.shift(1) > 0).rolling(12, min_periods=1).mean().fillna(0.0)
    )
    df["same_month_mean_2y"] = (
        df.groupby(["article_id", "month_num"], group_keys=False)["qty_sold"]
        .transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
    )

    denom = df["rolling_mean_6m"].fillna(0.0).to_numpy(dtype=float)
    numer = df["rolling_mean_3m"].fillna(0.0).to_numpy(dtype=float)
    trend_ratio = np.zeros_like(numer, dtype=float)
    np.divide(numer, denom, out=trend_ratio, where=denom != 0)
    df["trend_ratio"] = np.clip(trend_ratio, 0.0, 10.0)

    df["demand_momentum"] = df["qty_sold"] / (df["rolling_mean_6m"].fillna(0.0) + 1.0)
    df["is_intermittent"] = (df["pct_active_12m"].fillna(0.0) < 0.5).astype(int)
    df["history_len"] = grp.cumcount() + 1

    df["sell_price_log"] = np.log1p(df["sell_price"].clip(lower=0.0))
    df["has_reduction"] = (df["reduction_filled"] > 0).astype(int)
    df["promo_intensity_3m"] = grp["reduction_filled"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["stock_log"] = np.log1p(df["stock_calc"].clip(lower=0.0))
    df["stock_cover_ratio"] = df["stock_calc"].clip(lower=0.0) / (df["rolling_mean_3m"].fillna(0.0) + 1.0)

    df[TARGET] = grp["qty_sold"].shift(-1)
    df = _replace_inf_with_nan(df)

    if drop_target_na:
        df = df.dropna(subset=[TARGET]).copy()

    numeric_feature_columns = [column for column in FEATURES if column not in CATEGORICAL_FEATURES]
    for column in numeric_feature_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df.empty:
        raise DataValidationError("Feature engineering produced an empty dataframe.")

    logger.info(
        "Features created | rows=%s | articles=%s | categorical=%s",
        len(df),
        df["article_id"].nunique(),
        list(CATEGORICAL_FEATURES),
    )
    return df
