from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from ml.contracts import DataValidationError, ensure_columns, ensure_non_empty, normalize_month_column

logger = logging.getLogger(__name__)

DEFAULT_POINT_COLUMNS = (
    "mean",
    "median",
    "prediction",
    "forecast",
    "yhat",
    "0.5",
    "p50",
    "quantile_0.5",
)
DEFAULT_ID_COLUMNS = ("unique_id", "id", "item_id", "article_id")
DEFAULT_TIMESTAMP_COLUMNS = ("ds", "timestamp", "date", "month")


def chronos_is_available() -> bool:
    try:
        _import_pipeline_class()
    except ImportError:
        return False
    return True


def _import_pipeline_class() -> type[Any]:
    try:
        from chronos import BaseChronosPipeline  # type: ignore

        return BaseChronosPipeline
    except ImportError:
        try:
            from chronos import ChronosPipeline  # type: ignore

            return ChronosPipeline
        except ImportError:
            from chronos import Chronos2Pipeline  # type: ignore

            return Chronos2Pipeline


@lru_cache(maxsize=2)
def _load_pipeline(model_id: str, device_map: str) -> Any:
    pipeline_class = _import_pipeline_class()
    logger.info("Loading Chronos pipeline | model_id=%s | device_map=%s", model_id, device_map)
    return pipeline_class.from_pretrained(model_id, device_map=device_map)


def _resolve_column(columns: list[str], preferred: tuple[str, ...], kind: str) -> str:
    lowered = {column.lower(): column for column in columns}
    for candidate in preferred:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    numeric_candidates = [
        column
        for column in columns
        if pd.api.types.is_numeric_dtype(pd.Series([0], name=column))
    ]
    if numeric_candidates and kind == "point":
        return numeric_candidates[0]
    raise DataValidationError(f"Chronos output does not contain a recognizable {kind} column.")


def _extract_point_column(df: pd.DataFrame) -> str:
    for candidate in DEFAULT_POINT_COLUMNS:
        if candidate in df.columns:
            return candidate
    numeric_columns = [
        column
        for column in df.columns
        if pd.api.types.is_numeric_dtype(df[column]) and column not in DEFAULT_ID_COLUMNS + DEFAULT_TIMESTAMP_COLUMNS
    ]
    if numeric_columns:
        return numeric_columns[0]
    raise DataValidationError("Chronos output does not contain a numeric point forecast column.")


def _extract_id_column(df: pd.DataFrame) -> str:
    for candidate in DEFAULT_ID_COLUMNS:
        if candidate in df.columns:
            return candidate
    raise DataValidationError("Chronos output does not contain an id column.")


def _extract_timestamp_column(df: pd.DataFrame) -> str:
    for candidate in DEFAULT_TIMESTAMP_COLUMNS:
        if candidate in df.columns:
            return candidate
    raise DataValidationError("Chronos output does not contain a timestamp column.")


def _call_predict_df(
    pipeline: Any,
    chronos_frame: pd.DataFrame,
    *,
    prediction_length: int,
    num_samples: int,
) -> pd.DataFrame:
    signatures = [
        {
            "prediction_length": prediction_length,
            "num_samples": num_samples,
            "id_column": "unique_id",
            "timestamp_column": "ds",
            "target_column": "y",
        },
        {
            "prediction_length": prediction_length,
            "num_samples": num_samples,
            "id_column": "unique_id",
            "timestamp_column": "ds",
            "target": "y",
        },
    ]

    for kwargs in signatures:
        try:
            return pipeline.predict_df(chronos_frame, **kwargs)
        except TypeError:
            continue
    raise RuntimeError("Chronos pipeline.predict_df signature is not compatible with the adapter.")


def forecast_next_month_with_chronos(
    df_features: pd.DataFrame,
    *,
    model_id: str,
    device_map: str,
    num_samples: int,
) -> pd.DataFrame:
    if not chronos_is_available():
        raise ImportError("chronos-forecasting is not installed.")

    ensure_columns(df_features, ["article_id", "month", "qty_sold"], "df_features")
    ensure_non_empty(df_features, "df_features")

    history = normalize_month_column(df_features, column="month", frame_name="df_features")
    history["article_id"] = history["article_id"].astype(str)
    history["qty_sold"] = pd.to_numeric(history["qty_sold"], errors="coerce").fillna(0.0)
    history = (
        history[["article_id", "month", "qty_sold"]]
        .drop_duplicates(subset=["article_id", "month"])
        .sort_values(["article_id", "month"])
        .reset_index(drop=True)
    )
    ensure_non_empty(history, "chronos_history")

    pipeline = _load_pipeline(model_id=model_id, device_map=device_map)
    if not hasattr(pipeline, "predict_df"):
        raise RuntimeError("The installed Chronos pipeline does not expose predict_df().")

    chronos_frame = history.rename(columns={"article_id": "unique_id", "month": "ds", "qty_sold": "y"})
    forecast_df = _call_predict_df(
        pipeline,
        chronos_frame,
        prediction_length=1,
        num_samples=max(int(num_samples), 1),
    )
    ensure_non_empty(forecast_df, "chronos_forecast_df")

    id_column = _extract_id_column(forecast_df)
    timestamp_column = _extract_timestamp_column(forecast_df)
    point_column = _extract_point_column(forecast_df)

    out = forecast_df[[id_column, timestamp_column, point_column]].copy()
    out[id_column] = out[id_column].astype(str)
    out[timestamp_column] = pd.to_datetime(out[timestamp_column], errors="coerce")
    out[point_column] = pd.to_numeric(out[point_column], errors="coerce").fillna(0.0).clip(lower=0.0)
    out = out.dropna(subset=[timestamp_column]).sort_values([id_column, timestamp_column]).groupby(id_column, as_index=False).head(1)

    return out.rename(
        columns={
            id_column: "article_id",
            timestamp_column: "forecast_month",
            point_column: "chronos_qty_predicted",
        }
    ).reset_index(drop=True)
