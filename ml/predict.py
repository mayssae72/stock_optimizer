from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import MODELS_DIR, RESULTS_DIR
from ml.chronos_adapter import forecast_next_month_with_chronos
from ml.contracts import (
    DataValidationError,
    PersistedModelArtifact,
    coerce_numeric_columns,
    ensure_columns,
    ensure_non_empty,
    load_model_artifact,
    normalize_month_column,
)
from ml.demand_models import apply_prediction_sanity_bounds
from ml.feature_engineering import FEATURES

logger = logging.getLogger(__name__)


def load_best_model(model_path: Path | None = None) -> PersistedModelArtifact:
    path = model_path or (MODELS_DIR / "best_model.pkl")
    return load_model_artifact(path)


def _coerce_artifact(model_artifact: PersistedModelArtifact | dict[str, Any] | None) -> PersistedModelArtifact:
    if model_artifact is None:
        return load_best_model()
    return PersistedModelArtifact.from_payload(model_artifact)


def _resolve_df_features_input(
    df_features: pd.DataFrame | None = None,
    legacy_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    legacy_kwargs = legacy_kwargs or {}
    if df_features is None:
        df_features = legacy_kwargs.pop("df_feat", None)
    if legacy_kwargs:
        unexpected = sorted(legacy_kwargs.keys())
        raise TypeError(f"predict_next_month got unexpected keyword arguments: {unexpected}")
    if df_features is None:
        raise TypeError("predict_next_month requires 'df_features' or legacy 'df_feat'.")
    return df_features


def _apply_encoders_if_needed(x: pd.DataFrame, encoders: dict[str, Any] | None) -> pd.DataFrame:
    out = x.copy()
    encoders = encoders or {}
    for col, encoder in encoders.items():
        if col in out.columns:
            out[col] = pd.Series(
                encoder.transform(out[col].astype(str)),
                index=out.index,
                dtype="int64",
            )
    return out


def _blend_with_chronos(
    base_result: pd.DataFrame,
    x_pred: pd.DataFrame,
    df_features: pd.DataFrame,
    artifact: PersistedModelArtifact,
) -> pd.DataFrame:
    chronos_config = dict(artifact.metadata.get("chronos", {}))
    if not chronos_config.get("enabled"):
        return base_result

    try:
        chronos_pred = forecast_next_month_with_chronos(
            df_features=df_features,
            model_id=str(chronos_config["model_id"]),
            device_map=str(chronos_config["device_map"]),
            num_samples=int(chronos_config["num_samples"]),
        )
    except Exception:  # pragma: no cover
        logger.exception("Chronos blending failed. Falling back to the primary model only.")
        return base_result

    merged = base_result.merge(
        chronos_pred[["article_id", "chronos_qty_predicted"]],
        on="article_id",
        how="left",
    )
    pct_active = (
        coerce_numeric_columns(x_pred, ["pct_active_12m"], "prediction_snapshot", fill_value=0.0)["pct_active_12m"]
        if "pct_active_12m" in x_pred.columns
        else pd.Series(np.zeros(len(x_pred), dtype=float), index=x_pred.index)
    )
    active_weight = float(chronos_config.get("active_blend_weight", 0.35))
    intermittent_weight = float(chronos_config.get("intermittent_blend_weight", 0.20))
    chronos_weight = np.where(pct_active.to_numpy(dtype=float) < 0.35, intermittent_weight, active_weight)

    chronos_values = pd.to_numeric(merged["chronos_qty_predicted"], errors="coerce")
    blended = np.where(
        chronos_values.notna(),
        (1.0 - chronos_weight) * merged["qty_predicted"].to_numpy(dtype=float) + chronos_weight * chronos_values.to_numpy(dtype=float),
        merged["qty_predicted"].to_numpy(dtype=float),
    )
    merged["qty_predicted"] = blended
    merged["flag"] = np.where(
        chronos_values.notna(),
        merged["flag"].astype(str).replace("", "chronos_xgboost_blend"),
        merged["flag"],
    )
    return merged.drop(columns=["chronos_qty_predicted"])


def predict_next_month(
    df_features: pd.DataFrame | None = None,
    model_artifact: PersistedModelArtifact | dict[str, Any] | None = None,
    **legacy_kwargs: Any,
) -> pd.DataFrame:
    df_features = _resolve_df_features_input(df_features, legacy_kwargs)
    artifact = _coerce_artifact(model_artifact)

    ensure_columns(df_features, ["article_id", "month", *artifact.features], "df_features")
    ensure_non_empty(df_features, "df_features")

    df = normalize_month_column(df_features, column="month", frame_name="df_features")
    df["article_id"] = df["article_id"].astype(str)
    df = df.sort_values(["article_id", "month"]).reset_index(drop=True)
    ensure_non_empty(df, "df_features")

    last_month = df["month"].max()
    next_month = last_month + pd.DateOffset(months=1)
    x_pred = df[df["month"] == last_month].copy()
    ensure_non_empty(x_pred, "prediction_snapshot")

    x_matrix = x_pred[artifact.features].copy().fillna(0.0)
    x_matrix = _apply_encoders_if_needed(x_matrix, artifact.categorical_encoders)

    missing_features = sorted(set(artifact.features) - set(x_matrix.columns))
    if missing_features:
        raise DataValidationError(f"Prediction matrix is missing features: {missing_features}")

    y_pred = np.clip(artifact.estimator.predict(x_matrix), 0.0, None)
    y_pred = apply_prediction_sanity_bounds(y_pred, x_pred)

    pct_active = (
        coerce_numeric_columns(x_pred, ["pct_active_12m"], "prediction_snapshot", fill_value=0.0)["pct_active_12m"]
        if "pct_active_12m" in x_pred.columns
        else pd.Series(np.zeros(len(x_pred), dtype=float), index=x_pred.index)
    )

    result = pd.DataFrame(
        {
            "article_id": x_pred["article_id"].values,
            "mois_predit": next_month.strftime("%Y-%m"),
            "qty_predicted": y_pred,
            "flag": np.where(pct_active < 0.2, "rare_article_low_history", ""),
        }
    )
    result = _blend_with_chronos(result, x_pred=x_pred, df_features=df, artifact=artifact)
    result["qty_predicted"] = apply_prediction_sanity_bounds(result["qty_predicted"].to_numpy(dtype=float), x_pred)
    result = result.sort_values("qty_predicted", ascending=False).reset_index(drop=True)

    logger.info(
        "M+1 prediction generated | model=%s | month=%s | rows=%s",
        artifact.model_name,
        next_month.strftime("%Y-%m"),
        len(result),
    )
    return result


def save_predictions(pred_df: pd.DataFrame, output_name: str | None = None) -> Path:
    ensure_columns(pred_df, ["article_id", "mois_predit", "qty_predicted"], "pred_df")
    if output_name is None:
        output_name = "predictions_m1.csv" if pred_df.empty else f"predictions_{str(pred_df['mois_predit'].iloc[0])}.csv"
    out_path = RESULTS_DIR / output_name
    pred_df.to_csv(out_path, index=False)
    logger.info("Predictions saved at %s", out_path)
    return out_path
