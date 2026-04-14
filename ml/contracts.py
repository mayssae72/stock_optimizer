from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import pandas as pd


logger = logging.getLogger(__name__)

ARTIFACT_VERSION = "2.0"


class DataValidationError(ValueError):
    """Raised when a dataframe does not match the expected contract."""


class ModelArtifactError(ValueError):
    """Raised when a serialized model artifact is invalid."""


def ensure_columns(df: pd.DataFrame, required: Iterable[str], frame_name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise DataValidationError(f"{frame_name} is missing required columns: {missing}")


def ensure_non_empty(df: pd.DataFrame, frame_name: str) -> None:
    if df.empty:
        raise DataValidationError(f"{frame_name} is empty.")


def normalize_month_column(
    df: pd.DataFrame,
    column: str = "month",
    frame_name: str = "dataframe",
) -> pd.DataFrame:
    ensure_columns(df, [column], frame_name)

    out = df.copy()
    out[column] = pd.to_datetime(out[column], errors="coerce")
    invalid_rows = int(out[column].isna().sum())
    if invalid_rows == len(out):
        raise DataValidationError(f"{frame_name}.{column} does not contain any valid datetime values.")
    if invalid_rows:
        logger.warning("%s.%s contains %s invalid rows that will be dropped.", frame_name, column, invalid_rows)
        out = out.dropna(subset=[column]).copy()

    out[column] = out[column].dt.to_period("M").dt.to_timestamp()
    return out


def coerce_numeric_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    frame_name: str,
    *,
    fill_value: float = 0.0,
    clip_lower: float | None = None,
    clip_upper: float | None = None,
) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        ensure_columns(out, [column], frame_name)
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(fill_value)
        if clip_lower is not None or clip_upper is not None:
            out[column] = out[column].clip(lower=clip_lower, upper=clip_upper)
    return out


@dataclass(frozen=True)
class DatasetSummary:
    rows: int
    article_count: int
    month_count: int | None = None


@dataclass(frozen=True)
class TrainingWindow:
    cutoff: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str


@dataclass
class PersistedModelArtifact:
    model_name: str
    estimator: Any
    features: list[str]
    categorical_encoders: dict[str, Any] = field(default_factory=dict)
    best_params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    train_size: int = 0
    test_size: int = 0
    cutoff: str | None = None
    training_window: dict[str, str] = field(default_factory=dict)
    dataset_summary: dict[str, int | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    artifact_version: str = ARTIFACT_VERSION

    def to_payload(self) -> dict[str, Any]:
        return {
            "artifact_version": self.artifact_version,
            "created_at": self.created_at,
            "model_name": self.model_name,
            "estimator": self.estimator,
            "features": list(self.features),
            "categorical_encoders": dict(self.categorical_encoders),
            "best_params": dict(self.best_params),
            "metrics": dict(self.metrics),
            "train_size": int(self.train_size),
            "test_size": int(self.test_size),
            "cutoff": self.cutoff,
            "training_window": dict(self.training_window),
            "dataset_summary": dict(self.dataset_summary),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "PersistedModelArtifact":
        if isinstance(payload, cls):
            return payload
        if not isinstance(payload, dict):
            raise ModelArtifactError("Unsupported artifact payload type.")
        if "estimator" not in payload or "model_name" not in payload:
            raise ModelArtifactError("Model artifact must contain at least 'model_name' and 'estimator'.")

        return cls(
            model_name=str(payload["model_name"]),
            estimator=payload["estimator"],
            features=list(payload.get("features", [])),
            categorical_encoders=dict(payload.get("categorical_encoders", {})),
            best_params=dict(payload.get("best_params", {})),
            metrics=dict(payload.get("metrics", {})),
            train_size=int(payload.get("train_size", 0) or 0),
            test_size=int(payload.get("test_size", 0) or 0),
            cutoff=payload.get("cutoff"),
            training_window=dict(payload.get("training_window", {})),
            dataset_summary=dict(payload.get("dataset_summary", {})),
            metadata=dict(payload.get("metadata", {})),
            created_at=str(payload.get("created_at", datetime.now(timezone.utc).isoformat())),
            artifact_version=str(payload.get("artifact_version", "legacy")),
        )


def summarize_dataset(
    df: pd.DataFrame,
    *,
    article_column: str = "article_id",
    month_column: str = "month",
) -> DatasetSummary:
    article_count = int(df[article_column].astype(str).nunique()) if article_column in df.columns else 0
    month_count = int(df[month_column].nunique()) if month_column in df.columns else None
    return DatasetSummary(rows=int(len(df)), article_count=article_count, month_count=month_count)


def save_model_artifact(artifact: PersistedModelArtifact, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact.to_payload(), path)
    logger.info("Model artifact saved at %s", path)
    return path


def load_model_artifact(path: Path) -> PersistedModelArtifact:
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    payload = joblib.load(path)
    artifact = PersistedModelArtifact.from_payload(payload)
    if not artifact.features:
        raise ModelArtifactError(f"Artifact at {path} does not declare any features.")
    return artifact
