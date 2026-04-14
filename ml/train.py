"""
train.py  (version améliorée)
------------------------------
Modifications par rapport à la version précédente :

1. Baseline SeasonalNaive ajoutée dans la comparaison de modèles.
   Un modèle ML qui ne bat pas la moyenne saisonnière n'apporte rien.

2. Détection de drift mensuel (detect_forecast_drift).
   Compare le WMAPE du modèle actuel sur les N derniers mois réels
   avec sa performance historique. Si dégradation > drift_threshold,
   un retraining complet est déclenché au lieu de l'incrémental.

3. retrain_best_model_with_new_data accepte un paramètre force_full_retrain
   et appelle detect_forecast_drift automatiquement.

4. Les fonctions publiques existantes sont conservées avec leur signature exacte
   pour ne pas casser pipeline_runner.py.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from config import FIGURES_DIR, ML_CONFIG, MODELS_DIR, RESULTS_DIR
from ml.contracts import (
    DataValidationError,
    PersistedModelArtifact,
    TrainingWindow,
    coerce_numeric_columns,
    ensure_columns,
    ensure_non_empty,
    load_model_artifact,
    normalize_month_column,
    save_model_artifact,
    summarize_dataset,
)
from ml.chronos_adapter import chronos_is_available
from ml.demand_models import TweedieXGBoostRegressor
from ml.feature_engineering import FEATURES, TARGET

logger = logging.getLogger(__name__)

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


RANDOM_STATE = int(ML_CONFIG["random_state"])
GRID_SEARCH_N_JOBS = int(ML_CONFIG["grid_search_n_jobs"])
ESTIMATOR_N_JOBS = int(ML_CONFIG["estimator_n_jobs"])

# Seuil de dégradation WMAPE au-delà duquel on force un full retrain (30 %)
DEFAULT_DRIFT_THRESHOLD: float = float(ML_CONFIG.get("drift_threshold", 0.30))
# Nb de mois récents utilisés pour mesurer le drift
DEFAULT_DRIFT_WINDOW: int = int(ML_CONFIG.get("drift_window_months", 2))


# ── Métriques ─────────────────────────────────────────────────────────────────

def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-6))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.where(np.abs(y_true) < 1e-6, 1.0, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable[[dict[str, Any] | None], Any]
    param_grid: dict[str, list[Any]]

    def build(self, params: dict[str, Any] | None = None) -> Any:
        return self.factory(params or {})


@dataclass
class ModelRunResult:
    model_name: str
    estimator: Any
    best_params: dict[str, Any]
    metrics: dict[str, float]
    encoders: dict[str, "SafeLabelEncoder"]
    train_size: int
    test_size: int


@dataclass(frozen=True)
class DriftReport:
    """Résultat de la détection de drift."""
    drift_detected: bool
    wmape_reference: float   # WMAPE stocké dans l'artefact (historique)
    wmape_recent: float      # WMAPE mesuré sur les mois récents
    degradation_pct: float   # (wmape_recent - wmape_reference) / wmape_reference
    drift_threshold: float
    months_evaluated: int
    recommendation: str      # "incremental" ou "full_retrain"


# ── SafeLabelEncoder ──────────────────────────────────────────────────────────

class SafeLabelEncoder:
    def __init__(self) -> None:
        self.classes_: np.ndarray | None = None
        self.class_to_idx: dict[str, int] = {}

    def fit(self, values: pd.Series) -> "SafeLabelEncoder":
        unique = sorted(pd.Series(values).astype(str).dropna().unique().tolist())
        if "unknown" not in unique:
            unique.append("unknown")
        self.classes_ = np.array(unique, dtype=object)
        self.class_to_idx = {value: idx for idx, value in enumerate(self.classes_.tolist())}
        return self

    def transform(self, values: pd.Series) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("SafeLabelEncoder must be fit before transform.")
        return np.array(
            [self.class_to_idx.get(str(value), self.class_to_idx["unknown"]) for value in values],
            dtype=np.int64,
        )


# ── Helpers internes ──────────────────────────────────────────────────────────

def _resolve_df_feat_input(
    df_feat: pd.DataFrame | None = None,
    legacy_kwargs: dict[str, Any] | None = None,
    *,
    consumer_name: str,
) -> pd.DataFrame:
    legacy_kwargs = legacy_kwargs or {}
    if df_feat is None:
        df_feat = legacy_kwargs.pop("df_features", None)
    if legacy_kwargs:
        unexpected = sorted(legacy_kwargs.keys())
        raise TypeError(f"{consumer_name} got unexpected keyword arguments: {unexpected}")
    if df_feat is None:
        raise TypeError(f"{consumer_name} requires a dataframe argument ('df_feat' or legacy 'df_features').")
    return df_feat


def _chronos_metadata() -> dict[str, Any]:
    enabled = bool(ML_CONFIG["enable_chronos"])
    available = chronos_is_available() if enabled else False
    if enabled and not available:
        logger.warning("Chronos blending is enabled in config but chronos-forecasting is not installed.")
    return {
        "enabled": enabled and available,
        "requested": enabled,
        "available": available,
        "model_id": str(ML_CONFIG["chronos_model_id"]),
        "device_map": str(ML_CONFIG["chronos_device_map"]),
        "num_samples": int(ML_CONFIG["chronos_num_samples"]),
        "active_blend_weight": float(ML_CONFIG["chronos_active_blend_weight"]),
        "intermittent_blend_weight": float(ML_CONFIG["chronos_intermittent_blend_weight"]),
    }


def _encode_categorical_columns(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, SafeLabelEncoder]]:
    train_out = x_train.copy()
    test_out = None if x_test is None else x_test.copy()
    categorical_cols = [
        col for col in train_out.columns
        if str(train_out[col].dtype) in {"object", "category", "string", "str"}
    ]
    encoders: dict[str, SafeLabelEncoder] = {}
    for col in categorical_cols:
        encoder = SafeLabelEncoder().fit(train_out[col].astype(str))
        train_out[col] = pd.Series(encoder.transform(train_out[col].astype(str)), index=train_out.index, dtype="int64")
        if test_out is not None:
            test_out[col] = pd.Series(encoder.transform(test_out[col].astype(str)), index=test_out.index, dtype="int64")
        encoders[col] = encoder
    return train_out, test_out, encoders


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2_value = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_value,
        "MAPE": float(mape(y_true, y_pred)),
        "WMAPE": float(wmape(y_true, y_pred)),
    }


def _prepare_feature_matrix(df: pd.DataFrame, feature_cols: list[str], frame_name: str) -> pd.DataFrame:
    ensure_columns(df, feature_cols, frame_name)
    ensure_non_empty(df, frame_name)
    matrix = df[feature_cols].copy()
    if matrix.empty:
        raise DataValidationError(f"{frame_name} does not contain any usable feature rows.")
    return matrix.fillna(0.0)


def _build_month_time_series_splits(months: pd.Series, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    normalized_months = pd.to_datetime(months, errors="coerce")
    normalized_months = pd.Series(normalized_months).dt.to_period("M").dt.to_timestamp()
    unique_months = np.array(sorted(normalized_months.dropna().unique()))
    if len(unique_months) <= n_splits:
        raise DataValidationError(
            f"Not enough unique months ({len(unique_months)}) for month-based CV with n_splits={n_splits}."
        )
    month_splitter = TimeSeriesSplit(n_splits=n_splits)
    row_indices = np.arange(len(normalized_months))
    split_indices: list[tuple[np.ndarray, np.ndarray]] = []
    for train_month_idx, test_month_idx in month_splitter.split(unique_months.reshape(-1, 1)):
        train_months = set(unique_months[train_month_idx].tolist())
        test_months = set(unique_months[test_month_idx].tolist())
        train_rows = row_indices[normalized_months.isin(train_months).to_numpy()]
        test_rows = row_indices[normalized_months.isin(test_months).to_numpy()]
        if train_rows.size == 0 or test_rows.size == 0:
            continue
        split_indices.append((train_rows, test_rows))
    if not split_indices:
        raise DataValidationError("Month-based cross-validation could not generate any split.")
    return split_indices


def _build_training_window(train_df: pd.DataFrame, test_df: pd.DataFrame, cutoff: str) -> TrainingWindow:
    return TrainingWindow(
        cutoff=cutoff,
        train_start=train_df["month"].min().strftime("%Y-%m"),
        train_end=train_df["month"].max().strftime("%Y-%m"),
        test_start=test_df["month"].min().strftime("%Y-%m"),
        test_end=test_df["month"].max().strftime("%Y-%m"),
    )


def _prepare_train_test(df_feat: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, TrainingWindow]:
    cutoff_ts = pd.to_datetime(cutoff, format="%Y-%m", errors="coerce")
    if pd.isna(cutoff_ts):
        raise ValueError(f"Invalid cutoff format: {cutoff}. Expected YYYY-MM.")
    ensure_columns(df_feat, ["month", "article_id", TARGET], "df_feat")
    ensure_non_empty(df_feat, "df_feat")
    data = normalize_month_column(df_feat, column="month", frame_name="df_feat")
    data = coerce_numeric_columns(data, [TARGET], "df_feat", fill_value=np.nan)
    data = data.dropna(subset=["month", TARGET]).sort_values(["month", "article_id"]).reset_index(drop=True)
    train_df = data[data["month"] < cutoff_ts].copy()
    test_df = data[data["month"] >= cutoff_ts].copy()
    if train_df.empty or test_df.empty:
        raise DataValidationError("Train/Test split produced an empty dataset. Adjust cutoff.")
    return train_df, test_df, _build_training_window(train_df, test_df, cutoff)


def _artifact_metadata_dict(artifact: PersistedModelArtifact) -> dict[str, Any]:
    return {
        "artifact_version": artifact.artifact_version,
        "created_at": artifact.created_at,
        "model_name": artifact.model_name,
        "features": artifact.features,
        "best_params": artifact.best_params,
        "metrics": artifact.metrics,
        "train_size": artifact.train_size,
        "test_size": artifact.test_size,
        "cutoff": artifact.cutoff,
        "training_window": artifact.training_window,
        "dataset_summary": artifact.dataset_summary,
        "metadata": artifact.metadata,
    }


def _write_training_summary(
    results_table: pd.DataFrame,
    best_artifact: PersistedModelArtifact,
    walk_forward_df: pd.DataFrame,
    *,
    cutoff: str,
    dataset_summary: dict[str, int | None],
) -> None:
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cutoff": cutoff,
        "dataset_summary": dataset_summary,
        "models": results_table.to_dict(orient="records"),
        "best_model": _artifact_metadata_dict(best_artifact),
        "walk_forward": walk_forward_df.to_dict(orient="records"),
    }
    (RESULTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ── NOUVEAU : Baseline SeasonalNaive ─────────────────────────────────────────

def _seasonal_naive_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """
    Baseline SeasonalNaive : pour chaque ligne de test,
    prédit la valeur du même mois calendaire un an avant dans le train.
    Si absente, fallback sur la moyenne du train pour cet article.
    """
    train = normalize_month_column(train_df.copy(), column="month")
    test = normalize_month_column(test_df.copy(), column="month")

    train["month_key"] = train["article_id"].astype(str) + "_" + train["month"].dt.strftime("%m")
    lookup = train.groupby("month_key")[TARGET].mean().to_dict()
    article_mean = train.groupby("article_id")[TARGET].mean().to_dict()

    preds: list[float] = []
    for _, row in test.iterrows():
        key = str(row["article_id"]) + "_" + pd.Timestamp(row["month"]).strftime("%m")
        if key in lookup:
            preds.append(float(lookup[key]))
        else:
            preds.append(float(article_mean.get(str(row["article_id"]), 0.0)))

    return np.clip(np.array(preds, dtype=float), 0.0, None)


# ── NOUVEAU : Détection de drift ──────────────────────────────────────────────

def detect_forecast_drift(
    df_feat: pd.DataFrame,
    artifact: PersistedModelArtifact,
    drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
    window_months: int = DEFAULT_DRIFT_WINDOW,
) -> DriftReport:
    """
    Mesure si la performance du modèle s'est dégradée sur les derniers mois réels.

    Principe :
    - On prend les `window_months` derniers mois du dataset où TARGET est connu.
    - On prédit avec l'artefact existant (sans réentraîner).
    - On compare le WMAPE obtenu avec le WMAPE de référence stocké dans l'artefact.
    - Si dégradation > drift_threshold → drift_detected = True.

    Paramètres
    ----------
    df_feat         : features engineering (drop_target_na=False pour avoir tous les mois)
    artifact        : artefact du modèle actuel
    drift_threshold : seuil de dégradation relative (ex: 0.30 = 30 %)
    window_months   : nb de mois récents à évaluer

    Retourne
    --------
    DriftReport
    """
    ensure_columns(df_feat, ["month", "article_id", TARGET, *artifact.features], "df_feat")
    ensure_non_empty(df_feat, "df_feat")

    df = normalize_month_column(df_feat.copy(), column="month")
    df = df.dropna(subset=[TARGET]).sort_values(["month", "article_id"]).reset_index(drop=True)

    sorted_months = sorted(df["month"].dropna().unique())
    if len(sorted_months) < window_months + 1:
        logger.warning("Pas assez de mois pour la détection de drift (%s disponibles).", len(sorted_months))
        return DriftReport(
            drift_detected=False,
            wmape_reference=artifact.metrics.get("WMAPE", 0.0),
            wmape_recent=0.0,
            degradation_pct=0.0,
            drift_threshold=drift_threshold,
            months_evaluated=0,
            recommendation="incremental",
        )

    recent_months = sorted_months[-window_months:]
    df_recent = df[df["month"].isin(recent_months)].copy()

    x_raw = _prepare_feature_matrix(df_recent, artifact.features, "drift_eval")
    for col, encoder in (artifact.categorical_encoders or {}).items():
        if col in x_raw.columns:
            x_raw[col] = pd.Series(
                encoder.transform(x_raw[col].astype(str)),
                index=x_raw.index,
                dtype="int64",
            )

    y_true = pd.to_numeric(df_recent[TARGET], errors="coerce").to_numpy(dtype=float)
    y_pred = np.clip(artifact.estimator.predict(x_raw), 0.0, None)

    wmape_recent = wmape(y_true, y_pred)
    wmape_ref = float(artifact.metrics.get("WMAPE", 0.0))

    if wmape_ref < 1e-6:
        degradation_pct = 0.0
    else:
        degradation_pct = (wmape_recent - wmape_ref) / wmape_ref

    drift_detected = degradation_pct > drift_threshold
    recommendation = "full_retrain" if drift_detected else "incremental"

    logger.info(
        "Drift detection | WMAPE_ref=%.4f | WMAPE_recent=%.4f | dégradation=%.1f%% | seuil=%.1f%% | %s",
        wmape_ref,
        wmape_recent,
        degradation_pct * 100,
        drift_threshold * 100,
        recommendation.upper(),
    )

    return DriftReport(
        drift_detected=drift_detected,
        wmape_reference=wmape_ref,
        wmape_recent=wmape_recent,
        degradation_pct=round(degradation_pct, 4),
        drift_threshold=drift_threshold,
        months_evaluated=len(recent_months),
        recommendation=recommendation,
    )


# ── Registre des modèles ──────────────────────────────────────────────────────

def _model_registry() -> list[ModelSpec]:
    registry: list[ModelSpec] = [
        ModelSpec(
            name="ExtraTrees",
            factory=lambda params: ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=ESTIMATOR_N_JOBS, **params),
            param_grid={
                "n_estimators": [250],
                "max_depth": [12, None],
                "min_samples_leaf": [2],
            },
        ),
    ]
    if XGBRegressor is not None:
        registry.insert(
            0,
            ModelSpec(
                name="TweedieXGBoost",
                factory=lambda params: TweedieXGBoostRegressor(random_state=RANDOM_STATE, **params),
                param_grid={
                    "n_estimators": [400],
                    "max_depth": [4, 6],
                    "learning_rate": [0.03],
                    "tweedie_variance_power": [1.6, 1.7, 1.85],
                },
            ),
        )
    else:
        logger.warning("xgboost is not installed, XGBoost training skipped.")
    if LGBMRegressor is not None:
        registry.append(
            ModelSpec(
                name="LightGBM",
                factory=lambda params: LGBMRegressor(
                    random_state=RANDOM_STATE, n_jobs=ESTIMATOR_N_JOBS, verbose=-1, **params
                ),
                param_grid={
                    "n_estimators": [300],
                    "learning_rate": [0.03],
                    "num_leaves": [31, 63],
                    "min_child_samples": [10, 30],
                    "feature_fraction": [0.85],
                },
            )
        )
    else:
        logger.warning("lightgbm is not installed, LightGBM training skipped.")
    return registry


# ── Visualisations ────────────────────────────────────────────────────────────

def _save_prediction_plot(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(y_true[:300], label="True", linewidth=1.2)
    plt.plot(y_pred[:300], label="Pred", linewidth=1.2)
    plt.title(f"{model_name} - True vs Pred (sample)")
    plt.xlabel("Sample index")
    plt.ylabel("Demand")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{model_name}_predictions.png", dpi=120)
    plt.close()


def _save_feature_importance(estimator: Any, model_name: str, feature_names: list[str]) -> None:
    if not hasattr(estimator, "feature_importances_"):
        return
    values = np.asarray(getattr(estimator, "feature_importances_"), dtype=float)
    if values.size != len(feature_names):
        return
    order = np.argsort(values)[::-1][:20]
    top_features = [feature_names[i] for i in order]
    top_values = values[order]
    plt.figure(figsize=(9, max(4, len(order) * 0.25)))
    plt.barh(top_features[::-1], top_values[::-1])
    plt.title(f"{model_name} - Feature Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{model_name}_feature_importance.png", dpi=120)
    plt.close()


# ── Entraînement principal ────────────────────────────────────────────────────

def train_all_models(
    df_feat: pd.DataFrame | None = None,
    cutoff: str | None = None,
    save_artifacts: bool = True,
    **legacy_kwargs: Any,
) -> tuple[pd.DataFrame, PersistedModelArtifact]:
    """
    Entraîne tous les modèles du registre + baseline SeasonalNaive.
    Retourne la table de résultats et le meilleur artefact.
    La baseline est incluse dans results_table pour comparaison
    mais n'est jamais sauvegardée comme best_model.
    """
    df_feat = _resolve_df_feat_input(df_feat, legacy_kwargs, consumer_name="train_all_models")
    cutoff = cutoff or str(ML_CONFIG["cutoff"])
    n_splits = int(ML_CONFIG["n_splits"])
    scoring = str(ML_CONFIG["search_scoring"])
    verbose = int(ML_CONFIG["grid_search_verbose"])

    train_df, test_df, training_window = _prepare_train_test(df_feat, cutoff=cutoff)
    feature_cols = list(FEATURES)

    x_train_raw = _prepare_feature_matrix(train_df, feature_cols, "train_df")
    x_test_raw = _prepare_feature_matrix(test_df, feature_cols, "test_df")
    y_train = pd.to_numeric(train_df[TARGET], errors="coerce").to_numpy(dtype=float)
    y_test = pd.to_numeric(test_df[TARGET], errors="coerce").to_numpy(dtype=float)
    cv = _build_month_time_series_splits(train_df["month"], n_splits=n_splits)

    results: list[ModelRunResult] = []
    dataset_summary = asdict(summarize_dataset(df_feat))
    chronos_metadata = _chronos_metadata()

    # ── NOUVEAU : Baseline SeasonalNaive ────────────────────────────────────
    y_pred_baseline = _seasonal_naive_predict(train_df, test_df)
    baseline_metrics = _compute_metrics(y_test, y_pred_baseline)
    logger.info("SeasonalNaive baseline | metrics=%s", baseline_metrics)

    # ── Modèles ML ───────────────────────────────────────────────────────────
    for spec in _model_registry():
        logger.info("GridSearchCV started for %s", spec.name)
        x_train, x_test, encoders = _encode_categorical_columns(x_train_raw, x_test_raw)
        grid = GridSearchCV(
            estimator=spec.build(),
            param_grid=spec.param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=GRID_SEARCH_N_JOBS,
            verbose=verbose,
            error_score="raise",
        )
        grid.fit(x_train, y_train)
        best_estimator = grid.best_estimator_
        y_pred = np.clip(best_estimator.predict(x_test), 0.0, None)
        metrics = _compute_metrics(y_test, y_pred)

        # Vérifier que le modèle bat la baseline
        if metrics["WMAPE"] >= baseline_metrics["WMAPE"]:
            logger.warning(
                "%s (WMAPE=%.4f) ne bat pas la baseline SeasonalNaive (WMAPE=%.4f). "
                "Vérifier les features ou le cutoff.",
                spec.name, metrics["WMAPE"], baseline_metrics["WMAPE"],
            )

        artifact = PersistedModelArtifact(
            model_name=spec.name,
            estimator=best_estimator,
            features=feature_cols,
            categorical_encoders=encoders,
            best_params=grid.best_params_,
            metrics=metrics,
            train_size=len(train_df),
            test_size=len(test_df),
            cutoff=cutoff,
            training_window=asdict(training_window),
            dataset_summary=dataset_summary,
            metadata={
                "forecast_strategy": spec.name,
                "feature_version": "intermittent-demand-v3",
                "chronos": chronos_metadata,
                "baseline_wmape": baseline_metrics["WMAPE"],
                "beats_baseline": metrics["WMAPE"] < baseline_metrics["WMAPE"],
            },
        )

        if save_artifacts:
            save_model_artifact(artifact, MODELS_DIR / f"{spec.name.lower()}.pkl")
            _save_prediction_plot(y_true=y_test, y_pred=y_pred, model_name=spec.name)
            _save_feature_importance(best_estimator, spec.name, feature_names=feature_cols)

        results.append(ModelRunResult(
            model_name=spec.name,
            estimator=best_estimator,
            best_params=grid.best_params_,
            metrics=metrics,
            encoders=encoders,
            train_size=len(train_df),
            test_size=len(test_df),
        ))
        logger.info("%s finished | metrics=%s", spec.name, metrics)

    if not results:
        raise RuntimeError("No model was trained. Check model dependencies.")

    # ── Table de résultats avec baseline ─────────────────────────────────────
    rows = [
        {
            "Model": result.model_name,
            "MAE": result.metrics["MAE"],
            "RMSE": result.metrics["RMSE"],
            "R2": result.metrics["R2"],
            "MAPE": result.metrics["MAPE"],
            "WMAPE": result.metrics["WMAPE"],
            "BeatsBaseline": result.metrics["WMAPE"] < baseline_metrics["WMAPE"],
            "TrainRows": result.train_size,
            "TestRows": result.test_size,
        }
        for result in results
    ]
    # Ajouter la ligne baseline pour comparaison visuelle
    rows.append({
        "Model": "SeasonalNaive_baseline",
        "MAE": baseline_metrics["MAE"],
        "RMSE": baseline_metrics["RMSE"],
        "R2": baseline_metrics["R2"],
        "MAPE": baseline_metrics["MAPE"],
        "WMAPE": baseline_metrics["WMAPE"],
        "BeatsBaseline": None,
        "TrainRows": len(train_df),
        "TestRows": len(test_df),
    })
    results_table = pd.DataFrame(rows).sort_values(["WMAPE", "MAE"], ascending=[True, True])

    # Sélectionner uniquement les modèles ML qui battent réellement la baseline.
    eligible_runs = [result for result in results if result.metrics["WMAPE"] < baseline_metrics["WMAPE"]]
    if not eligible_runs:
        message = (
            "No ML model beat the SeasonalNaive baseline. "
            "best_model.pkl was not updated to avoid promoting a degraded model."
        )
        logger.error(message)
        if save_artifacts:
            results_table.to_csv(RESULTS_DIR / "all_models_results.csv", index=False)
        raise RuntimeError(message)

    best_run = min(
        eligible_runs,
        key=lambda result: (result.metrics["WMAPE"], result.metrics["MAE"]),
    )

    best_artifact = PersistedModelArtifact(
        model_name=best_run.model_name,
        estimator=best_run.estimator,
        features=feature_cols,
        categorical_encoders=best_run.encoders,
        best_params=best_run.best_params,
        metrics=best_run.metrics,
        train_size=best_run.train_size,
        test_size=best_run.test_size,
        cutoff=cutoff,
        training_window=asdict(training_window),
        dataset_summary=dataset_summary,
        metadata={
            "forecast_strategy": best_run.model_name,
            "feature_version": "intermittent-demand-v3",
            "chronos": chronos_metadata,
            "baseline_wmape": baseline_metrics["WMAPE"],
            "beats_baseline": best_run.metrics["WMAPE"] < baseline_metrics["WMAPE"],
        },
    )

    walk_forward_df = walk_forward_validation(
        df_feat=df_feat,
        model_name=best_artifact.model_name,
        best_params=best_artifact.best_params,
        n_test_months=int(ML_CONFIG["n_test_months_walk_forward"]),
    )

    if save_artifacts:
        results_table.to_csv(RESULTS_DIR / "all_models_results.csv", index=False)
        save_model_artifact(best_artifact, MODELS_DIR / "best_model.pkl")
        (RESULTS_DIR / "best_model.json").write_text(
            json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), **_artifact_metadata_dict(best_artifact)}, indent=2),
            encoding="utf-8",
        )
        walk_forward_df.to_csv(RESULTS_DIR / "walk_forward_results.csv", index=False)
        _write_training_summary(
            results_table=results_table,
            best_artifact=best_artifact,
            walk_forward_df=walk_forward_df,
            cutoff=cutoff,
            dataset_summary=dataset_summary,
        )

    return results_table, best_artifact


# ── Walk-forward validation ───────────────────────────────────────────────────

def _build_model_from_name(model_name: str, best_params: dict[str, Any]) -> Any:
    normalized_name = model_name.strip().lower()
    for spec in _model_registry():
        if spec.name.lower() == normalized_name:
            return spec.build(best_params)
    raise ValueError(f"Unsupported model name: {model_name}")


def walk_forward_validation(
    df_feat: pd.DataFrame,
    model_name: str,
    best_params: dict[str, Any],
    n_test_months: int = 3,
) -> pd.DataFrame:
    ensure_columns(df_feat, ["month", "article_id", TARGET, *FEATURES], "df_feat")
    ensure_non_empty(df_feat, "df_feat")

    df = normalize_month_column(df_feat, column="month", frame_name="df_feat")
    df = df.dropna(subset=[TARGET]).sort_values(["month", "article_id"]).reset_index(drop=True)

    sorted_months = sorted(df["month"].dropna().unique())
    if len(sorted_months) < n_test_months + 2:
        logger.warning("Insufficient history for walk-forward validation.")
        return pd.DataFrame(columns=["target_month", "MAE", "WMAPE", "Bias", "baseline_WMAPE", "beats_baseline"])

    rows: list[dict[str, Any]] = []
    base_model = _build_model_from_name(model_name, best_params)

    for index in range(n_test_months, 0, -1):
        target_month = pd.Timestamp(sorted_months[-index])
        feature_month = target_month - pd.DateOffset(months=1)
        train = df[df["month"] < feature_month].dropna(subset=[TARGET]).copy()
        test = df[df["month"] == feature_month].dropna(subset=[TARGET]).copy()
        if train.empty or test.empty:
            continue

        x_train_raw = _prepare_feature_matrix(train, list(FEATURES), "walk_forward_train")
        x_test_raw = _prepare_feature_matrix(test, list(FEATURES), "walk_forward_test")
        x_train, x_test, _ = _encode_categorical_columns(x_train_raw, x_test_raw)
        y_train = pd.to_numeric(train[TARGET], errors="coerce").to_numpy(dtype=float)
        y_test = pd.to_numeric(test[TARGET], errors="coerce").to_numpy(dtype=float)

        model = clone(base_model)
        model.fit(x_train, y_train)
        y_pred = np.clip(model.predict(x_test), 0.0, None)

        # NOUVEAU : comparer avec la baseline sur ce même split
        y_pred_naive = _seasonal_naive_predict(train, test)
        baseline_wmape = wmape(y_test, y_pred_naive)
        model_wmape = wmape(y_test, y_pred)

        rows.append({
            "target_month": target_month.strftime("%Y-%m"),
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "WMAPE": float(model_wmape),
            "Bias": float(np.mean(y_pred - y_test)),
            "baseline_WMAPE": float(baseline_wmape),
            "beats_baseline": model_wmape < baseline_wmape,
        })

    return pd.DataFrame(rows)


# ── Retraining incrémental avec détection de drift ───────────────────────────

def retrain_best_model_with_new_data(
    df_feat: pd.DataFrame | None = None,
    recent_months: int | None = None,
    drift_threshold: float | None = None,
    force_full_retrain: bool = False,
    **legacy_kwargs: Any,
) -> PersistedModelArtifact:
    """
    Réentraîne le meilleur modèle sur les données récentes.

    Nouveauté : avant de faire un retrain incrémental, on mesure le drift.
    Si le WMAPE s'est dégradé de plus de drift_threshold, on déclenche
    un full retrain (train_all_models) au lieu d'un simple retrain incrémental.

    Paramètres
    ----------
    df_feat             : features engineering (drop_target_na=True)
    recent_months       : fenêtre en mois pour le retrain incrémental
    drift_threshold     : seuil de dégradation relative (None = valeur config)
    force_full_retrain  : forcer un full retrain sans détection de drift
    """
    df_feat = _resolve_df_feat_input(df_feat, legacy_kwargs, consumer_name="retrain_best_model_with_new_data")

    best_path = MODELS_DIR / "best_model.pkl"
    if not best_path.exists():
        logger.info("No best model found. Running full train_all_models.")
        _, artifact = train_all_models(df_feat=df_feat, cutoff=str(ML_CONFIG["cutoff"]), save_artifacts=True)
        return artifact

    artifact = load_model_artifact(best_path)
    threshold = float(drift_threshold if drift_threshold is not None else DEFAULT_DRIFT_THRESHOLD)

    # ── Détection de drift ───────────────────────────────────────────────────
    if not force_full_retrain:
        drift_report = detect_forecast_drift(
            df_feat=df_feat,
            artifact=artifact,
            drift_threshold=threshold,
            window_months=DEFAULT_DRIFT_WINDOW,
        )
        # Sauvegarder le rapport de drift
        drift_path = RESULTS_DIR / "drift_report.json"
        drift_path.write_text(
            json.dumps({
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "drift_detected": drift_report.drift_detected,
                "wmape_reference": drift_report.wmape_reference,
                "wmape_recent": drift_report.wmape_recent,
                "degradation_pct": drift_report.degradation_pct,
                "drift_threshold": drift_report.drift_threshold,
                "months_evaluated": drift_report.months_evaluated,
                "recommendation": drift_report.recommendation,
            }, indent=2),
            encoding="utf-8",
        )

        if drift_report.drift_detected:
            logger.warning(
                "Drift détecté (dégradation=%.1f%% > seuil=%.1f%%) — full retrain déclenché.",
                drift_report.degradation_pct * 100,
                drift_report.drift_threshold * 100,
            )
            _, new_artifact = train_all_models(
                df_feat=df_feat,
                cutoff=str(ML_CONFIG["cutoff"]),
                save_artifacts=True,
            )
            return new_artifact

    # ── Retrain incrémental standard ─────────────────────────────────────────
    recent_months_int = int(recent_months or ML_CONFIG["recent_months_retrain"])

    ensure_columns(df_feat, ["month", "article_id", TARGET, *artifact.features], "df_feat")
    ensure_non_empty(df_feat, "df_feat")
    data = normalize_month_column(df_feat, column="month", frame_name="df_feat")
    data = data.dropna(subset=[TARGET]).sort_values(["month", "article_id"]).reset_index(drop=True)
    ensure_non_empty(data, "retraining_df")

    max_month = data["month"].max()
    min_keep = max_month - pd.DateOffset(months=recent_months_int)
    data = data[data["month"] >= min_keep].copy()
    ensure_non_empty(data, "retraining_df_recent_window")

    x_raw = _prepare_feature_matrix(data, artifact.features, "retraining_df")
    x_encoded, _, encoders = _encode_categorical_columns(x_raw)
    y = pd.to_numeric(data[TARGET], errors="coerce").to_numpy(dtype=float)

    model = _build_model_from_name(artifact.model_name, artifact.best_params)
    model.fit(x_encoded, y)

    refreshed_artifact = PersistedModelArtifact(
        model_name=artifact.model_name,
        estimator=model,
        features=list(artifact.features),
        categorical_encoders=encoders,
        best_params=dict(artifact.best_params),
        metrics=dict(artifact.metrics),
        train_size=len(data),
        test_size=0,
        cutoff=max_month.strftime("%Y-%m"),
        training_window={
            "retrain_start": data["month"].min().strftime("%Y-%m"),
            "retrain_end": data["month"].max().strftime("%Y-%m"),
            "recent_months": str(recent_months_int),
        },
        dataset_summary=asdict(summarize_dataset(data)),
        metadata=dict(artifact.metadata),
    )
    save_model_artifact(refreshed_artifact, best_path)
    logger.info(
        "Incremental retraining completed | model=%s | rows=%s | months=%s",
        artifact.model_name, len(data), recent_months_int,
    )
    return refreshed_artifact
