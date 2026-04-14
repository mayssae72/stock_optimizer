from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from ml.abc_classification import apply_abc_to_dataframe, classify_articles_abc
from ml.article_classifier import classify_articles, filter_trainable_articles  # NOUVEAU
from ml.contracts import ensure_columns, ensure_non_empty, normalize_month_column
from ml.data_pipeline import build_dataset_from_mysql, save_dataframe
from ml.feature_engineering import TARGET, create_features
from ml.model_router import route_and_forecast
from ml.predict import load_best_model, save_predictions
from ml.stock_optimizer import optimize_stock_levels
from ml.supplier_recommendation import recommend_best_suppliers
from ml.train import retrain_best_model_with_new_data, train_all_models

logger = logging.getLogger(__name__)


def _write_pipeline_manifest(name: str, outputs: dict[str, Path], extra: dict[str, object] | None = None) -> Path:
    manifest_path = RESULTS_DIR / f"{name}_manifest.json"
    payload: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pipeline": name,
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    if extra:
        payload.update(extra)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def _refresh_cached_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_daily, df_monthly, raw_stock = build_dataset_from_mysql()
    save_dataframe(df_daily, "df_daily.csv")
    save_dataframe(df_monthly, "df_monthly.csv")
    if not raw_stock.empty:
        save_dataframe(raw_stock, "raw_stock.csv")
    return df_daily, df_monthly, raw_stock


def _load_or_refresh_source_datasets(refresh_source: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly_path = DATA_DIR / "df_monthly.csv"
    raw_stock_path = DATA_DIR / "raw_stock.csv"

    if refresh_source:
        try:
            _, df_monthly, raw_stock = _refresh_cached_datasets()
            ensure_non_empty(df_monthly, "df_monthly")
            return df_monthly, raw_stock
        except Exception:
            logger.exception("Source refresh failed. Falling back to cached CSV datasets.")
            if not monthly_path.exists():
                raise

    if not monthly_path.exists():
        raise FileNotFoundError(f"Monthly dataset not found at {monthly_path}")

    df_monthly = pd.read_csv(monthly_path)
    raw_stock = pd.read_csv(raw_stock_path) if raw_stock_path.exists() else pd.DataFrame()
    ensure_non_empty(df_monthly, "df_monthly")
    return df_monthly, raw_stock


def _ensure_best_model(df_features: pd.DataFrame, cutoff: str | None = None) -> None:
    best_model_path = MODELS_DIR / "best_model.pkl"
    if best_model_path.exists():
        return
    logger.warning("best_model.pkl is missing. A full training run will be executed before forecasting.")
    train_all_models(df_feat=df_features, cutoff=cutoff, save_artifacts=True)


def _build_feature_snapshot(df_features_all: pd.DataFrame) -> pd.DataFrame:
    normalized = normalize_month_column(df_features_all, column="month", frame_name="df_features_all")
    ensure_columns(normalized, ["article_id", "rolling_std_3m", "stock_calc"], "df_features_all")
    last_month = normalized["month"].max()
    snapshot = normalized[normalized["month"] == last_month][["article_id", "rolling_std_3m", "stock_calc"]].copy()
    ensure_non_empty(snapshot, "feature_snapshot")
    return snapshot


def _build_last_real_stock(raw_stock: pd.DataFrame) -> pd.DataFrame:
    """Extrait le dernier stock réel par article depuis la table article_stock."""
    if raw_stock is None or raw_stock.empty:
        return pd.DataFrame(columns=["article_id", "stock_reel"])
    stock = raw_stock.copy()
    stock["article_id"] = stock["article_id"].astype(str)
    stock["date"] = pd.to_datetime(stock["date"], errors="coerce")
    stock = stock.dropna(subset=["date"])
    last_stock = (
        stock.sort_values("date")
        .groupby("article_id", as_index=False)
        .last()[["article_id", "stock_qty"]]
        .rename(columns={"stock_qty": "stock_reel"})
    )
    return last_stock


def _build_routed_prediction_output(
    df_monthly: pd.DataFrame,
    article_status: pd.DataFrame,
    df_features_all: pd.DataFrame,
    cutoff: str | None = None,
) -> pd.DataFrame:
    normalized_monthly = normalize_month_column(df_monthly, column="month", frame_name="df_monthly")
    next_month_label = (normalized_monthly["month"].max() + pd.DateOffset(months=1)).strftime("%Y-%m")

    global_artifact = None
    active_articles = article_status["status"].eq("actif").any()
    usable_training_rows = not df_features_all.empty and df_features_all[TARGET].notna().any()
    if active_articles and usable_training_rows:
        _ensure_best_model(df_features_all[df_features_all[TARGET].notna()].copy(), cutoff=cutoff)
        global_artifact = load_best_model()

    routed = route_and_forecast(
        df_monthly=normalized_monthly,
        article_status_df=article_status,
        global_artifact=global_artifact,
        df_features=df_features_all,
    )
    routed["mois_predit"] = next_month_label
    routed["flag"] = routed["status"].map(
        {
            "intermittent": "rare_article_intermittent",
            "nouveau": "new_article_low_history",
            "dormant": "dormant_article_naive",
            "discontinué": "discontinued_article_zero_forecast",
        }
    ).fillna("")
    return routed.sort_values(["status", "qty_predicted"], ascending=[True, False]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE 1 : Entraînement complet
# Modification : on filtre les articles non-trainables AVANT create_features
# pour ne pas entraîner sur des articles dormants / discontinués / nouveaux.
# ─────────────────────────────────────────────────────────────────────────────
def run_training_pipeline(cutoff: str | None = None) -> dict[str, Path]:
    df_daily, df_monthly, raw_stock = _refresh_cached_datasets()

    # NOUVEAU — classifier les articles et ne garder que les trainables
    article_status = classify_articles(df_monthly)
    df_monthly_trainable = filter_trainable_articles(df_monthly, article_status)

    # Sauvegarder le statut des articles pour traçabilité
    article_status_path = RESULTS_DIR / "article_status.csv"
    article_status.to_csv(article_status_path, index=False)

    # create_features reçoit uniquement les articles actifs/intermittents/saisonniers
    df_features = create_features(df_monthly_trainable, drop_target_na=True)

    outputs = {
        "df_daily": DATA_DIR / "df_daily.csv",
        "df_monthly": DATA_DIR / "df_monthly.csv",
        "df_features": save_dataframe(df_features, "df_features.csv"),
        "article_status": article_status_path,  # NOUVEAU
    }
    if not raw_stock.empty:
        outputs["raw_stock"] = DATA_DIR / "raw_stock.csv"

    results_table, _ = train_all_models(df_feat=df_features, cutoff=cutoff, save_artifacts=True)
    outputs["results"] = RESULTS_DIR / "all_models_results.csv"
    results_table.to_csv(outputs["results"], index=False)
    outputs["manifest"] = _write_pipeline_manifest(
        "training",
        outputs,
        extra={"cutoff": cutoff},
    )

    logger.info("Training pipeline completed.")
    return outputs


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE 2 : Forecast + optimisation stock
# Modification : on classe les articles pour exclure les discontinués du stock
# et on sauvegarde le statut dans les outputs.
# ─────────────────────────────────────────────────────────────────────────────
def run_forecast_and_optimization(
    cutoff: str | None = None,
    *,
    df_monthly: pd.DataFrame | None = None,
    raw_stock: pd.DataFrame | None = None,
    article_status: pd.DataFrame | None = None,
    refresh_source: bool = True,
) -> dict[str, Path]:
    if df_monthly is None or raw_stock is None:
        df_monthly, raw_stock = _load_or_refresh_source_datasets(refresh_source=refresh_source)

    # NOUVEAU — classifier AVANT create_features
    article_status = article_status if article_status is not None else classify_articles(df_monthly)
    df_monthly_trainable = filter_trainable_articles(df_monthly, article_status)

    # Pour le forecast on garde drop_target_na=False (on veut prévoir le mois prochain)
    # mais on utilise uniquement les articles trainables pour les features ML
    df_features_all = create_features(df_monthly_trainable, drop_target_na=False)
    pred_df = _build_routed_prediction_output(
        df_monthly=df_monthly,
        article_status=article_status,
        df_features_all=df_features_all,
        cutoff=cutoff,
    )
    pred_path = save_predictions(pred_df)

    # Sauvegarder le statut des articles
    article_status_path = RESULTS_DIR / "article_status.csv"
    article_status.to_csv(article_status_path, index=False)

    abc_df = classify_articles_abc(df_monthly)
    abc_path = RESULTS_DIR / "abc_classification.csv"
    abc_df.to_csv(abc_path, index=False)

    feature_snapshot = _build_feature_snapshot(df_features_all)
    last_real_stock = _build_last_real_stock(raw_stock)

    stock_input = pred_df[pred_df["status"] != "discontinué"].copy()
    stock_df = optimize_stock_levels(stock_input, feature_snapshot, abc_df, last_real_stock=last_real_stock)
    stock_path = RESULTS_DIR / "stock_recommendations.csv"
    stock_df.to_csv(stock_path, index=False)

    suppliers_path = DATA_DIR / "supplier_offers.csv"
    supplier_out_path = RESULTS_DIR / "supplier_recommendations.csv"
    if suppliers_path.exists():
        supplier_offers = pd.read_csv(suppliers_path)
        supplier_rec = recommend_best_suppliers(supplier_offers)
    else:
        supplier_rec = pd.DataFrame(columns=["article_id", "fournisseur_recommande", "score_confiance"])
    supplier_rec.to_csv(supplier_out_path, index=False)

    enriched_stock = apply_abc_to_dataframe(stock_df, abc_df)
    enriched_stock_path = RESULTS_DIR / "stock_recommendations_enriched.csv"
    enriched_stock.to_csv(enriched_stock_path, index=False)

    outputs = {
        "predictions": pred_path,
        "abc": abc_path,
        "article_status": article_status_path,  # NOUVEAU
        "stock": stock_path,
        "suppliers": supplier_out_path,
        "stock_enriched": enriched_stock_path,
    }
    outputs["manifest"] = _write_pipeline_manifest("forecast", outputs)

    logger.info("Forecast + optimization pipeline completed.")
    return outputs


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE 3 : Retraining mensuel
# Modification : on filtre les articles trainables avant create_features,
# comme dans run_training_pipeline.
# ─────────────────────────────────────────────────────────────────────────────
def run_monthly_retraining() -> dict[str, Path]:
    df_monthly, raw_stock = _load_or_refresh_source_datasets(refresh_source=True)

    # NOUVEAU — même logique que les deux pipelines ci-dessus
    article_status = classify_articles(df_monthly)
    df_monthly_trainable = filter_trainable_articles(df_monthly, article_status)

    df_features = create_features(df_monthly_trainable, drop_target_na=True)
    retrain_best_model_with_new_data(df_feat=df_features, recent_months=None)

    forecast_outputs = run_forecast_and_optimization(
        df_monthly=df_monthly,
        raw_stock=raw_stock,
        article_status=article_status,
        refresh_source=False,
    )
    outputs = {key: value for key, value in forecast_outputs.items() if key != "manifest"}
    outputs["manifest"] = _write_pipeline_manifest(
        "monthly_retraining",
        outputs,
        extra={"forecast_manifest": str(forecast_outputs["manifest"])},
    )
    logger.info("Monthly retraining completed.")
    return outputs
