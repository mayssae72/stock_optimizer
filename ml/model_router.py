"""
model_router.py
---------------
Route chaque article vers le modèle de forecasting le plus adapté à son profil,
puis agrège les prédictions en un seul DataFrame unifié.

Logique de routage (par ordre de priorité) :
  1. discontinué / dormant non-trainable → prévision 0 ou naive_mean
  2. nouveau                              → naive_mean (moyenne glissante)
  3. saisonnier                           → Prophet si disponible, sinon Chronos, sinon XGBoost
  4. intermittent                         → CrostonOptimized (statsforecast), sinon naive_mean
  5. actif                                → meilleur modèle global (XGBoost / LightGBM)

Le routeur accepte en entrée :
  - df_monthly       : historique mensuel complet
  - article_status_df: sortie de article_classifier.classify_articles()
  - global_artifact  : PersistedModelArtifact du meilleur modèle global (pour les actifs)
  - df_features      : features engineering déjà calculées (pour les actifs)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ml.contracts import PersistedModelArtifact, ensure_columns, ensure_non_empty

logger = logging.getLogger(__name__)

# ── Disponibilité des dépendances optionnelles ───────────────────────────────
try:
    from statsforecast import StatsForecast
    from statsforecast.models import CrostonOptimized
    _CROSTON_AVAILABLE = True
except ImportError:
    _CROSTON_AVAILABLE = False
    logger.warning("statsforecast non installé — Croston désactivé, fallback naive_mean.")

try:
    from prophet import Prophet as _Prophet
    _PROPHET_AVAILABLE = True
except ImportError:
    _PROPHET_AVAILABLE = False
    logger.warning("prophet non installé — saisonniers routés vers Chronos ou XGBoost.")

try:
    from ml.chronos_adapter import chronos_is_available, forecast_next_month_with_chronos
    _CHRONOS_AVAILABLE = chronos_is_available()
except ImportError:
    _CHRONOS_AVAILABLE = False


# ── Modèles naïfs ─────────────────────────────────────────────────────────────

def _naive_mean_forecast(df_monthly: pd.DataFrame, article_ids: list[str], n_months: int = 6) -> pd.DataFrame:
    """
    Prévision naïve : moyenne des N derniers mois avec ventes > 0.
    Utilisée pour les articles nouveaux, dormants, ou en fallback.
    """
    if not article_ids:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])

    df = df_monthly[df_monthly["article_id"].isin(article_ids)].copy()
    df["qty_sold"] = pd.to_numeric(df["qty_sold"], errors="coerce").fillna(0.0)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df = df.sort_values(["article_id", "month"])

    rows: list[dict[str, Any]] = []
    for article_id, grp in df.groupby("article_id"):
        recent = grp.tail(n_months)
        positive = recent[recent["qty_sold"] > 0]["qty_sold"]
        pred = float(positive.mean()) if len(positive) > 0 else 0.0
        rows.append({"article_id": str(article_id), "qty_predicted": round(pred, 4), "model_used": "naive_mean"})

    return pd.DataFrame(rows)


def _zero_forecast(article_ids: list[str]) -> pd.DataFrame:
    """Prévision = 0 pour les articles discontinués."""
    if not article_ids:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])
    return pd.DataFrame([
        {"article_id": str(a), "qty_predicted": 0.0, "model_used": "zero_discontinued"}
        for a in article_ids
    ])


# ── Croston (intermittents) ───────────────────────────────────────────────────

def _croston_forecast(df_monthly: pd.DataFrame, article_ids: list[str]) -> pd.DataFrame:
    """
    Prévision CrostonOptimized via statsforecast pour les articles intermittents.
    Fallback automatique vers naive_mean si statsforecast absent ou série trop courte.
    """
    if not article_ids:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])

    if not _CROSTON_AVAILABLE:
        logger.info("Croston indisponible — fallback naive_mean pour %s articles intermittents", len(article_ids))
        return _naive_mean_forecast(df_monthly, article_ids)

    df = df_monthly[df_monthly["article_id"].isin(article_ids)].copy()
    df["qty_sold"] = pd.to_numeric(df["qty_sold"], errors="coerce").fillna(0.0)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df = df.sort_values(["article_id", "month"])

    # statsforecast attend : unique_id, ds, y
    sf_df = df.rename(columns={"article_id": "unique_id", "month": "ds", "qty_sold": "y"})
    sf_df = sf_df[["unique_id", "ds", "y"]].dropna(subset=["ds"])

    # Filtrer articles avec historique suffisant (>= 4 mois)
    counts = sf_df.groupby("unique_id")["y"].count()
    valid_ids = counts[counts >= 4].index.tolist()
    short_ids = [a for a in article_ids if a not in valid_ids]

    results: list[pd.DataFrame] = []

    if valid_ids:
        try:
            sf_valid = sf_df[sf_df["unique_id"].isin(valid_ids)].copy()
            sf = StatsForecast(models=[CrostonOptimized()], freq="MS", n_jobs=-1)
            forecast = sf.forecast(df=sf_valid, h=1)
            # statsforecast retourne une colonne 'CrostonOptimized'
            pred_col = [c for c in forecast.columns if "Croston" in c]
            if pred_col:
                forecast = forecast.rename(columns={pred_col[0]: "qty_predicted"})
                forecast["qty_predicted"] = forecast["qty_predicted"].clip(lower=0.0).round(4)
                forecast["model_used"] = "croston_optimized"
                forecast = forecast.rename(columns={"unique_id": "article_id"}).reset_index()
                results.append(forecast[["article_id", "qty_predicted", "model_used"]])
            else:
                logger.warning("Colonnes Croston introuvables — fallback naive_mean")
                results.append(_naive_mean_forecast(df_monthly, valid_ids))
        except Exception:
            logger.exception("Erreur Croston — fallback naive_mean pour %s articles", len(valid_ids))
            results.append(_naive_mean_forecast(df_monthly, valid_ids))

    if short_ids:
        results.append(_naive_mean_forecast(df_monthly, short_ids))

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame(
        columns=["article_id", "qty_predicted", "model_used"]
    )


# ── Prophet (saisonniers) ─────────────────────────────────────────────────────

def _prophet_forecast(df_monthly: pd.DataFrame, article_ids: list[str]) -> pd.DataFrame:
    """
    Prévision Prophet article par article pour les articles saisonniers.
    Fallback Chronos si Prophet absent, puis XGBoost global, puis naive_mean.
    """
    if not article_ids:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])

    if not _PROPHET_AVAILABLE:
        logger.info("Prophet indisponible — %s articles saisonniers routés vers Chronos/naive", len(article_ids))
        if _CHRONOS_AVAILABLE:
            return _chronos_group_forecast(df_monthly, article_ids)
        return _naive_mean_forecast(df_monthly, article_ids)

    df = df_monthly[df_monthly["article_id"].isin(article_ids)].copy()
    df["qty_sold"] = pd.to_numeric(df["qty_sold"], errors="coerce").fillna(0.0)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df = df.sort_values(["article_id", "month"])

    rows: list[dict[str, Any]] = []
    for article_id, grp in df.groupby("article_id"):
        prophet_df = grp.rename(columns={"month": "ds", "qty_sold": "y"})[["ds", "y"]].dropna()
        if len(prophet_df) < 6:
            pred = float(prophet_df["y"].mean()) if len(prophet_df) > 0 else 0.0
            rows.append({"article_id": str(article_id), "qty_predicted": round(max(pred, 0.0), 4), "model_used": "naive_mean_prophet_fallback"})
            continue
        try:
            model = _Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode="multiplicative",
                interval_width=0.80,
            )
            model.fit(prophet_df)
            future = model.make_future_dataframe(periods=1, freq="MS")
            forecast = model.predict(future)
            yhat = float(forecast["yhat"].iloc[-1])
            rows.append({
                "article_id": str(article_id),
                "qty_predicted": round(max(yhat, 0.0), 4),
                "model_used": "prophet",
            })
        except Exception:
            logger.warning("Prophet échoué pour article %s — fallback naive_mean", article_id)
            pred = float(prophet_df["y"].mean()) if len(prophet_df) > 0 else 0.0
            rows.append({"article_id": str(article_id), "qty_predicted": round(max(pred, 0.0), 4), "model_used": "naive_mean_prophet_fallback"})

    return pd.DataFrame(rows)


def _chronos_group_forecast(df_monthly: pd.DataFrame, article_ids: list[str]) -> pd.DataFrame:
    """Appel groupé à Chronos pour un sous-ensemble d'articles."""
    if not _CHRONOS_AVAILABLE or not article_ids:
        return _naive_mean_forecast(df_monthly, article_ids)
    df_subset = df_monthly[df_monthly["article_id"].isin(article_ids)].copy()
    try:
        from config import ML_CONFIG
        result = forecast_next_month_with_chronos(
            df_features=df_subset,
            model_id=str(ML_CONFIG["chronos_model_id"]),
            device_map=str(ML_CONFIG["chronos_device_map"]),
            num_samples=int(ML_CONFIG["chronos_num_samples"]),
        )
        result = result.rename(columns={"chronos_qty_predicted": "qty_predicted"})
        result["model_used"] = "chronos"
        return result[["article_id", "qty_predicted", "model_used"]]
    except Exception:
        logger.exception("Chronos échoué — fallback naive_mean")
        return _naive_mean_forecast(df_monthly, article_ids)


# ── Modèle global XGBoost/LightGBM (articles actifs) ─────────────────────────

def _global_model_forecast(
    df_features: pd.DataFrame,
    article_ids: list[str],
    global_artifact: PersistedModelArtifact,
) -> pd.DataFrame:
    """
    Prévision via le modèle global déjà entraîné (XGBoost ou LightGBM).
    Identique à predict.predict_next_month() mais restreint aux article_ids fournis.
    """
    if not article_ids or df_features is None or df_features.empty:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])

    from ml.contracts import normalize_month_column, coerce_numeric_columns
    from ml.demand_models import apply_prediction_sanity_bounds

    df = normalize_month_column(df_features, column="month")
    df["article_id"] = df["article_id"].astype(str)
    df = df[df["article_id"].isin(article_ids)].copy()

    if df.empty:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])

    last_month = df["month"].max()
    x_pred = df[df["month"] == last_month].copy()

    if x_pred.empty:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used"])

    # Appliquer les encoders catégoriels
    x_matrix = x_pred[global_artifact.features].copy().fillna(0.0)
    for col, encoder in (global_artifact.categorical_encoders or {}).items():
        if col in x_matrix.columns:
            x_matrix[col] = pd.Series(
                encoder.transform(x_matrix[col].astype(str)),
                index=x_matrix.index,
                dtype="int64",
            )

    y_pred = np.clip(global_artifact.estimator.predict(x_matrix), 0.0, None)
    y_pred = apply_prediction_sanity_bounds(y_pred, x_pred)

    return pd.DataFrame({
        "article_id": x_pred["article_id"].values,
        "qty_predicted": np.round(y_pred, 4),
        "model_used": global_artifact.model_name,
    })


# ── API publique ──────────────────────────────────────────────────────────────

def route_and_forecast(
    df_monthly: pd.DataFrame,
    article_status_df: pd.DataFrame,
    global_artifact: PersistedModelArtifact | None,
    df_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Point d'entrée principal du routeur.

    Pour chaque article, choisit le modèle selon son statut et produit
    une prévision pour le mois M+1.

    Paramètres
    ----------
    df_monthly         : historique mensuel complet (article_id, month, qty_sold)
    article_status_df  : sortie de article_classifier.classify_articles()
    global_artifact    : meilleur modèle global (PersistedModelArtifact), optionnel si aucun article actif
    df_features        : features engineering (nécessaire pour les articles actifs)

    Retourne
    --------
    DataFrame avec colonnes : article_id, qty_predicted, model_used, status
    """
    ensure_columns(df_monthly, ["article_id", "month", "qty_sold"], "df_monthly")
    ensure_columns(article_status_df, ["article_id", "status", "is_trainable", "recommended_model"], "article_status_df")
    ensure_non_empty(df_monthly, "df_monthly")

    df_monthly = df_monthly.copy()
    df_monthly["article_id"] = df_monthly["article_id"].astype(str)
    article_status_df = article_status_df.copy()
    article_status_df["article_id"] = article_status_df["article_id"].astype(str)

    # ── Segmenter par statut ────────────────────────────────────────────────
    def _ids(status_list: list[str]) -> list[str]:
        return article_status_df.loc[
            article_status_df["status"].isin(status_list), "article_id"
        ].tolist()

    ids_discontinued = _ids(["discontinué"])
    ids_dormant      = _ids(["dormant"])
    ids_nouveau      = _ids(["nouveau"])
    ids_seasonal     = _ids(["saisonnier"])
    ids_intermittent = _ids(["intermittent"])
    ids_actif        = _ids(["actif"])

    logger.info(
        "Routing | discontinué=%s | dormant=%s | nouveau=%s | "
        "saisonnier=%s | intermittent=%s | actif=%s",
        len(ids_discontinued), len(ids_dormant), len(ids_nouveau),
        len(ids_seasonal), len(ids_intermittent), len(ids_actif),
    )

    # ── Prévisions par groupe ───────────────────────────────────────────────
    chunks: list[pd.DataFrame] = []

    if ids_discontinued:
        chunks.append(_zero_forecast(ids_discontinued))

    if ids_dormant:
        chunks.append(_naive_mean_forecast(df_monthly, ids_dormant))

    if ids_nouveau:
        chunks.append(_naive_mean_forecast(df_monthly, ids_nouveau))

    if ids_seasonal:
        chunks.append(_prophet_forecast(df_monthly, ids_seasonal))

    if ids_intermittent:
        chunks.append(_croston_forecast(df_monthly, ids_intermittent))

    if ids_actif:
        if global_artifact is None:
            logger.warning("No global artifact available for active articles — fallback naive_mean")
            chunks.append(_naive_mean_forecast(df_monthly, ids_actif))
        elif df_features is not None and not df_features.empty:
            chunks.append(_global_model_forecast(df_features, ids_actif, global_artifact))
        else:
            logger.warning("df_features manquant pour les actifs — fallback naive_mean")
            chunks.append(_naive_mean_forecast(df_monthly, ids_actif))

    if not chunks:
        return pd.DataFrame(columns=["article_id", "qty_predicted", "model_used", "status"])

    result = pd.concat(chunks, ignore_index=True)
    result["qty_predicted"] = pd.to_numeric(result["qty_predicted"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # Ajouter le statut pour traçabilité
    result = result.merge(
        article_status_df[["article_id", "status"]],
        on="article_id",
        how="left",
    )

    # Dédupliquer (sécurité)
    result = result.drop_duplicates(subset=["article_id"]).reset_index(drop=True)

    logger.info(
        "Routing forecast done | total=%s | models=%s",
        len(result),
        result["model_used"].value_counts().to_dict(),
    )
    return result


def build_routing_summary(result_df: pd.DataFrame) -> pd.DataFrame:
    """
    Résumé statistique du routing : nb articles par modèle,
    qty_predicted moyenne, min, max.
    Utile pour logger dans un rapport ou un JSON de run.
    """
    if result_df.empty or "model_used" not in result_df.columns:
        return pd.DataFrame()

    summary = (
        result_df.groupby("model_used")["qty_predicted"]
        .agg(nb_articles="count", qty_mean="mean", qty_min="min", qty_max="max")
        .round(3)
        .reset_index()
    )
    return summary
