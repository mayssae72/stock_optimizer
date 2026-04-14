"""
article_classifier.py
---------------------
Classifie chaque article selon son statut d'activité avant tout entraînement ou prédiction.

Statuts possibles :
  - actif       : ventes régulières et récentes
  - intermittent: ventes sporadiques mais encore présentes
  - saisonnier  : ventes concentrées sur certains mois de l'année
  - dormant     : plus de ventes depuis N mois mais historique existant
  - discontinué : aucune vente sur toute la période récente longue
  - nouveau     : moins de min_history_months de recul

Ce module est appelé en amont du model_router pour orienter le choix du modèle
et en amont de l'optimisation stock pour exclure les articles discontinués.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml.contracts import ensure_columns, ensure_non_empty

logger = logging.getLogger(__name__)

# ── Seuils par défaut (tous surchargeables via policy dict) ──────────────────
DEFAULT_POLICY: dict[str, Any] = {
    # Nb de mois sans vente pour passer dormant
    "dormant_months": 3,
    # Nb de mois sans vente pour passer discontinué
    "discontinued_months": 6,
    # Nb minimum de mois d'historique pour ne pas être "nouveau"
    "min_history_months": 6,
    # Part de mois actifs sur 12m pour être considéré "actif" (pas intermittent)
    "active_pct_threshold": 0.50,
    # Coefficient de variation max pour détecter la saisonnalité
    "seasonality_cv_threshold": 1.2,
    # Nb de mois avec ventes > 0 pour déclencher le test de saisonnalité
    "seasonality_min_active_months": 4,
}


# ── Dataclass de résultat ────────────────────────────────────────────────────
@dataclass(frozen=True)
class ArticleStatus:
    article_id: str
    status: str          # actif | intermittent | saisonnier | dormant | discontinué | nouveau
    months_since_last_sale: int
    history_months: int
    pct_active_12m: float
    avg_monthly_qty: float
    is_trainable: bool   # False → ne pas entraîner un modèle ML dessus
    recommended_model: str  # hint pour model_router


# ── Fonctions privées ────────────────────────────────────────────────────────

def _months_since_last_sale(series: pd.Series) -> int:
    """Nombre de mois consécutifs sans vente à la fin de la série."""
    values = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    count = 0
    for v in reversed(values):
        if v > 0:
            break
        count += 1
    return count


def _trim_leading_zero_history(series: pd.Series) -> pd.Series:
    """Ignore le padding historique artificiel avant la première vente réelle."""
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).sort_index()
    positive_mask = numeric > 0
    if not positive_mask.any():
        return numeric
    first_sale_month = positive_mask.idxmax()
    return numeric.loc[first_sale_month:].copy()


def _is_seasonal(monthly_qty: pd.Series, min_active: int, cv_threshold: float) -> bool:
    """
    Détecte une saisonnalité simple : la variance inter-mois est élevée
    et les ventes sont concentrées sur moins de la moitié des mois de l'année.
    On utilise le coefficient de variation (std/mean) sur les moyennes par mois.
    """
    active = monthly_qty[monthly_qty > 0]
    if len(active) < min_active:
        return False
    # Regrouper par numéro de mois (1-12) pour avoir la moyenne par mois calendaire
    month_avg = monthly_qty.groupby(monthly_qty.index.month).mean()
    if month_avg.mean() < 1e-6:
        return False
    cv = float(month_avg.std() / month_avg.mean())
    return cv > cv_threshold


def _classify_single(
    article_id: str,
    series: pd.Series,       # série mensuelle de qty_sold indexée par pd.Timestamp
    policy: dict[str, Any],
) -> ArticleStatus:
    """Classe un article à partir de sa série temporelle mensuelle."""

    dormant_thr: int = int(policy["dormant_months"])
    discontinued_thr: int = int(policy["discontinued_months"])
    min_hist: int = int(policy["min_history_months"])
    active_pct_thr: float = float(policy["active_pct_threshold"])
    cv_thr: float = float(policy["seasonality_cv_threshold"])
    seas_min: int = int(policy["seasonality_min_active_months"])

    series = _trim_leading_zero_history(series)
    history_months = len(series)
    avg_monthly_qty = float(series.mean())
    msls = _months_since_last_sale(series)

    # ── Nouveau : pas assez d'historique ────────────────────────────────────
    if history_months < min_hist:
        return ArticleStatus(
            article_id=article_id,
            status="nouveau",
            months_since_last_sale=msls,
            history_months=history_months,
            pct_active_12m=0.0,
            avg_monthly_qty=avg_monthly_qty,
            is_trainable=False,
            recommended_model="naive_mean",
        )

    # ── Discontinué : longue absence de ventes ──────────────────────────────
    if msls >= discontinued_thr:
        return ArticleStatus(
            article_id=article_id,
            status="discontinué",
            months_since_last_sale=msls,
            history_months=history_months,
            pct_active_12m=0.0,
            avg_monthly_qty=avg_monthly_qty,
            is_trainable=False,
            recommended_model="none",
        )

    # ── Dormant : absence récente mais pas encore discontinué ───────────────
    if msls >= dormant_thr:
        return ArticleStatus(
            article_id=article_id,
            status="dormant",
            months_since_last_sale=msls,
            history_months=history_months,
            pct_active_12m=0.0,
            avg_monthly_qty=avg_monthly_qty,
            is_trainable=False,
            recommended_model="naive_mean",
        )

    # ── Pour les suivants on utilise les 12 derniers mois ───────────────────
    last_12 = series.iloc[-12:] if len(series) >= 12 else series
    pct_active_12m = float((last_12 > 0).mean())

    # ── Saisonnier ──────────────────────────────────────────────────────────
    if _is_seasonal(series, min_active=seas_min, cv_threshold=cv_thr):
        return ArticleStatus(
            article_id=article_id,
            status="saisonnier",
            months_since_last_sale=msls,
            history_months=history_months,
            pct_active_12m=pct_active_12m,
            avg_monthly_qty=avg_monthly_qty,
            is_trainable=True,
            recommended_model="prophet_or_chronos",
        )

    # ── Intermittent : peu de mois avec ventes ──────────────────────────────
    if pct_active_12m < active_pct_thr:
        return ArticleStatus(
            article_id=article_id,
            status="intermittent",
            months_since_last_sale=msls,
            history_months=history_months,
            pct_active_12m=pct_active_12m,
            avg_monthly_qty=avg_monthly_qty,
            is_trainable=True,
            recommended_model="croston",
        )

    # ── Actif ────────────────────────────────────────────────────────────────
    return ArticleStatus(
        article_id=article_id,
        status="actif",
        months_since_last_sale=msls,
        history_months=history_months,
        pct_active_12m=pct_active_12m,
        avg_monthly_qty=avg_monthly_qty,
        is_trainable=True,
        recommended_model="xgboost_or_lgbm",
    )


# ── API publique ─────────────────────────────────────────────────────────────

def classify_articles(
    df_monthly: pd.DataFrame,
    policy: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Classifie tous les articles d'un DataFrame mensuel.

    Paramètres
    ----------
    df_monthly : DataFrame avec colonnes ['article_id', 'month', 'qty_sold']
    policy     : dict de seuils (utilise DEFAULT_POLICY si None)

    Retourne
    --------
    DataFrame avec une ligne par article et les colonnes :
      article_id, status, months_since_last_sale, history_months,
      pct_active_12m, avg_monthly_qty, is_trainable, recommended_model
    """
    ensure_columns(df_monthly, ["article_id", "month", "qty_sold"], "df_monthly")
    ensure_non_empty(df_monthly, "df_monthly")

    policy = {**DEFAULT_POLICY, **(policy or {})}

    df = df_monthly.copy()
    df["article_id"] = df["article_id"].astype(str)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df["qty_sold"] = pd.to_numeric(df["qty_sold"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["month"]).sort_values(["article_id", "month"])

    records: list[dict[str, Any]] = []
    for article_id, grp in df.groupby("article_id", sort=False):
        series = grp.set_index("month")["qty_sold"]
        status = _classify_single(str(article_id), series, policy)
        records.append({
            "article_id": status.article_id,
            "status": status.status,
            "months_since_last_sale": status.months_since_last_sale,
            "history_months": status.history_months,
            "pct_active_12m": round(status.pct_active_12m, 4),
            "avg_monthly_qty": round(status.avg_monthly_qty, 4),
            "is_trainable": status.is_trainable,
            "recommended_model": status.recommended_model,
        })

    result = pd.DataFrame(records)

    counts = result["status"].value_counts().to_dict()
    logger.info(
        "Article classification done | total=%s | %s",
        len(result),
        " | ".join(f"{k}={v}" for k, v in counts.items()),
    )
    return result


def filter_trainable_articles(
    df_monthly: pd.DataFrame,
    article_status_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Filtre df_monthly pour ne garder que les articles is_trainable=True.
    Utile pour passer un dataset propre à train_all_models().

    Paramètres
    ----------
    df_monthly        : DataFrame mensuel complet
    article_status_df : sortie de classify_articles()
    """
    ensure_columns(article_status_df, ["article_id", "is_trainable"], "article_status_df")
    trainable_ids = set(
        article_status_df.loc[article_status_df["is_trainable"], "article_id"].astype(str)
    )
    df = df_monthly.copy()
    df["article_id"] = df["article_id"].astype(str)
    filtered = df[df["article_id"].isin(trainable_ids)].copy()
    logger.info(
        "Trainable filter applied | before=%s articles | after=%s articles",
        df["article_id"].nunique(),
        filtered["article_id"].nunique(),
    )
    return filtered


def get_articles_by_status(
    article_status_df: pd.DataFrame,
    status: str | list[str],
) -> list[str]:
    """Retourne la liste des article_id correspondant à un ou plusieurs statuts."""
    statuses = [status] if isinstance(status, str) else list(status)
    mask = article_status_df["status"].isin(statuses)
    return article_status_df.loc[mask, "article_id"].astype(str).tolist()
