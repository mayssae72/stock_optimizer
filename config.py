from __future__ import annotations

import logging
import os
from logging.config import dictConfig
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

for _path in [MODELS_DIR, RESULTS_DIR, FIGURES_DIR, DATA_DIR, LOGS_DIR]:
    _path.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")


def _get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}.") from exc


def _get_env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {value!r}.") from exc

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": _get_env_int("DB_PORT", 3306),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "borders2"),
}

ML_CONFIG = {
    "target": "target",
    "features": [
        "article_id",
        "article_type",
        "family_id",
        "subfamily_id",
        "unit",
        "qty_sold",
        "sell_price",
        "reduction_filled",
        "stock_calc",
        "month_num",
        "year",
        "quarter",
        "month_sin",
        "month_cos",
        "qty_lag_1",
        "qty_lag_2",
        "qty_lag_3",
        "qty_lag_6",
        "qty_lag_12",
        "rolling_mean_3m",
        "rolling_mean_6m",
        "rolling_std_3m",
        "rolling_max_3m",
        "recent_sum_3m",
        "recent_sum_6m",
        "pct_active_12m",
        "zero_run_length",
        "months_since_last_sale",
        "avg_positive_qty_12m",
        "same_month_mean_2y",
        "trend_ratio",
        "demand_momentum",
        "is_intermittent",
        "history_len",
        "sell_price_log",
        "has_reduction",
        "promo_intensity_3m",
        "stock_log",
        "stock_cover_ratio",
    ],
    "cutoff": os.getenv("ML_CUTOFF", "2026-01"),
    "n_splits": _get_env_int("ML_N_SPLITS", 5),
    "n_test_months_walk_forward": _get_env_int("ML_WALK_FORWARD_MONTHS", 3),
    "grid_search_verbose": _get_env_int("ML_GRID_SEARCH_VERBOSE", 0),
    "grid_search_n_jobs": _get_env_int("ML_GRID_SEARCH_N_JOBS", 1),
    "estimator_n_jobs": _get_env_int("ML_ESTIMATOR_N_JOBS", 1),
    "search_scoring": os.getenv("ML_SEARCH_SCORING", "neg_mean_absolute_error"),
    "random_state": _get_env_int("ML_RANDOM_STATE", 42),
    "recent_months_retrain": _get_env_int("ML_RECENT_MONTHS_RETRAIN", 18),
    "enable_chronos": os.getenv("ML_ENABLE_CHRONOS", "0").lower() in {"1", "true", "yes"},
    "chronos_model_id": os.getenv("CHRONOS_MODEL_ID", "amazon/chronos-bolt-small"),
    "chronos_device_map": os.getenv("CHRONOS_DEVICE_MAP", "cpu"),
    "chronos_num_samples": _get_env_int("CHRONOS_NUM_SAMPLES", 20),
    "chronos_active_blend_weight": _get_env_float("CHRONOS_ACTIVE_BLEND_WEIGHT", 0.35),
    "chronos_intermittent_blend_weight": _get_env_float("CHRONOS_INTERMITTENT_BLEND_WEIGHT", 0.20),
    # ── Détection de drift (nouvelles clés) ──────────────────────────────────
    # Seuil de dégradation WMAPE au-delà duquel on force un full retrain.
    # Exemple : 0.30 = si le WMAPE récent est 30% plus élevé que la référence → full retrain.
    # Réglable via .env : DRIFT_THRESHOLD=0.25
    "drift_threshold": _get_env_float("DRIFT_THRESHOLD", 0.30),
    # Nombre de mois récents utilisés pour mesurer le drift.
    # Réglable via .env : DRIFT_WINDOW_MONTHS=3
    "drift_window_months": _get_env_int("DRIFT_WINDOW_MONTHS", 2),
}

BUSINESS_CONFIG = {
    "default_order_cost": _get_env_float("DEFAULT_ORDER_COST", 120.0),
    "default_holding_cost": _get_env_float("DEFAULT_HOLDING_COST", 5.0),
    "abc_policy": {
        "A": {"z": 1.96, "lead_time_days": 7},
        "B": {"z": 1.65, "lead_time_days": 14},
        "C": {"z": 1.28, "lead_time_days": 30},
    },
    "supplier_weights": {
        "unit_price": 0.40,
        "lead_time_days": 0.35,
        "service_rate": 0.25,
    },
}

SCHEDULER_CONFIG = {
    "monthly_day": _get_env_int("SCHEDULER_DAY", 1),
    "monthly_hour": _get_env_int("SCHEDULER_HOUR", 2),
    "timezone": os.getenv("SCHEDULER_TIMEZONE", "Africa/Casablanca"),
}

LOGGING_CONFIG = {
    "level": os.getenv("LOG_LEVEL", "INFO").upper(),
    "max_bytes": _get_env_int("LOG_MAX_BYTES", 1_048_576),
    "backup_count": _get_env_int("LOG_BACKUP_COUNT", 5),
}


def configure_logging() -> None:
    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                }
            },
            "handlers": {
                "console": {"class": "logging.StreamHandler", "formatter": "default"},
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "formatter": "default",
                    "filename": str(LOGS_DIR / "app.log"),
                    "encoding": "utf-8",
                    "maxBytes": LOGGING_CONFIG["max_bytes"],
                    "backupCount": LOGGING_CONFIG["backup_count"],
                },
            },
            "root": {"level": LOGGING_CONFIG["level"], "handlers": ["console", "file"]},
        }
    )


configure_logging()
logger = logging.getLogger(__name__)