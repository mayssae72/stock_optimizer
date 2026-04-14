from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler

from config import SCHEDULER_CONFIG
from ml.pipeline_runner import run_monthly_retraining

logger = logging.getLogger(__name__)


def _scheduled_monthly_job() -> None:
    logger.info("Scheduled monthly retraining started.")
    try:
        run_monthly_retraining()
        logger.info("Scheduled monthly retraining finished successfully.")
    except Exception:  # pragma: no cover
        logger.exception("Scheduled monthly retraining failed.")


def start_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone=SCHEDULER_CONFIG["timezone"])
    scheduler.add_job(
        _scheduled_monthly_job,
        trigger="cron",
        day=SCHEDULER_CONFIG["monthly_day"],
        hour=SCHEDULER_CONFIG["monthly_hour"],
        id="monthly_retraining_job",
        replace_existing=True,
    )
    scheduler.start()
    logger.info(
        "Scheduler started | day=%s hour=%s timezone=%s",
        SCHEDULER_CONFIG["monthly_day"],
        SCHEDULER_CONFIG["monthly_hour"],
        SCHEDULER_CONFIG["timezone"],
    )
    return scheduler

