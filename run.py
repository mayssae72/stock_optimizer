from __future__ import annotations

import logging
import os

from app import create_app

try:
    from scheduler import start_scheduler
except ModuleNotFoundError as exc:  # pragma: no cover
    start_scheduler = None
    _scheduler_import_error = exc
else:
    _scheduler_import_error = None

logger = logging.getLogger(__name__)

app = create_app()


def _should_start_scheduler() -> bool:
    debug = os.getenv("FLASK_DEBUG", "0") in {"1", "true", "True"}
    if not debug:
        return True
    return os.getenv("WERKZEUG_RUN_MAIN") == "true"


if _should_start_scheduler():
    if start_scheduler is None:
        logger.warning(
            "Scheduler disabled because dependency is missing: %s",
            _scheduler_import_error,
        )
    else:
        try:
            start_scheduler()
        except Exception:  # pragma: no cover
            logger.exception("Scheduler could not be started.")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=os.getenv("FLASK_DEBUG", "0") in {"1", "true", "True"})
