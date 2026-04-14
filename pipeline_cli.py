from __future__ import annotations

import argparse
import logging

from ml.pipeline_runner import run_forecast_and_optimization, run_monthly_retraining, run_training_pipeline

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stock Optimizer production pipeline")
    parser.add_argument(
        "--action",
        choices=["train", "forecast", "monthly"],
        default="monthly",
        help="train=full train, forecast=prediction/stock only, monthly=incremental retrain + forecast",
    )
    parser.add_argument("--cutoff", default=None, help="Cutoff month for train/test split (YYYY-MM)")
    args = parser.parse_args()

    if args.action == "train":
        run_training_pipeline(cutoff=args.cutoff)
    elif args.action == "forecast":
        run_forecast_and_optimization()
    else:
        run_monthly_retraining()

    logger.info("Pipeline action completed: %s", args.action)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

