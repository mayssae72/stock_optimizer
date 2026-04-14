from __future__ import annotations

import logging

from flask import Blueprint, flash, redirect, render_template, request, url_for

from ml.pipeline_runner import run_forecast_and_optimization, run_monthly_retraining, run_training_pipeline

logger = logging.getLogger(__name__)


retraining_bp = Blueprint("retraining", __name__)


@retraining_bp.route("/retraining", methods=["GET", "POST"])
def retraining() -> str:
    if request.method == "POST":
        action = request.form.get("action", "monthly")
        try:
            if action == "full_train":
                run_training_pipeline()
                run_forecast_and_optimization()
                flash("Réentraînement complet terminé avec succès.", "success")
            elif action == "forecast_only":
                run_forecast_and_optimization()
                flash("Prévision et optimisation exécutées avec succès.", "success")
            else:
                run_monthly_retraining()
                flash("Réentraînement mensuel incrémental terminé.", "success")
        except Exception as exc:  # pragma: no cover
            logger.exception("Retraining failed")
            flash(f"Echec du réentraînement: {exc}", "danger")
        return redirect(url_for("retraining.retraining"))

    return render_template("retraining.html")

