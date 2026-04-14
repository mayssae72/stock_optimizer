from __future__ import annotations

from flask import Flask

from app.routes.dashboard import dashboard_bp
from app.routes.models import models_bp
from app.routes.predictions import predictions_bp
from app.routes.retraining import retraining_bp
from app.routes.stock import stock_bp
from app.routes.suppliers import suppliers_bp


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["SECRET_KEY"] = "stock-optimizer-secret-key"

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(predictions_bp)
    app.register_blueprint(stock_bp)
    app.register_blueprint(suppliers_bp)
    app.register_blueprint(models_bp)
    app.register_blueprint(retraining_bp)
    return app

