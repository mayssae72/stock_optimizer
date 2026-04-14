from __future__ import annotations

import pandas as pd
from flask import Blueprint, render_template

from app.services import load_results


models_bp = Blueprint("models", __name__)


@models_bp.route("/models")
def models_view() -> str:
    data = load_results()
    models_df = data["models"].copy()
    if not models_df.empty:
        if "MAPE" not in models_df.columns and "MAPE(%)" in models_df.columns:
            models_df["MAPE"] = pd.to_numeric(models_df["MAPE(%)"], errors="coerce")
        for col in ["MAE", "RMSE", "R2", "MAPE", "WMAPE"]:
            if col not in models_df.columns:
                models_df[col] = 0.0
            models_df[col] = pd.to_numeric(models_df[col], errors="coerce").fillna(0.0)
        if "Model" not in models_df.columns:
            models_df["Model"] = "UNKNOWN"
        model_rows = models_df.sort_values("MAE").to_dict(orient="records")
    else:
        model_rows = []

    walk_rows = data["walk_forward"].to_dict(orient="records") if not data["walk_forward"].empty else []
    return render_template(
        "models.html",
        model_rows=model_rows,
        walk_rows=walk_rows,
    )
