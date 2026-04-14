from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from config import BUSINESS_CONFIG
from ml.contracts import ensure_columns, ensure_non_empty

logger = logging.getLogger(__name__)


def classify_articles_abc(df_monthly: pd.DataFrame, policy: dict[str, Any] | None = None) -> pd.DataFrame:
    ensure_columns(df_monthly, ["article_id", "qty_sold"], "df_monthly")
    ensure_non_empty(df_monthly, "df_monthly")

    policy = policy or BUSINESS_CONFIG["abc_policy"]
    volume = (
        df_monthly.groupby("article_id", as_index=False)["qty_sold"]
        .sum()
        .rename(columns={"qty_sold": "qty_sold_total"})
    )
    volume["qty_sold_total"] = pd.to_numeric(volume["qty_sold_total"], errors="coerce").fillna(0.0).clip(lower=0.0)
    volume = volume.sort_values("qty_sold_total", ascending=False).reset_index(drop=True)

    total = float(volume["qty_sold_total"].sum())
    if total == 0:
        volume["cum_share"] = 1.0
        volume["abc_class"] = "C"
    else:
        volume["cum_share"] = volume["qty_sold_total"].cumsum() / total
        volume["abc_class"] = np.select(
            [
                volume["cum_share"] <= 0.80,
                volume["cum_share"] <= 0.95,
            ],
            ["A", "B"],
            default="C",
        )

    volume["z_value"] = volume["abc_class"].map({k: v["z"] for k, v in policy.items()}).fillna(1.28)
    volume["lead_time_days"] = volume["abc_class"].map({k: v["lead_time_days"] for k, v in policy.items()}).fillna(30)
    logger.info("ABC classification completed | A=%s B=%s C=%s", *(volume["abc_class"].value_counts().reindex(["A", "B", "C"], fill_value=0).tolist()))
    return volume


def apply_abc_to_dataframe(df: pd.DataFrame, abc_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["article_id"] = out["article_id"].astype(str)
    abc = abc_df.copy()
    abc["article_id"] = abc["article_id"].astype(str)
    return out.merge(abc[["article_id", "abc_class", "z_value", "lead_time_days"]], on="article_id", how="left")
