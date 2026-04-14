from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from config import DATA_DIR, DB_CONFIG
from ml.contracts import DataValidationError, ensure_columns, ensure_non_empty

logger = logging.getLogger(__name__)


SALES_QUERY = """
SELECT d.date, ad.article_id, AVG(ad.price) as price,
       AVG(ad.reduction) as reduction, SUM(ad.qty) as qty_sold
FROM article_delivery ad JOIN deliveries d ON ad.delivery_id = d.id
GROUP BY d.date, ad.article_id
"""

CLIENT_RETURNS_QUERY = """
SELECT cr.date, acr.article_id, SUM(acr.qty) as qty_return
FROM article_client_return acr JOIN client_returns cr ON acr.client_return_id = cr.id
GROUP BY cr.date, acr.article_id
"""

ENTRIES_QUERY = """
SELECT e.date, ae.article_id, SUM(ae.qty) as qty_entry
FROM article_entry ae JOIN entries e ON ae.entry_id = e.id
GROUP BY e.date, ae.article_id
"""

PROVIDER_RETURNS_QUERY = """
SELECT pr.date, apr.article_id, SUM(apr.qty) as qty_provider_return
FROM article_provider_return apr JOIN provider_returns pr ON apr.provider_return_id = pr.id
GROUP BY pr.date, apr.article_id
"""

ARTICLES_QUERY = """
SELECT id as article_id, type, family_id, subfamily_id, sell_price, unit FROM articles
"""

STOCK_QUERY = """
SELECT article_id, date, qty as stock_qty FROM article_stock
"""


@dataclass
class RawSources:
    sales: pd.DataFrame
    client_returns: pd.DataFrame
    entries: pd.DataFrame
    provider_returns: pd.DataFrame
    articles: pd.DataFrame
    stock: pd.DataFrame


def build_mysql_url(db_config: dict[str, Any] | None = None) -> str:
    cfg = db_config or DB_CONFIG
    password = quote_plus(str(cfg["password"]))
    return (
        f"mysql+pymysql://{cfg['user']}:{password}@{cfg['host']}:{cfg['port']}/{cfg['database']}"
        "?charset=utf8mb4"
    )


def get_engine(db_config: dict[str, Any] | None = None) -> Engine:
    return create_engine(build_mysql_url(db_config), pool_pre_ping=True, pool_recycle=3600)


def _normalize_dates(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    out = df.copy()
    if date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
        out = out.dropna(subset=[date_col])
    return out


def fetch_raw_sources(engine: Engine | None = None) -> RawSources:
    if engine is None:
        engine = get_engine()

    logger.info("Fetching source tables from MySQL database %s", DB_CONFIG["database"])
    sales = pd.read_sql(SALES_QUERY, engine)
    client_returns = pd.read_sql(CLIENT_RETURNS_QUERY, engine)
    entries = pd.read_sql(ENTRIES_QUERY, engine)
    provider_returns = pd.read_sql(PROVIDER_RETURNS_QUERY, engine)
    articles = pd.read_sql(ARTICLES_QUERY, engine)
    stock = pd.read_sql(STOCK_QUERY, engine)

    sales = _normalize_dates(sales)
    client_returns = _normalize_dates(client_returns)
    entries = _normalize_dates(entries)
    provider_returns = _normalize_dates(provider_returns)
    stock = _normalize_dates(stock)

    for frame in [sales, client_returns, entries, provider_returns, articles, stock]:
        if "article_id" in frame.columns:
            frame["article_id"] = frame["article_id"].astype(str)

    ensure_columns(sales, ["date", "article_id", "price", "reduction", "qty_sold"], "sales")
    ensure_columns(client_returns, ["date", "article_id", "qty_return"], "client_returns")
    ensure_columns(entries, ["date", "article_id", "qty_entry"], "entries")
    ensure_columns(provider_returns, ["date", "article_id", "qty_provider_return"], "provider_returns")
    ensure_columns(articles, ["article_id", "sell_price"], "articles")
    ensure_columns(stock, ["article_id", "date", "stock_qty"], "stock")

    logger.info(
        "Raw loaded | sales=%s returns=%s entries=%s provider_returns=%s articles=%s stock=%s",
        len(sales),
        len(client_returns),
        len(entries),
        len(provider_returns),
        len(articles),
        len(stock),
    )
    return RawSources(
        sales=sales,
        client_returns=client_returns,
        entries=entries,
        provider_returns=provider_returns,
        articles=articles,
        stock=stock,
    )


def build_daily_dataset(raw: RawSources) -> pd.DataFrame:
    df_sales = raw.sales.copy()
    df_returns = raw.client_returns.copy()
    df_entry = raw.entries.copy()
    df_provider_return = raw.provider_returns.copy()
    df_articles = raw.articles.copy()

    if df_sales.empty or df_articles.empty:
        raise DataValidationError("Sales and articles data are required to build dataset.")

    ensure_columns(df_sales, ["date", "article_id", "qty_sold", "price", "reduction"], "sales")
    ensure_columns(df_returns, ["date", "article_id", "qty_return"], "client_returns")
    ensure_columns(df_entry, ["date", "article_id", "qty_entry"], "entries")
    ensure_columns(df_provider_return, ["date", "article_id", "qty_provider_return"], "provider_returns")
    ensure_columns(df_articles, ["article_id", "sell_price"], "articles")

    # Step 1: complete date x article grid
    all_dates = pd.date_range(start=df_sales["date"].min(), end=df_sales["date"].max(), freq="D")
    df = pd.MultiIndex.from_product(
        [all_dates, df_articles["article_id"].unique()],
        names=["date", "article_id"],
    ).to_frame(index=False)

    df = df.sort_values(["article_id", "date"]).reset_index(drop=True)

    # Step 2: strict merge order
    article_attributes = df_articles.rename(columns={"type": "article_type"})
    article_columns = ["article_id", "sell_price", "article_type", "family_id", "subfamily_id", "unit"]
    df = df.merge(article_attributes[article_columns], on="article_id", how="left")
    df = df.merge(df_sales[["date", "article_id", "qty_sold", "price", "reduction"]], on=["date", "article_id"], how="left")
    df = df.merge(df_entry[["date", "article_id", "qty_entry"]], on=["date", "article_id"], how="left")
    df = df.merge(df_returns[["date", "article_id", "qty_return"]], on=["date", "article_id"], how="left")
    df = df.merge(
        df_provider_return[["date", "article_id", "qty_provider_return"]],
        on=["date", "article_id"],
        how="left",
    )

    # Fill NaN quantities
    df["qty_sold"] = pd.to_numeric(df["qty_sold"], errors="coerce").fillna(0.0)
    df["qty_entry"] = pd.to_numeric(df["qty_entry"], errors="coerce").fillna(0.0)
    df["qty_return"] = pd.to_numeric(df["qty_return"], errors="coerce").fillna(0.0)
    df["qty_provider_return"] = pd.to_numeric(df["qty_provider_return"], errors="coerce").fillna(0.0)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["reduction"] = pd.to_numeric(df["reduction"], errors="coerce").fillna(0.0)
    df["sell_price"] = pd.to_numeric(df["sell_price"], errors="coerce").fillna(0.0)
    for col in ["article_type", "family_id", "subfamily_id", "unit"]:
        if col in df.columns:
            df[col] = df[col].fillna("unknown").astype(str)

    # Step 3: reduction_filled
    df["promo_start"] = (
        (df["reduction"] > 0)
        & (df.groupby("article_id")["reduction"].shift(1).fillna(0) == 0)
    )
    df["promo_group"] = df.groupby("article_id")["promo_start"].cumsum()
    df["reduction_filled"] = (
        df.groupby(["article_id", "promo_group"])["reduction"]
        .transform(lambda x: x.ffill())
        .fillna(0.0)
    )

    # Step 4: stock_calc
    df["stock_calc"] = (
        df.groupby("article_id")["qty_entry"].cumsum()
        - df.groupby("article_id")["qty_sold"].cumsum()
        + df.groupby("article_id")["qty_return"].cumsum()
        - df.groupby("article_id")["qty_provider_return"].cumsum()
    )

    # Step 5: remove inactive articles
    activity = df.groupby("article_id")["qty_sold"].sum()
    active_articles = activity[activity > 0].index
    df = df[df["article_id"].isin(active_articles)].copy()

    # Step 6: drop intermediate columns
    df = df.drop(
        columns=[
            "price",
            "reduction",
            "promo_start",
            "promo_group",
            "qty_entry",
            "qty_return",
            "qty_provider_return",
        ]
    )

    logger.info("Daily dataset built | rows=%s | active_articles=%s", len(df), df["article_id"].nunique())
    return df


def build_monthly_dataset(df_daily: pd.DataFrame) -> pd.DataFrame:
    ensure_non_empty(df_daily, "df_daily")
    ensure_columns(df_daily, ["date", "article_id", "qty_sold", "sell_price", "reduction_filled", "stock_calc"], "df_daily")

    df = df_daily.copy()
    # Step 7: monthly aggregation
    df["month"] = pd.to_datetime(df["date"], errors="coerce").dt.to_period("M")
    df_month = (
        df.groupby(["month", "article_id"])
        .agg(
            {
                "qty_sold": "sum",
                "sell_price": "max",
                "reduction_filled": "mean",
                "stock_calc": "last",
                "article_type": "last",
                "family_id": "last",
                "subfamily_id": "last",
                "unit": "last",
            }
        )
        .reset_index()
    )

    # Step 8: complete month x article grid
    df_month["month"] = df_month["month"].dt.to_timestamp()
    all_months = pd.date_range(start=df_month["month"].min(), end=df_month["month"].max(), freq="MS")
    full_index = pd.MultiIndex.from_product(
        [df_month["article_id"].unique(), all_months],
        names=["article_id", "month"],
    )

    df_full = (
        df_month.set_index(["article_id", "month"])
        .reindex(full_index)
        .reset_index()
        .sort_values(["article_id", "month"])
        .reset_index(drop=True)
    )

    df_full["qty_sold"] = pd.to_numeric(df_full["qty_sold"], errors="coerce").fillna(0.0)
    for col in ["sell_price", "reduction_filled", "stock_calc"]:
        df_full[col] = (
            pd.to_numeric(df_full[col], errors="coerce")
            .groupby(df_full["article_id"])
            .transform(lambda s: s.ffill().bfill())
            .fillna(0.0)
        )
    for col in ["article_type", "family_id", "subfamily_id", "unit"]:
        if col in df_full.columns:
            df_full[col] = (
                df_full[col]
                .astype("string")
                .groupby(df_full["article_id"])
                .transform(lambda s: s.ffill().bfill())
                .fillna("unknown")
                .astype(str)
            )

    logger.info(
        "Monthly dataset built | rows=%s | articles=%s | months=%s",
        len(df_full),
        df_full["article_id"].nunique(),
        df_full["month"].nunique(),
    )
    return df_full


def build_dataset_from_mysql(engine: Engine | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = fetch_raw_sources(engine=engine)
    df_daily = build_daily_dataset(raw)
    df_monthly = build_monthly_dataset(df_daily)
    return df_daily, df_monthly, raw.stock


def save_dataframe(df: pd.DataFrame, filename: str, folder: Path | None = None) -> Path:
    target_folder = folder or DATA_DIR
    target_folder.mkdir(parents=True, exist_ok=True)
    path = target_folder / filename
    df.to_csv(path, index=False)
    logger.info("Saved dataframe %s", path)
    return path
