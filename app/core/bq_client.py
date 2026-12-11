from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd
from google.cloud import bigquery
from google.oauth2 import service_account

from app.config import settings
from app.core.sql_views import get_view_ddl_statements
from app.core.telemetry import TickerContext, fetch_ohlcv, resolve_ticker_context

RAW_OHLCV_SCHEMA = [
    bigquery.SchemaField("ticker", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("exchange", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("trade_date", "DATE", mode="REQUIRED"),
    bigquery.SchemaField("open", "FLOAT64"),
    bigquery.SchemaField("high", "FLOAT64"),
    bigquery.SchemaField("low", "FLOAT64"),
    bigquery.SchemaField("close", "FLOAT64"),
    bigquery.SchemaField("adj_close", "FLOAT64"),
    bigquery.SchemaField("volume", "INT64"),
    bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
]

RAG_ATTRIBUTIONS_SCHEMA = [
    bigquery.SchemaField("event_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("ticker", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("breach_date", "DATE", mode="REQUIRED"),
    bigquery.SchemaField("window_start", "DATE"),
    bigquery.SchemaField("window_end", "DATE"),
    bigquery.SchemaField("attribution_status", "STRING"),
    bigquery.SchemaField("catalyst_category", "STRING"),
    bigquery.SchemaField("confidence_score", "FLOAT64"),
    bigquery.SchemaField("headline", "STRING"),
    bigquery.SchemaField("root_cause_summary", "STRING"),
    bigquery.SchemaField("direction_alignment", "STRING"),
    bigquery.SchemaField("citations_json", "JSON"),
    bigquery.SchemaField("evidence_chunk_count", "INT64"),
    bigquery.SchemaField("provider_backend", "STRING"),
    bigquery.SchemaField("model_name", "STRING"),
    bigquery.SchemaField("input_tokens", "INT64"),
    bigquery.SchemaField("output_tokens", "INT64"),
    bigquery.SchemaField("estimated_cost_usd", "FLOAT64"),
    bigquery.SchemaField("retrieval_latency_ms", "INT64"),
    bigquery.SchemaField("llm_latency_ms", "INT64"),
    bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
]


def get_bq_client() -> bigquery.Client:
    """Return an authenticated BigQuery client using the local service account key."""
    cred_path = settings.credentials_file
    if not cred_path.exists():
        raise FileNotFoundError(
            f"GCP key file not found at {cred_path}. Check GCP_CREDENTIALS_PATH in .env."
        )
    credentials = service_account.Credentials.from_service_account_file(str(cred_path))
    return bigquery.Client(
        project=settings.gcp_project_id,
        credentials=credentials,
        location=settings.bq_location,
    )


def _ensure_table(
    client: bigquery.Client,
    table_name: str,
    schema: list[bigquery.SchemaField],
    clustering_fields: Optional[list[str]] = None,
) -> None:
    """Create clustered table without date partitioning so BigQuery Sandbox retains >60 days of history."""
    table_id = f"{settings.gcp_project_id}.{settings.bq_dataset}.{table_name}"
    table = bigquery.Table(table_id, schema=schema)
    if clustering_fields:
        table.clustering_fields = clustering_fields
    client.create_table(table, exists_ok=True)


def bootstrap_warehouse(client: bigquery.Client) -> None:
    """Idempotently create the BigQuery dataset, tables, and SQL views."""
    dataset_id = f"{settings.gcp_project_id}.{settings.bq_dataset}"
    dataset = bigquery.Dataset(dataset_id)
    dataset.location = settings.bq_location
    client.create_dataset(dataset, exists_ok=True)

    _ensure_table(client, "raw_market_ohlcv", RAW_OHLCV_SCHEMA, clustering_fields=["ticker"])
    _ensure_table(client, "rag_attributions", RAG_ATTRIBUTIONS_SCHEMA, clustering_fields=["ticker", "breach_date"])

    views = get_view_ddl_statements(
        project_id=settings.gcp_project_id,
        dataset=settings.bq_dataset,
        beta_window=settings.beta_window,
    )
    for view_sql in views.values():
        client.query(view_sql).result()


def get_trade_date_bounds(client: bigquery.Client, ticker: str) -> tuple[Optional[date], Optional[date]]:
    """Return (MIN(trade_date), MAX(trade_date)) currently cached in BigQuery for a ticker."""
    query = f"""
        SELECT MIN(trade_date) AS min_date, MAX(trade_date) AS max_date
        FROM `{settings.gcp_project_id}.{settings.bq_dataset}.v_market_ohlcv`
        WHERE ticker = @ticker
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("ticker", "STRING", ticker)]
    )
    rows = list(client.query(query, job_config=job_config).result())
    if not rows:
        return None, None
    return rows[0].min_date, rows[0].max_date


def _latest_expected_trade_date(today: date) -> date:
    """Return the latest completed trading day (Friday on weekends, within 1 calendar day Mon-Fri)."""
    if today.weekday() == 5:  # Saturday -> Friday
        return today - timedelta(days=1)
    if today.weekday() == 6:  # Sunday -> Friday
        return today - timedelta(days=2)
    return today - timedelta(days=1)


def _sync_single_symbol(
    client: bigquery.Client,
    ticker: str,
    exchange: str,
    lookback_days: int = 750,
) -> int:
    min_dt, max_dt = get_trade_date_bounds(client, ticker)
    if min_dt is None or max_dt is None:
        df = fetch_ohlcv(ticker, exchange, lookback_days=lookback_days)
        return append_ohlcv_rows(client, df)

    total_added = 0
    today = date.today()
    target_start = today - timedelta(days=lookback_days)
    needs_backfill = target_start < (min_dt - timedelta(days=10))
    needs_forward = max_dt < _latest_expected_trade_date(today)

    # Skip yfinance completely when BigQuery already covers the lookback and latest trading day
    if not needs_backfill and not needs_forward:
        return 0

    if needs_backfill:
        back_end = min_dt - timedelta(days=1)
        df_back = fetch_ohlcv(ticker, exchange, start_date=target_start, end_date=back_end)
        if not df_back.empty:
            df_back = df_back[df_back["trade_date"] < min_dt].reset_index(drop=True)
            total_added += append_ohlcv_rows(client, df_back)

    if needs_forward:
        next_day = max_dt + timedelta(days=1)
        if next_day <= today:
            df_fwd = fetch_ohlcv(ticker, exchange, start_date=next_day, end_date=today)
            if not df_fwd.empty:
                df_fwd = df_fwd[df_fwd["trade_date"] > max_dt].reset_index(drop=True)
                total_added += append_ohlcv_rows(client, df_fwd)

    return total_added


def append_ohlcv_rows(client: bigquery.Client, df: pd.DataFrame) -> int:
    """Sandbox-safe batch append (WRITE_APPEND) into raw_market_ohlcv."""
    if df.empty:
        return 0
    payload = df.copy()
    payload["ingested_at"] = pd.Timestamp.now(tz="UTC")
    table_id = f"{settings.gcp_project_id}.{settings.bq_dataset}.raw_market_ohlcv"
    job_config = bigquery.LoadJobConfig(
        schema=RAW_OHLCV_SCHEMA,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )
    client.load_table_from_dataframe(payload, table_id, job_config=job_config).result()
    return len(payload)


def sync_ticker_telemetry(
    client: bigquery.Client,
    raw_ticker: str,
    lookback_days: int = 750,
) -> tuple[TickerContext, int, int]:
    """Delta-sync both the requested stock and its matched benchmark into BigQuery."""
    ctx = resolve_ticker_context(raw_ticker)
    stock_added = _sync_single_symbol(client, ctx.ticker, ctx.exchange, lookback_days=lookback_days)
    bench_added = _sync_single_symbol(client, ctx.benchmark_ticker, "INDEX", lookback_days=lookback_days)
    return ctx, stock_added, bench_added


def fetch_spc_features(client: bigquery.Client, ticker: str) -> pd.DataFrame:
    """Query the BigQuery SQL feature view (aligned returns, lagged beta, residuals, volume Z)."""
    query = f"""
        SELECT
            ticker,
            exchange,
            benchmark_ticker,
            trade_date,
            stock_adj_close,
            volume,
            stock_log_return,
            benchmark_log_return,
            rolling_beta,
            residual,
            volume_zscore
        FROM `{settings.gcp_project_id}.{settings.bq_dataset}.v_spc_features`
        WHERE ticker = @ticker
        ORDER BY trade_date ASC
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("ticker", "STRING", ticker.strip().upper())]
    )
    return client.query(query, job_config=job_config).to_dataframe(create_bqstorage_client=False)


if __name__ == "__main__":
    bq = get_bq_client()
    print("1) Bootstrapping BigQuery Sandbox warehouse (2 tables + 4 SQL views)...")
    bootstrap_warehouse(bq)
    print("   Warehouse ready.")

    for symbol in ["NVDA", "RELIANCE.NS"]:
        ctx, s_added, b_added = sync_ticker_telemetry(bq, symbol, lookback_days=750)
        print(f"\n2) First sync {ctx.ticker} ({ctx.company_name}): +{s_added} stock rows, +{b_added} benchmark rows")

        _, s_delta, b_delta = sync_ticker_telemetry(bq, symbol, lookback_days=750)
        print(f"   Second sync (delta test): +{s_delta} stock rows, +{b_delta} benchmark rows")

        feat_df = fetch_spc_features(bq, ctx.ticker)
        valid_beta = feat_df["rolling_beta"].notna().sum()
        print(f"   v_spc_features rows: {len(feat_df)} total | {valid_beta} with lagged 60-day beta")
        print(
            feat_df[["trade_date", "stock_log_return", "rolling_beta", "residual", "volume_zscore"]]
            .tail(3)
            .to_string(index=False)
        )