from __future__ import annotations

from typing import Dict


def get_view_ddl_statements(project_id: str, dataset: str, beta_window: int = 60) -> Dict[str, str]:
    """Return ordered BigQuery Standard SQL DDL statements for all warehouse views."""
    fq = f"{project_id}.{dataset}"
    w = int(beta_window)

    return {
        # 1. Latest deduplicated daily OHLCV per (ticker, trade_date)
        "v_market_ohlcv": f"""
        CREATE OR REPLACE VIEW `{fq}.v_market_ohlcv` AS
        SELECT
            ticker,
            exchange,
            trade_date,
            open,
            high,
            low,
            close,
            adj_close,
            volume,
            ingested_at
        FROM `{fq}.raw_market_ohlcv`
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY ticker, trade_date
            ORDER BY ingested_at DESC
        ) = 1
        """,

        # 2. Hybrid SQL Feature Layer: calendar join, log returns, lagged OLS Beta, residual & volume Z-score
        "v_spc_features": f"""
        CREATE OR REPLACE VIEW `{fq}.v_spc_features` AS
        WITH base AS (
            SELECT ticker, exchange, trade_date, adj_close, volume
            FROM `{fq}.v_market_ohlcv`
        ),
        paired AS (
            SELECT
                s.ticker,
                s.exchange,
                CASE
                    WHEN s.exchange IN ('NSE', 'BSE') THEN '^NSEI'
                    ELSE '^GSPC'
                END AS benchmark_ticker,
                s.trade_date,
                s.adj_close AS stock_adj_close,
                b.adj_close AS benchmark_adj_close,
                s.volume
            FROM base AS s
            INNER JOIN base AS b
                ON b.ticker = CASE
                    WHEN s.exchange IN ('NSE', 'BSE') THEN '^NSEI'
                    ELSE '^GSPC'
                END
                AND b.trade_date = s.trade_date
            WHERE s.exchange != 'INDEX'
        ),
        returns AS (
            SELECT
                ticker,
                exchange,
                benchmark_ticker,
                trade_date,
                stock_adj_close,
                benchmark_adj_close,
                volume,
                CASE
                    WHEN stock_adj_close > 0
                     AND LAG(stock_adj_close) OVER (PARTITION BY ticker ORDER BY trade_date) > 0
                    THEN LN(stock_adj_close / LAG(stock_adj_close) OVER (PARTITION BY ticker ORDER BY trade_date))
                    ELSE NULL
                END AS stock_log_return,
                CASE
                    WHEN benchmark_adj_close > 0
                     AND LAG(benchmark_adj_close) OVER (PARTITION BY ticker ORDER BY trade_date) > 0
                    THEN LN(benchmark_adj_close / LAG(benchmark_adj_close) OVER (PARTITION BY ticker ORDER BY trade_date))
                    ELSE NULL
                END AS benchmark_log_return,
                LN(CAST(volume AS FLOAT64) + 1.0) AS log_volume
            FROM paired
        ),
        valid_returns AS (
            SELECT *
            FROM returns
            WHERE stock_log_return IS NOT NULL
              AND benchmark_log_return IS NOT NULL
        ),
        rolling_stats AS (
            SELECT
                ticker,
                exchange,
                benchmark_ticker,
                trade_date,
                stock_adj_close,
                volume,
                stock_log_return,
                benchmark_log_return,
                log_volume,
                COUNT(stock_log_return) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS window_n,
                SUM(benchmark_log_return) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS sum_x,
                SUM(stock_log_return) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS sum_y,
                SUM(stock_log_return * benchmark_log_return) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS sum_xy,
                SUM(benchmark_log_return * benchmark_log_return) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS sum_x2,
                AVG(log_volume) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS vol_mean,
                STDDEV_SAMP(log_volume) OVER (
                    PARTITION BY ticker ORDER BY trade_date
                    ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
                ) AS vol_std
            FROM valid_returns
        ),
        with_beta AS (
            SELECT
                ticker,
                exchange,
                benchmark_ticker,
                trade_date,
                stock_adj_close,
                volume,
                stock_log_return,
                benchmark_log_return,
                CASE
                    WHEN window_n = {w}
                    THEN SAFE_DIVIDE(
                        window_n * sum_xy - sum_x * sum_y,
                        NULLIF(window_n * sum_x2 - sum_x * sum_x, 0.0)
                    )
                    ELSE NULL
                END AS rolling_beta,
                CASE
                    WHEN window_n = {w}
                    THEN SAFE_DIVIDE(log_volume - vol_mean, NULLIF(vol_std, 0.0))
                    ELSE NULL
                END AS volume_zscore
            FROM rolling_stats
        )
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
            CASE
                WHEN rolling_beta IS NOT NULL
                THEN stock_log_return - rolling_beta * benchmark_log_return
                ELSE NULL
            END AS residual,
            volume_zscore
        FROM with_beta
        """,

        # 3. Latest deduplicated RAG attribution per event_id
        "v_rag_attributions": f"""
        CREATE OR REPLACE VIEW `{fq}.v_rag_attributions` AS
        SELECT *
        FROM `{fq}.rag_attributions`
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY event_id
            ORDER BY ingested_at DESC
        ) = 1
        """,

        # 4. FinOps & observability rollup view
        "v_finops_summary": f"""
        CREATE OR REPLACE VIEW `{fq}.v_finops_summary` AS
        SELECT
            ticker,
            provider_backend,
            model_name,
            attribution_status,
            COUNT(*) AS attribution_count,
            SUM(input_tokens) AS total_input_tokens,
            SUM(output_tokens) AS total_output_tokens,
            ROUND(SUM(estimated_cost_usd), 6) AS total_estimated_cost_usd,
            ROUND(AVG(retrieval_latency_ms), 1) AS avg_retrieval_latency_ms,
            ROUND(AVG(llm_latency_ms), 1) AS avg_llm_latency_ms
        FROM `{fq}.v_rag_attributions`
        GROUP BY ticker, provider_backend, model_name, attribution_status
        """,
    }