from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

LEGAL_SUFFIX_PATTERN = re.compile(
    r",?\s*\b(inc\.?|corp\.?|corporation|ltd\.?|limited|plc|co\.?|holdings?)\b\.?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class TickerContext:
    ticker: str
    exchange: str          # "US" | "NSE" | "BSE"
    benchmark_ticker: str  # "^GSPC" | "^NSEI"
    company_name: str      # Cleaned name for news search later


def resolve_ticker_context(raw_ticker: str) -> TickerContext:
    """Normalize symbol, assign market benchmark, and strip legal suffixes."""
    ticker = raw_ticker.strip().upper()
    if ticker.endswith(".NS"):
        exchange, benchmark = "NSE", "^NSEI"
    elif ticker.endswith(".BO"):
        exchange, benchmark = "BSE", "^NSEI"
    else:
        exchange, benchmark = "US", "^GSPC"

    base_symbol = ticker.split(".")[0]
    company_name = base_symbol
    try:
        info = yf.Ticker(ticker).info or {}
        raw_name = info.get("shortName") or info.get("longName") or base_symbol
        cleaned = LEGAL_SUFFIX_PATTERN.sub("", raw_name).strip(" ,.-")
        if cleaned:
            company_name = cleaned
    except Exception:
        pass

    return TickerContext(
        ticker=ticker,
        exchange=exchange,
        benchmark_ticker=benchmark,
        company_name=company_name,
    )


def fetch_ohlcv(
    ticker: str,
    exchange: str,
    start_date: date | None = None,
    end_date: date | None = None,
    lookback_days: int = 750,
) -> pd.DataFrame:
    """Fetch daily OHLCV matching our BigQuery raw_market_ohlcv schema."""
    end_dt = end_date or date.today()
    start_dt = start_date or (end_dt - timedelta(days=lookback_days))

    df = yf.download(
        tickers=ticker,
        start=start_dt.isoformat(),
        end=(end_dt + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        progress=False,
    )
    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    adj_col = "Adj Close" if "Adj Close" in df.columns else "Close"

    out = pd.DataFrame(
        {
            "ticker": ticker,
            "exchange": exchange,
            "trade_date": pd.to_datetime(df[date_col]).dt.date,
            "open": pd.to_numeric(df["Open"], errors="coerce"),
            "high": pd.to_numeric(df["High"], errors="coerce"),
            "low": pd.to_numeric(df["Low"], errors="coerce"),
            "close": pd.to_numeric(df["Close"], errors="coerce"),
            "adj_close": pd.to_numeric(df[adj_col], errors="coerce"),
            "volume": pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype("int64"),
        }
    )
    return out.dropna(subset=["adj_close"]).sort_values("trade_date").reset_index(drop=True)


if __name__ == "__main__":
    for sample in ["NVDA", "RELIANCE.NS"]:
        ctx = resolve_ticker_context(sample)
        stock_df = fetch_ohlcv(ctx.ticker, ctx.exchange, lookback_days=30)
        bench_df = fetch_ohlcv(ctx.benchmark_ticker, "INDEX", lookback_days=30)
        print(f"\n=== {ctx.ticker} ({ctx.company_name}) | {ctx.exchange} vs {ctx.benchmark_ticker} ===")
        print(f"Stock rows: {len(stock_df)} | Benchmark rows: {len(bench_df)}")
        print(stock_df[["trade_date", "adj_close", "volume"]].tail(3).to_string(index=False))