from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict

import pandas as pd
import yfinance as yf

from app.config import settings

LEGAL_SUFFIX_PATTERN = re.compile(
    r",?\s*\b(inc\.?|corp\.?|corporation|ltd\.?|limited|plc|co\.?|holdings?)\b\.?$",
    flags=re.IGNORECASE,
)

# Fast-path company names to avoid Yahoo Ticker.info crumb/rate-limit stalls on cloud IPs
KNOWN_COMPANY_NAMES: Dict[str, str] = {
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "JPM": "JPMorgan Chase",
    "IART": "Integra LifeSciences",
    "GOOGL": "Alphabet",
    "GOOG": "Alphabet",
    "AMZN": "Amazon.com",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "ITC.NS": "ITC",
    "LT.NS": "Larsen & Toubro",
    "WIPRO.NS": "Wipro",
    "BAJFINANCE.NS": "Bajaj Finance",
}
_TICKER_CTX_CACHE: Dict[str, "TickerContext"] = {}
_YF_INFO_TIMEOUT_SEC = 2.0


@dataclass(frozen=True)
class TickerContext:
    ticker: str
    exchange: str          # "US" | "NSE" | "BSE"
    benchmark_ticker: str  # "^GSPC" | "^NSEI"
    company_name: str      # Cleaned name for news search later


def _fetch_yf_company_name(ticker: str, base_symbol: str) -> str:
    """Query yfinance Ticker.info with a hard 2s timeout so Yahoo 429/401 stalls cannot hang requests."""
    result: Dict[str, str] = {}

    def _worker() -> None:
        try:
            info = yf.Ticker(ticker).info or {}
            raw_name = info.get("shortName") or info.get("longName") or ""
            if raw_name:
                cleaned = LEGAL_SUFFIX_PATTERN.sub("", str(raw_name)).strip(" ,.-")
                if cleaned:
                    result["name"] = cleaned
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=_YF_INFO_TIMEOUT_SEC)
    return result.get("name", base_symbol)


def resolve_ticker_context(raw_ticker: str) -> TickerContext:
    """Normalize symbol, assign market benchmark, and resolve company name."""
    ticker = raw_ticker.strip().upper()
    if ticker in _TICKER_CTX_CACHE:
        return _TICKER_CTX_CACHE[ticker]

    if ticker.endswith(".NS"):
        exchange, benchmark = "NSE", "^NSEI"
    elif ticker.endswith(".BO"):
        exchange, benchmark = "BSE", "^NSEI"
    else:
        exchange, benchmark = "US", "^GSPC"

    base_symbol = ticker.split(".")[0]
    if ticker in KNOWN_COMPANY_NAMES:
        company_name = KNOWN_COMPANY_NAMES[ticker]
    elif settings.skip_yf_info:
        company_name = base_symbol
    else:
        company_name = _fetch_yf_company_name(ticker, base_symbol)

    ctx = TickerContext(
        ticker=ticker,
        exchange=exchange,
        benchmark_ticker=benchmark,
        company_name=company_name,
    )
    if len(_TICKER_CTX_CACHE) < 128:
        _TICKER_CTX_CACHE[ticker] = ctx
    return ctx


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