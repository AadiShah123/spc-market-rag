from __future__ import annotations

import os
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.cloud import bigquery
from pydantic import BaseModel, Field

from app.config import settings
from app.core.attribution_cache import get_cached_attribution, get_or_generate_attribution
from app.core.bq_client import (
    bootstrap_warehouse,
    fetch_spc_features,
    get_bq_client,
    sync_ticker_telemetry,
)
from app.core.telemetry import TickerContext
from app.rag.synthesis_schemas import AttributionReport
from app.spc.config import MC_V1_1_NORMAL_IID
from app.spc.engine import SPCEngine

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

RANGE_DISPLAY_DAYS: Dict[str, int] = {
    "3M": 92,
    "1Y": 365,
    "2Y": 730,
    "5Y": 1825,
    "10Y": 3650,
}
WARMUP_CALENDAR_BUFFER_DAYS = 230  # Guarantees 120 trading days of causal warmup before display start

_BQ_CLIENT: Optional[bigquery.Client] = None
_L1_ATTRIBUTION_CACHE: Dict[str, AttributionReport] = {}
_ANALYZE_CACHE: "OrderedDict[str, Tuple[TickerContext, pd.DataFrame, int, float]]" = OrderedDict()
_ANALYZE_CACHE_LOCK = Lock()
_ANALYZE_CACHE_MAX_ITEMS = 15
_ANALYZE_CACHE_TTL_SEC = 1800.0
_LIVE_RAG_TIMESTAMPS: Dict[str, Deque[float]] = defaultdict(deque)
_RATE_LIMIT_LOCK = Lock()
_RATE_LIMIT_WINDOW_SEC = 3600.0


def _get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first_ip = xff.split(",")[0].strip()
        if first_ip:
            return first_ip
    return request.client.host if request.client and request.client.host else "unknown"


def _enforce_live_rag_rate_limit(request: Request) -> None:
    limit = settings.live_rag_rate_limit_per_hour
    if limit <= 0:
        return
    ip = _get_client_ip(request)
    now = time.monotonic()
    with _RATE_LIMIT_LOCK:
        q = _LIVE_RAG_TIMESTAMPS[ip]
        while q and (now - q[0]) >= _RATE_LIMIT_WINDOW_SEC:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Live RAG rate limit exceeded ({limit} uncached attributions/hour). Cached episodes remain available.",
            )
        q.append(now)


def _get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _clean_float(val: Any, scale: float = 1.0, ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fval):
        return None
    return round(fval * scale, ndigits)


def _require_bq() -> bigquery.Client:
    global _BQ_CLIENT
    if _BQ_CLIENT is None:
        _BQ_CLIENT = get_bq_client()
    return _BQ_CLIENT


@asynccontextmanager
async def lifespan(_: FastAPI):
    bq = _require_bq()
    bootstrap_warehouse(bq)
    yield


app = FastAPI(
    title="SPC Market Anomaly Detection & Auditable RAG Engine",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=24, examples=["NVDA", "RELIANCE.NS"])
    range_key: Literal["3M", "1Y", "2Y", "5Y", "10Y", "CUSTOM"] = "2Y"
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    k_i_override: Optional[float] = Field(default=None, ge=2.0, le=5.0)
    vol_z_override: Optional[float] = Field(default=None, ge=1.0, le=5.0)


class ExplainRequest(BaseModel):
    event_id: str = Field(..., min_length=4, max_length=64)
    ticker: str = Field(..., min_length=1, max_length=24)
    anchor_date: date
    direction: str = Field(default="NEGATIVE")
    residual_sigma: Optional[float] = None
    triggered_rules: List[str] = Field(default_factory=list)
    force_refresh: bool = False


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "calibration_version": MC_V1_1_NORMAL_IID.calibration_version,
        "param_hash": MC_V1_1_NORMAL_IID.param_hash,
        "genai_backend": settings.genai_backend,
        "gemini_model": settings.gemini_model,
        "bq_project": settings.gcp_project_id,
        "bq_dataset": settings.bq_dataset,
        "process_rss_mb": _get_rss_mb(),
        "l1_cached_attributions": len(_L1_ATTRIBUTION_CACHE),
    }


def _get_cached_features(ticker_key: str, required_lookback_days: int) -> Optional[Tuple[TickerContext, pd.DataFrame]]:
    now = time.monotonic()
    with _ANALYZE_CACHE_LOCK:
        entry = _ANALYZE_CACHE.get(ticker_key)
        if entry is None:
            return None
        ctx, feat_df, covered_days, cached_at = entry
        if (now - cached_at) >= _ANALYZE_CACHE_TTL_SEC:
            _ANALYZE_CACHE.pop(ticker_key, None)
            return None
        if covered_days < required_lookback_days:
            return None
        _ANALYZE_CACHE.move_to_end(ticker_key)
        return ctx, feat_df


def _set_cached_features(
    ticker_key: str,
    ctx: TickerContext,
    feat_df: pd.DataFrame,
    covered_lookback_days: int,
) -> None:
    now = time.monotonic()
    with _ANALYZE_CACHE_LOCK:
        _ANALYZE_CACHE[ticker_key] = (ctx, feat_df, covered_lookback_days, now)
        _ANALYZE_CACHE.move_to_end(ticker_key)
        while len(_ANALYZE_CACHE) > _ANALYZE_CACHE_MAX_ITEMS:
            _ANALYZE_CACHE.popitem(last=False)


@app.post("/api/analyze")
def analyze_ticker(req: AnalyzeRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    today = date.today()
    ticker_key = req.ticker.strip().upper()

    use_custom_dates = req.start_date is not None or req.end_date is not None
    if use_custom_dates:
        eff_end = min(req.end_date or today, today)
        fallback_days = RANGE_DISPLAY_DAYS.get(req.range_key, 730)
        eff_start = req.start_date or (eff_end - timedelta(days=fallback_days))
        if eff_start >= eff_end:
            raise HTTPException(status_code=422, detail="Start date must be earlier than end date.")
        if (eff_end - eff_start).days < 7:
            raise HTTPException(status_code=422, detail="Custom range must span at least 7 calendar days.")
        fetch_lookback_days = max(1, (today - eff_start).days) + WARMUP_CALENDAR_BUFFER_DAYS
        effective_range_key = "CUSTOM"
    else:
        if req.range_key == "CUSTOM":
            raise HTTPException(status_code=422, detail="Provide start_date and end_date for a CUSTOM range.")
        display_days = RANGE_DISPLAY_DAYS[req.range_key]
        fetch_lookback_days = display_days + WARMUP_CALENDAR_BUFFER_DAYS
        effective_range_key = req.range_key

    cached = _get_cached_features(ticker_key, fetch_lookback_days)
    if cached is not None:
        ctx, feat_df = cached
        stock_added, bench_added = 0, 0
    else:
        bq = _require_bq()
        try:
            ctx, stock_added, bench_added = sync_ticker_telemetry(
                bq, ticker_key, lookback_days=fetch_lookback_days
            )
            feat_df = fetch_spc_features(bq, ctx.ticker)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Market data sync failed: {exc}") from exc

        if feat_df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No market data found for '{req.ticker}'. Check ticker symbol (e.g., NVDA or RELIANCE.NS).",
            )
        _set_cached_features(ticker_key, ctx, feat_df, fetch_lookback_days)

    profile = MC_V1_1_NORMAL_IID
    is_custom_profile = False
    if req.k_i_override is not None or req.vol_z_override is not None:
        profile = replace(
            MC_V1_1_NORMAL_IID,
            k_i_cal=req.k_i_override if req.k_i_override is not None else MC_V1_1_NORMAL_IID.k_i_cal,
            vol_z_threshold=req.vol_z_override if req.vol_z_override is not None else MC_V1_1_NORMAL_IID.vol_z_threshold,
        )
        is_custom_profile = True

    # Run causal engine across full available history so EWMA/baselines stay consistent across range zooms
    engine = SPCEngine(profile)
    spc_result = engine.run_batch(feat_df, ticker=ctx.ticker, benchmark_ticker=ctx.benchmark_ticker)

    mdf = spc_result.metrics_df.copy()
    mdf["stock_adj_close"] = feat_df.sort_values("trade_date").reset_index(drop=True)["stock_adj_close"].to_numpy()

    monitored_all = mdf[mdf["sigma_mr"].notna()].reset_index(drop=True)
    if monitored_all.empty:
        raise HTTPException(
            status_code=422,
            detail=f"Not enough history for '{ctx.ticker}' to complete the 120-day SPC warmup.",
        )

    latest_dt: date = monitored_all["trade_date"].iloc[-1]
    if use_custom_dates:
        slice_start = eff_start
        slice_end = min(eff_end, latest_dt)
    else:
        slice_end = latest_dt
        slice_start = latest_dt - timedelta(days=RANGE_DISPLAY_DAYS[effective_range_key])

    monitored = monitored_all[
        (monitored_all["trade_date"] >= slice_start) & (monitored_all["trade_date"] <= slice_end)
    ].reset_index(drop=True)
    if monitored.empty:
        raise HTTPException(
            status_code=422,
            detail=f"No monitored trading days found for '{ctx.ticker}' between {slice_start.isoformat()} and {slice_end.isoformat()}.",
        )

    n_mon = len(monitored)
    rule1_count = int(monitored["triggered_rules"].apply(lambda r: "RULE_1_SHOCK" in r).sum())
    primary_count = int(monitored["is_primary_surveillance"].sum())
    episodes_in_range = [
        ep
        for ep in spc_result.episodes
        if ep.last_detection_date >= slice_start and ep.first_detection_date <= slice_end
    ]
    episodes_sorted = sorted(episodes_in_range, key=lambda ep: ep.first_detection_date, reverse=True)
    high_crit_count = sum(1 for ep in episodes_sorted if ep.severity in {"CRITICAL", "HIGH"})

    series = {
        "dates": [d.isoformat() for d in monitored["trade_date"]],
        "stock_close": [_clean_float(v, 1.0, 2) for v in monitored["stock_adj_close"]],
        "rolling_beta": [_clean_float(v, 1.0, 3) for v in monitored["rolling_beta"]],
        "residual_pct": [_clean_float(v, 100.0, 3) for v in monitored["residual"]],
        "i_ucl_pct": [_clean_float(v, 100.0, 3) for v in monitored["i_ucl"]],
        "i_lcl_pct": [_clean_float(v, 100.0, 3) for v in monitored["i_lcl"]],
        "ewma_pct": [_clean_float(v, 100.0, 3) for v in monitored["ewma_val"]],
        "ewma_ucl_pct": [_clean_float(v, 100.0, 3) for v in monitored["ewma_ucl"]],
        "ewma_lcl_pct": [_clean_float(v, 100.0, 3) for v in monitored["ewma_lcl"]],
        "residual_sigma": [_clean_float(v, 1.0, 2) for v in monitored["residual_sigma"]],
        "volume_zscore": [_clean_float(v, 1.0, 2) for v in monitored["volume_zscore"]],
        "severity": [str(v) for v in monitored["severity"]],
        "is_anomaly": [bool(v) for v in monitored["is_anomaly"]],
        "triggered_rules": [list(r) for r in monitored["triggered_rules"]],
    }

    return {
        "ticker": ctx.ticker,
        "company_name": ctx.company_name,
        "exchange": ctx.exchange,
        "benchmark_ticker": ctx.benchmark_ticker,
        "range_key": effective_range_key,
        "window": {
            "start_date": monitored["trade_date"].iloc[0].isoformat(),
            "end_date": monitored["trade_date"].iloc[-1].isoformat(),
        },
        "rows_synced": {"stock": stock_added, "benchmark": bench_added},
        "is_custom_profile": is_custom_profile,
        "profile_metadata": spc_result.profile_metadata,
        "summary": {
            "monitored_days": n_mon,
            "rule1_shocks": rule1_count,
            "rule1_selectivity_pct": round(100.0 * rule1_count / max(n_mon, 1), 2),
            "primary_alerts": primary_count,
            "primary_selectivity_pct": round(100.0 * primary_count / max(n_mon, 1), 2),
            "episode_count": len(episodes_sorted),
            "high_critical_episodes": high_crit_count,
            "analyze_latency_ms": int((time.perf_counter() - t0) * 1000),
            "process_rss_mb": _get_rss_mb(),
        },
        "series": series,
        "episodes": [ep.to_dict() for ep in episodes_sorted],
    }


@app.post("/api/explain")
def explain_episode(req: ExplainRequest, request: Request) -> Dict[str, Any]:
    t0 = time.perf_counter()
    effective_force_refresh = req.force_refresh and settings.allow_force_refresh

    if not effective_force_refresh and req.event_id in _L1_ATTRIBUTION_CACHE:
        cached = _L1_ATTRIBUTION_CACHE[req.event_id]
        hit_ms = max(1, int((time.perf_counter() - t0) * 1000))
        fast_copy = cached.model_copy(
            update={
                "guardrail_notes": ["Served from L1 RAM cache (backed by BigQuery v_rag_attributions)."],
                "finops": cached.finops.model_copy(
                    update={
                        "cache_hit": True,
                        "estimated_cost_usd": 0.0,
                        "retrieval_latency_ms": hit_ms,
                        "llm_latency_ms": 0,
                    }
                ),
            }
        )
        return fast_copy.model_dump(mode="json")

    bq = _require_bq()
    if not effective_force_refresh:
        try:
            bq_cached = get_cached_attribution(bq, req.event_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Attribution cache lookup failed: {exc}") from exc
        if bq_cached is not None:
            _L1_ATTRIBUTION_CACHE[req.event_id] = bq_cached
            return bq_cached.model_dump(mode="json")

    _enforce_live_rag_rate_limit(request)

    try:
        report = get_or_generate_attribution(
            client=bq,
            event_id=req.event_id,
            ticker=req.ticker,
            anchor_date=req.anchor_date,
            direction=req.direction,
            residual_sigma=req.residual_sigma,
            triggered_rules=req.triggered_rules,
            force_refresh=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Attribution pipeline failed: {exc}") from exc

    _L1_ATTRIBUTION_CACHE[req.event_id] = report
    return report.model_dump(mode="json")


@app.get("/api/finops")
def finops_summary() -> Dict[str, Any]:
    bq = _require_bq()
    query = f"""
        SELECT
            ticker,
            provider_backend,
            model_name,
            attribution_status,
            attribution_count,
            total_input_tokens,
            total_output_tokens,
            total_estimated_cost_usd,
            avg_retrieval_latency_ms,
            avg_llm_latency_ms
        FROM `{settings.gcp_project_id}.{settings.bq_dataset}.v_finops_summary`
        ORDER BY attribution_count DESC
        LIMIT 50
    """
    rows = [dict(r.items()) for r in bq.query(query).result()]
    return {
        "process_rss_mb": _get_rss_mb(),
        "rows": rows,
    }