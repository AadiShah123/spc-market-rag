# Equity Anomaly Surveillance (SPC + Auditable RAG)

Market-adjusted Statistical Process Control (SPC) upstream of date-windowed Retrieval-Augmented Generation (RAG) for detecting and explaining idiosyncratic equity price anomalies across US and Indian (NSE/BSE) equities.

---

## Overview & Motivation

Applying an LLM directly to daily market moves fails for two structural reasons:

1. **Market-beta contamination**: Raw return thresholds fire false alarms during broad index selloffs (where a high-beta stock drops alongside `^GSPC` or `^NSEI` without any company-specific catalyst).
2. **Mega-cap news saturation**: Large-cap tickers (`NVDA`, `AAPL`, `MSFT`, `RELIANCE.NS`) accumulate analyst notes, sector commentary, and routine corporate updates almost every week. Without a calibrated statistical trigger upstream, RAG retrieves plausible-sounding background articles on completely calm trading days.

This system separates **statistical anomaly detection** from **root-cause attribution**: only after a strictly causal, market-adjusted SPC engine flags an abnormal idiosyncratic shock or sustained drift does the RAG pipeline retrieve date-gated filings and news, synthesize an explanation, and mechanically verify every citation.

---

## 4-Pillar Architecture

```text
yfinance OHLCV ──► [1. BigQuery Warehouse] ──► v_spc_features (lagged 60d CAPM beta, residuals, vol Z)
                                                       │
                                                       ▼
                   [2. Causal SPC Engine]  ──► mc_v1_1_normal_iid (I-MR, EWMA, Nelson, Episode Grouping)
                                                       │
                                      (shock / drift anchor date)
                                                       ▼
                   [3. Date-Windowed RAG]  ──► SEC EDGAR (8-K / EX-99.1) + BSE + Google News RSS ──► BM25+
                                                       │
                                                       ▼
                   [4. Auditable Synthesis]──► Layer 1 Bouncer ─► Gemini Structured Output ─► Layer 2 Verifier
```

### 1. Telemetry & BigQuery Warehouse (`app/core/telemetry.py`, `app/core/bq_client.py`, `app/core/sql_views.py`)
- Incremental `yfinance` ingestion supporting US equities (`^GSPC` benchmark) and India NSE/BSE equities (`^NSEI` benchmark) with both forward delta sync and backward historical backfill.
- Sandbox-safe `WRITE_APPEND` loading into `raw_market_ohlcv` and `rag_attributions`.
- Deduplicated Standard SQL views (`v_market_ohlcv`, `v_spc_features`, `v_rag_attributions`, `v_finops_summary`) that align stock and benchmark calendars and compute lagged 60-day OLS beta, market-adjusted residuals, and lagged 60-day log-volume Z-scores in SQL.

### 2. Causal SPC Engine (`app/spc/`)
- Frozen, Monte Carlo-calibrated profile `mc_v1_1_normal_iid` (`param_hash=66ae034cc65d`).
- **120-trading-day warmup**: 60 days for lagged CAPM beta (`r_stock - beta_{t-1} * r_bench`) plus 60 days (59 moving ranges) for volatility baseline estimation.
- **Winsorized I-MR**: 95th-percentile Winsorized moving-range baseline (`d2_cal=1.1022224227`) with calibrated multipliers `k_i_cal=3.2060270529` and `k_mr_cal=4.4457484248`.
- **Recursive-Variance EWMA**: $\lambda = 0.2$, $L = 3.185830$ tracking sustained multi-day drift with dynamic variance recursion.
- **Confirmations & Grouping**: Lagged 60-day log-volume Z-score (`vol_z_threshold=2.5`), standardized Nelson/WECO pattern rules (`NELSON_R2_RUN9`, `NELSON_R5_WECO_R2`), and deterministic shock-episode grouping (`episode_max_gap_days=2`, opposite-sign shock splitting).

### 3. Date-Windowed Retrieval (`app/rag/retriever.py`, `edgar.py`, `news_rss.py`, `ranker.py`)
- Strict Monday-aware temporal gate: `[t - 2, t + 1]` Tue–Fri, widened to `[t - 3, t + 1]` on Mondays to capture Friday after-hours disclosures.
- **Official Filings**: SEC EDGAR Form `8-K` / `6-K` and Exhibit `EX-99.1` press releases with historical archive overflow traversal for 5Y–10Y lookbacks; modular BSE Corporate Announcements connector for Indian equities.
- **News & Ranking**: Localized US/India Google News RSS with 24h `.cache/rss/` caching, social/forum domain filtering, Jaccard headline deduplication (`threshold=0.75`), entity-match gating, and BM25+ scoring weighted by source authority and temporal proximity.

### 4. Auditable Synthesis & Two-Layer Anti-Hallucination Guardrail (`app/rag/synthesizer.py`, `guardrails.py`, `app/core/attribution_cache.py`)
- **Layer 1 (Pre-LLM Bouncer)**: Short-circuits to `UNATTRIBUTED_ANOMALY` at `$0` and `0` tokens if no entity-matched chunks exist in the date window.
- **Gemini Structured Outputs**: 3-model automatic failover chain (`gemini-3.5-flash-lite` -> `gemini-3.6-flash` -> `gemini-4-hydrogen`) across `GENAI_BACKEND=developer` or `vertex`.
- **Layer 2 (Post-LLM Verifier)**: Mechanically verifies every citation's `chunk_id`, exact `url`, in-window `published_date`, and verbatim `supporting_quote` substring match. Drops invalid citations and downgrades to `UNATTRIBUTED_ANOMALY` if zero verified citations survive.
- **Caching & FinOps**: L1 in-memory cache + BigQuery `v_rag_attributions` persistence with per-triage token, latency, and shadow USD cost tracking.

---

## Statistical Methodology & Explicit Design Notes

1. **EWMA missing-data handling**: Missing observations pause monitoring without resetting the recursive EWMA mean $Z_t$ or variance $V_t$ state to zero; monitoring resumes from the preserved prior state on the next valid observation (verified in `tests/test_spc_engine.py`).
2. **Nelson Rule 5 gating**: `NELSON_R5_WECO_R2` is implemented as a current-exceedance-gated variant requiring the current day itself to exceed $2\sigma$ on the same side alongside the 2-of-3 condition, preventing stale multi-day alerts from firing on calm days.
3. **Post-verification citation precision**: Reported citation accuracy reflects strictly **post-verification citation precision** (citations that pass Layer 2 mechanical URL, date-window, and verbatim substring checks), with all Layer 2 citation rejections and full downgrades explicitly disclosed.
4. **Observed alert selectivity**: Empirical percentages such as `1.87%` (Rule-1) and `3.21%` (Primary bundle) are reported strictly as **observed alert selectivity / trigger rates** on historical market series—not precision or pure false-positive rates (since real equity histories contain true idiosyncratic shocks).

---

## Benchmark Results

Full per-ticker and per-case logs are recorded in [eval/benchmark_outputs/benchmark_report.md](eval/benchmark_outputs/benchmark_report.md).

| Audit Dimension | Scope | Measured Result |
| :--- | :--- | :--- |
| **Rule-1 Shock Selectivity** | 10 stocks (5 US + 5 NSE), 3,900 stock-days | `1.87%` observed (`73 / 3,900`) |
| **Primary Bundle Selectivity** | I-Chart + EWMA + Nelson R2/R5 | `3.21%` observed (`125 / 3,900`) |
| **Episode Deduplication** | 156 daily alerts grouped into episodes | `-42.3%` alert compression (`156 -> 90`) |
| **Market-Crash Suppression** | Worst 5 benchmark crash days per stock | `71.4%` reduction (`7` raw shocks -> `2` SPC shocks) |
| **Runtime Footprint** | End-to-end 10-stock + RAG suite | `241.6 MB` peak process RAM |
| **Positive Shock Attribution** | 10 live HIGH/CRITICAL shock episodes (0 errors) | `9 / 10` (`90.0%`) attributed or partially attributed |
| **Post-Verification Citation Precision** | 20 live RAG evaluations (10 shocks + 10 quiet) | `20 / 20` (`100.0%`); 6 invalid citations dropped by Layer 2, 1 full downgrade (`HDFCBANK.NS`) |
| **Quiet-Day Abstention** | 10 calm non-anomaly control days | `3 / 10` (`30.0%`) abstained cleanly (`UNATTRIBUTED_ANOMALY`) |
| **Shadow Unit Cost** | Uncached live LLM triage vs. cache hit | `$0.00308` / uncached triage (`$0.00` on cache hits) |

**Note on quiet-day negative controls (`3/10` abstention):** Quieter setups (`IART`, `INFY.NS`, `ICICIBANK.NS`) abstained cleanly when no catalyst appeared in the 4-day window. By contrast, mega-caps (`NVDA`, `AAPL`, `MSFT`, `JPM`, `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`) routinely carry daily analyst ratings, sector commentary, or governance headlines inside any arbitrary 4-day window—demonstrating empirically why calibrated SPC gating must sit upstream of RAG.

---

## Dashboard & Provenance Design

The single-page dashboard ([app/static/index.html](app/static/index.html)) provides:
- **Light & Dark Themes**: High-contrast screener-style layout with `?` hover disclosures for every metric and control limit.
- **Interactive Charts**: Switch between **Price** (with severity-coded anomaly pins), **Abnormal Moves (I-Chart)**, and **Sustained Drift (EWMA)** across `3M`, `1Y`, `2Y`, `5Y`, `10Y`, or custom `From -> To` date windows.
- **Provenance vs. Causation**: Separates mechanically verified provenance (source type, same-day/`±1d` date match, verbatim quote verification) from qualitative causal plausibility indicators so users see both what was verified and where market causation remains uncertain.

<!--
### Screenshots
Add 1–2 dashboard screenshots under `docs/` and link them here:
![Dashboard Overview](docs/dashboard-dark.png)
![Event Attribution Panel](docs/attribution-light.png)
-->

---

## Quickstart & Commands

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
```bash
cp .env.example .env
```
Fill in `GCP_PROJECT_ID`, place your service account key at `secrets/gcp-key.json` (or update `GCP_CREDENTIALS_PATH`), set `SEC_USER_AGENT`, and provide `GEMINI_API_KEY` (or configure `GENAI_BACKEND=vertex`).

### 3. Run the Application
```bash
uvicorn app.api.main:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 4. Run Tests & Benchmarks
```bash
# Unit & API smoke tests (20 tests)
pytest -v

# 10-stock SPC + 20-case live RAG evaluation suite
python -m eval.benchmark_suite
```
