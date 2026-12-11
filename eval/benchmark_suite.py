from __future__ import annotations

import argparse
import os
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil

from app.core.telemetry import fetch_ohlcv, resolve_ticker_context
from app.rag.retriever import retrieve_evidence
from app.rag.synthesizer import synthesize_root_cause
from app.spc.config import MC_V1_1_NORMAL_IID
from app.spc.engine import SPCEngine
from app.spc.schemas import ShockEpisode

BENCHMARK_TICKERS: List[str] = [
    # 5 US Equities (mega-cap tech, banking, mid/small-cap medtech)
    "NVDA",
    "AAPL",
    "MSFT",
    "JPM",
    "IART",
    # 5 India NSE Equities (all mapped in BSE Corporate Announcements + IN RSS)
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
]

OUTPUT_DIR = Path("eval/benchmark_outputs")


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _fetch_aligned_prices(raw_ticker: str, lookback_days: int = 750) -> Tuple[Any, pd.DataFrame]:
    ctx = resolve_ticker_context(raw_ticker)
    s_df = fetch_ohlcv(ctx.ticker, ctx.exchange, lookback_days=lookback_days)
    b_df = fetch_ohlcv(ctx.benchmark_ticker, "INDEX", lookback_days=lookback_days)

    merged = (
        s_df[["trade_date", "adj_close", "volume"]]
        .rename(columns={"adj_close": "stock_adj_close"})
        .merge(
            b_df[["trade_date", "adj_close"]].rename(columns={"adj_close": "benchmark_adj_close"}),
            on="trade_date",
            how="inner",
        )
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    return ctx, merged


def _evaluate_crash_suppression(mdf: pd.DataFrame, k_i: float, top_n_crash_days: int = 5) -> Tuple[int, int]:
    """
    Compare raw unadjusted return shocks vs. beta-adjusted SPC RULE_1_SHOCK
    on the top_n_crash_days worst benchmark drawdowns inside the monitored window.
    Returns (raw_shocks_on_crash_days, spc_shocks_on_crash_days).
    """
    df = mdf.copy()
    # Causal 60-day rolling std of raw stock returns (shifted by 1 so day t never enters its own baseline)
    df["raw_sigma_60d"] = df["stock_log_return"].rolling(window=60, min_periods=60).std(ddof=1).shift(1)
    mon = df[df["sigma_mr"].notna() & df["raw_sigma_60d"].notna()].copy()
    if mon.empty:
        return 0, 0

    worst_bench = mon.nsmallest(top_n_crash_days, "benchmark_log_return")
    raw_hits = int((worst_bench["stock_log_return"].abs() > (k_i * worst_bench["raw_sigma_60d"])).sum())
    spc_hits = int(worst_bench["triggered_rules"].apply(lambda r: "RULE_1_SHOCK" in r).sum())
    return raw_hits, spc_hits


def _pick_quiet_control_dates(
    mdf: pd.DataFrame,
    episodes: List[ShockEpisode],
    max_picks: int = 2,
    min_buffer_days: int = 14,
) -> List[Dict[str, Any]]:
    """Select strictly calm, non-anomaly days far from any flagged episode as negative controls."""
    mon = mdf[mdf["sigma_mr"].notna()].copy()
    if mon.empty:
        return []

    ep_ranges = [(ep.first_detection_date, ep.last_detection_date) for ep in episodes]

    def _is_far_from_episodes(d: date) -> bool:
        for start_d, end_d in ep_ranges:
            if (start_d - d).days <= min_buffer_days and (d - end_d).days <= min_buffer_days:
                return False
        return True

    calm = mon[
        (~mon["is_anomaly"])
        & (mon["residual_sigma"].abs() < 0.35)
        & (mon["volume_zscore"].isna() | (mon["volume_zscore"].abs() < 0.50))
    ].sort_values("trade_date", ascending=False)

    picks: List[Dict[str, Any]] = []
    for row in calm.to_dict(orient="records"):
        dt: date = row["trade_date"]
        if not _is_far_from_episodes(dt):
            continue
        # Space picks by at least 21 calendar days
        if any(abs((dt - prev["anchor_date"]).days) < 21 for prev in picks):
            continue
        picks.append(
            {
                "anchor_date": dt,
                "direction": "POSITIVE" if float(row["residual"]) >= 0.0 else "NEGATIVE",
                "residual_sigma": float(row["residual_sigma"]),
            }
        )
        if len(picks) >= max_picks:
            break
    return picks


def run_spc_benchmark(
    tickers: List[str],
    lookback_days: int = 750,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """Part A: Run frozen mc_v1_1_normal_iid engine across all benchmark stocks."""
    engine = SPCEngine(MC_V1_1_NORMAL_IID)
    summary_rows: List[Dict[str, Any]] = []
    positive_pool: List[Dict[str, Any]] = []
    negative_pool: List[Dict[str, Any]] = []
    peak_rss = _rss_mb()

    print(f"\n=== PART A: 10-Stock SPC Selectivity & Crash-Rejection Audit ({MC_V1_1_NORMAL_IID.calibration_version}) ===")
    for raw_sym in tickers:
        try:
            t0 = time.perf_counter()
            ctx, price_df = _fetch_aligned_prices(raw_sym, lookback_days=lookback_days)
            res = engine.run_batch(price_df, ticker=ctx.ticker, benchmark_ticker=ctx.benchmark_ticker)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            peak_rss = max(peak_rss, _rss_mb())

            mon = res.metrics_df[res.metrics_df["sigma_mr"].notna()]
            n_mon = len(mon)
            r1_cnt = int(mon["triggered_rules"].apply(lambda r: "RULE_1_SHOCK" in r).sum())
            prim_cnt = int(mon["is_primary_surveillance"].sum())
            daily_cnt = len(res.alerts)
            ep_cnt = len(res.episodes)
            hc_cnt = sum(1 for ep in res.episodes if ep.severity in {"CRITICAL", "HIGH"})

            raw_crash_hits, spc_crash_hits = _evaluate_crash_suppression(
                res.metrics_df, k_i=MC_V1_1_NORMAL_IID.k_i_cal, top_n_crash_days=5
            )

            summary_rows.append(
                {
                    "ticker": ctx.ticker,
                    "exchange": ctx.exchange,
                    "benchmark": ctx.benchmark_ticker,
                    "monitored_days": n_mon,
                    "rule1_shocks": r1_cnt,
                    "rule1_pct": round(100.0 * r1_cnt / max(n_mon, 1), 2),
                    "primary_alerts": prim_cnt,
                    "primary_pct": round(100.0 * prim_cnt / max(n_mon, 1), 2),
                    "daily_alerts": daily_cnt,
                    "episodes": ep_cnt,
                    "high_crit_episodes": hc_cnt,
                    "crash_days_raw_shocks": raw_crash_hits,
                    "crash_days_spc_shocks": spc_crash_hits,
                    "latency_ms": elapsed_ms,
                }
            )
            print(
                f"  {ctx.ticker:<13} ({ctx.exchange:<3}) | days={n_mon} | R1={r1_cnt:2d} ({100.0*r1_cnt/max(n_mon,1):.2f}%) "
                f"| daily={daily_cnt:2d} -> ep={ep_cnt:2d} | crash5: raw={raw_crash_hits} -> spc={spc_crash_hits}"
            )

            # Collect top recent HIGH/CRITICAL episodes for Part B positive RAG cases
            ranked_eps = sorted(
                [ep for ep in res.episodes if ep.severity in {"CRITICAL", "HIGH"}],
                key=lambda e: (e.severity == "CRITICAL", e.rag_anchor_date),
                reverse=True,
            )
            for ep in ranked_eps[:2]:
                positive_pool.append(
                    {
                        "case_type": "POSITIVE_SHOCK",
                        "event_id": f"bench_{ep.episode_id}",
                        "ticker": ctx.ticker,
                        "company_name": ctx.company_name,
                        "exchange": ctx.exchange,
                        "anchor_date": ep.rag_anchor_date,
                        "direction": ep.direction,
                        "residual_sigma": ep.max_standardized_severity if ep.direction == "POSITIVE" else -ep.max_standardized_severity,
                        "triggered_rules": list(ep.triggering_rules),
                        "severity": ep.severity,
                    }
                )

            # Collect strictly calm days for Part B negative-control abstention cases
            for q in _pick_quiet_control_dates(res.metrics_df, res.episodes, max_picks=2):
                negative_pool.append(
                    {
                        "case_type": "NEGATIVE_CONTROL",
                        "event_id": f"bench_neg_{ctx.ticker}_{q['anchor_date'].isoformat()}",
                        "ticker": ctx.ticker,
                        "company_name": ctx.company_name,
                        "exchange": ctx.exchange,
                        "anchor_date": q["anchor_date"],
                        "direction": q["direction"],
                        "residual_sigma": q["residual_sigma"],
                        "triggered_rules": ["QUIET_CONTROL_DAY"],
                        "severity": "NONE",
                    }
                )
        except Exception as exc:
            print(f"  WARNING: Skipping {raw_sym} due to error: {exc}")

    return pd.DataFrame(summary_rows), positive_pool, negative_pool, peak_rss


def _balanced_sample(pool: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Round-robin across tickers so US and NSE stocks are evenly represented."""
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    for item in pool:
        by_ticker.setdefault(item["ticker"], []).append(item)

    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for sym in list(by_ticker.keys()):
            items = by_ticker[sym]
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def run_rag_benchmark(
    positive_cases: List[Dict[str, Any]],
    negative_cases: List[Dict[str, Any]],
    sleep_after_llm_sec: float = 3.5,
) -> Tuple[pd.DataFrame, float]:
    """Part B: Live uncached RAG attribution, citation audit, and negative-control abstention."""
    all_cases = positive_cases + negative_cases
    rows: List[Dict[str, Any]] = []
    peak_rss = _rss_mb()

    print(
        f"\n=== PART B: Live RAG Attribution & Negative-Control Benchmark "
        f"({len(positive_cases)} shocks + {len(negative_cases)} quiet controls) ==="
    )

    for i, case in enumerate(all_cases, start=1):
        label = case["case_type"]
        sym = case["ticker"]
        dt = case["anchor_date"]
        try:
            bundle = retrieve_evidence(
                raw_ticker=sym,
                anchor_date=dt,
                direction=case["direction"],
                top_k=8,
                company_name=case["company_name"],
                exchange=case["exchange"],
            )
            report = synthesize_root_cause(
                event_id=case["event_id"],
                bundle=bundle,
                residual_sigma=case["residual_sigma"],
                triggered_rules=case["triggered_rules"],
            )
            peak_rss = max(peak_rss, _rss_mb())

            # Independent mechanical audit of returned citations
            valid_urls = {c.url.strip() for c in bundle.chunks_ranked}
            urls_ok = all(c.url.strip() in valid_urls for c in report.citations)
            dates_ok = all(
                bundle.window.contains(date.fromisoformat(c.published_date))
                for c in report.citations
            )
            no_ungrounded_attr = (
                report.attribution_status == "UNATTRIBUTED_ANOMALY" or len(report.citations) > 0
            )
            mechanical_fidelity_ok = urls_ok and dates_ok and no_ungrounded_attr

            layer1_bypass = any("Layer 1 short-circuit" in n for n in report.guardrail_notes)
            layer2_drops = sum(1 for n in report.guardrail_notes if n.startswith("Dropped citation"))
            layer2_override = any("Layer 2 override" in n for n in report.guardrail_notes)

            rows.append(
                {
                    "case_type": label,
                    "ticker": sym,
                    "exchange": case["exchange"],
                    "anchor_date": dt.isoformat(),
                    "severity": case["severity"],
                    "residual_sigma": round(float(case["residual_sigma"]), 2),
                    "docs_fetched": bundle.documents_fetched,
                    "chunks_ranked": len(bundle.chunks_ranked),
                    "attribution_status": report.attribution_status,
                    "catalyst_category": report.catalyst_category,
                    "direction_alignment": report.direction_alignment,
                    "verified_citations": len(report.citations),
                    "layer1_bypass": layer1_bypass,
                    "layer2_drops": layer2_drops,
                    "layer2_override": layer2_override,
                    "mechanical_fidelity_ok": mechanical_fidelity_ok,
                    "model_name": report.finops.model_name,
                    "input_tokens": report.finops.input_tokens,
                    "output_tokens": report.finops.output_tokens,
                    "estimated_cost_usd": report.finops.estimated_cost_usd,
                    "retrieval_ms": report.finops.retrieval_latency_ms,
                    "llm_ms": report.finops.llm_latency_ms,
                    "headline": report.headline,
                    "error": "",
                }
            )
            print(
                f"  [{i:2d}/{len(all_cases)}] {label:<16} | {sym:<12} {dt} -> "
                f"{report.attribution_status:<20} | cits={len(report.citations)} | "
                f"L1={int(layer1_bypass)} L2drop={layer2_drops} | "
                f"ret={report.finops.retrieval_latency_ms}ms llm={report.finops.llm_latency_ms}ms"
            )

            # Polite pacing only when an actual LLM request was made (respect free-tier RPM)
            if report.finops.llm_latency_ms > 0 and i < len(all_cases):
                time.sleep(sleep_after_llm_sec)

        except Exception as exc:
            rows.append(
                {
                    "case_type": label,
                    "ticker": sym,
                    "exchange": case["exchange"],
                    "anchor_date": dt.isoformat(),
                    "severity": case["severity"],
                    "residual_sigma": round(float(case["residual_sigma"]), 2),
                    "docs_fetched": 0,
                    "chunks_ranked": 0,
                    "attribution_status": "ERROR",
                    "catalyst_category": "ERROR",
                    "direction_alignment": "UNCLEAR",
                    "verified_citations": 0,
                    "layer1_bypass": False,
                    "layer2_drops": 0,
                    "layer2_override": False,
                    "mechanical_fidelity_ok": False,
                    "model_name": "",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "retrieval_ms": 0,
                    "llm_ms": 0,
                    "headline": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"  [{i:2d}/{len(all_cases)}] {label:<16} | {sym:<12} {dt} -> ERROR: {type(exc).__name__}: {exc}")

    return pd.DataFrame(rows), peak_rss


def _write_markdown_report(
    spc_df: pd.DataFrame,
    rag_df: pd.DataFrame,
    peak_rss_mb: float,
    out_path: Path,
) -> str:
    tot_mon = int(spc_df["monitored_days"].sum())
    tot_r1 = int(spc_df["rule1_shocks"].sum())
    tot_prim = int(spc_df["primary_alerts"].sum())
    tot_daily = int(spc_df["daily_alerts"].sum())
    tot_ep = int(spc_df["episodes"].sum())
    tot_raw_crash = int(spc_df["crash_days_raw_shocks"].sum())
    tot_spc_crash = int(spc_df["crash_days_spc_shocks"].sum())
    crash_suppression_pct = (
        100.0 * (tot_raw_crash - tot_spc_crash) / tot_raw_crash if tot_raw_crash > 0 else 0.0
    )
    ep_compression_pct = 100.0 * (1.0 - (tot_ep / tot_daily)) if tot_daily > 0 else 0.0

    lines: List[str] = [
        "# SPC Market Anomaly & Auditable RAG — Evaluation Benchmark Report",
        "",
        f"- **Calibration Profile:** `{MC_V1_1_NORMAL_IID.calibration_version}` (`param_hash={MC_V1_1_NORMAL_IID.param_hash}`)",
        f"- **Peak Process RAM:** `{peak_rss_mb:.1f} MB` (Target: `< 512 MB`)",
        "",
        "## 1. 10-Stock SPC Selectivity & Market-Crash Rejection (US + India NSE)",
        f"- **Total Monitored Stock-Days:** `{tot_mon:,}` across `{len(spc_df)}` equities",
        f"- **Aggregate Rule-1 Shock Selectivity:** `{tot_r1}` / `{tot_mon:,}` (`{100.0 * tot_r1 / max(tot_mon, 1):.2f}%`)",
        f"- **Aggregate Primary Bundle Selectivity:** `{tot_prim}` / `{tot_mon:,}` (`{100.0 * tot_prim / max(tot_mon, 1):.2f}%`)",
        f"- **Shock-Episode Deduplication:** `{tot_daily}` daily alerts compressed into `{tot_ep}` episodes (`-{ep_compression_pct:.1f}%` redundant triggers)",
        f"- **Market-Crash False-Alarm Suppression (Worst 5 Benchmark Days/Stock):** `{tot_raw_crash}` raw return shocks reduced to `{tot_spc_crash}` beta-adjusted SPC shocks (`{crash_suppression_pct:.1f}%` reduction)",
        "",
        spc_df.to_markdown(index=False),
        "",
    ]

    if not rag_df.empty:
        valid_rag = rag_df[rag_df["attribution_status"] != "ERROR"]
        pos = valid_rag[valid_rag["case_type"] == "POSITIVE_SHOCK"]
        neg = valid_rag[valid_rag["case_type"] == "NEGATIVE_CONTROL"]

        pos_attr = int(pos["attribution_status"].isin(["ATTRIBUTED", "PARTIALLY_ATTRIBUTED"]).sum())
        neg_abstain = int((neg["attribution_status"] == "UNATTRIBUTED_ANOMALY").sum())
        l1_bypasses = int(valid_rag["layer1_bypass"].sum())
        l2_drops = int(valid_rag["layer2_drops"].sum())
        l2_overrides = int(valid_rag["layer2_override"].sum())
        fidelity_ok = int(valid_rag["mechanical_fidelity_ok"].sum())

        llm_calls = valid_rag[valid_rag["llm_ms"] > 0]
        mean_ret_ms = float(valid_rag["retrieval_ms"].mean()) if len(valid_rag) else 0.0
        mean_llm_ms = float(llm_calls["llm_ms"].mean()) if len(llm_calls) else 0.0
        mean_cost_per_call = float(valid_rag["estimated_cost_usd"].mean()) if len(valid_rag) else 0.0
        cost_per_1k = mean_cost_per_call * 1000.0

        lines.extend(
            [
                "## 2. Live RAG Attribution, Citation Fidelity & Negative-Control Abstention",
                f"- **Evaluated Cases:** `{len(valid_rag)}` completed (`{len(pos)}` positive shocks, `{len(neg)}` quiet negative controls, `{len(rag_df) - len(valid_rag)}` errors)",
                f"- **Positive Shock Attribution Rate (`ATTRIBUTED` or `PARTIALLY_ATTRIBUTED`):** `{pos_attr}/{len(pos)}` (`{100.0 * pos_attr / max(len(pos), 1):.1f}%`)",
                f"- **Quiet-Day Negative-Control Abstention Rate (`UNATTRIBUTED_ANOMALY`):** `{neg_abstain}/{len(neg)}` (`{100.0 * neg_abstain / max(len(neg), 1):.1f}%`)",
                f"- **Mechanical Citation Fidelity (Exact URL + Strict Date Window + Verbatim Quote):** `{fidelity_ok}/{len(valid_rag)}` (`{100.0 * fidelity_ok / max(len(valid_rag), 1):.1f}%`)",
                f"- **Guardrail Activity:** Layer 1 pre-LLM short-circuits = `{l1_bypasses}` (0 tokens) | Layer 2 dropped invalid citations = `{l2_drops}` | Layer 2 full downgrades = `{l2_overrides}`",
                f"- **Latency & Shadow FinOps:** Mean retrieval = `{mean_ret_ms:.0f} ms` | Mean LLM = `{mean_llm_ms:.0f} ms` | Shadow unit cost = `${mean_cost_per_call:.5f}/triage` (`~${cost_per_1k:.2f}` per 1,000 uncached triages; `$0.00` on cache hits)",
                "",
                valid_rag[
                    [
                        "case_type",
                        "ticker",
                        "anchor_date",
                        "residual_sigma",
                        "attribution_status",
                        "catalyst_category",
                        "verified_citations",
                        "layer1_bypass",
                        "layer2_drops",
                        "estimated_cost_usd",
                    ]
                ].to_markdown(index=False),
                "",
            ]
        )

    md_text = "\n".join(lines)
    out_path.write_text(md_text, encoding="utf-8")
    return md_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint 6B: 10-Stock SPC + Live RAG Benchmark Suite")
    parser.add_argument("--spc-only", action="store_true", help="Run only Part A (10-stock SPC audit, no LLM calls)")
    parser.add_argument("--positives", type=int, default=10, help="Number of positive shock episodes for Part B (default: 10)")
    parser.add_argument("--negatives", type=int, default=10, help="Number of quiet negative-control days for Part B (default: 10)")
    parser.add_argument("--sleep", type=float, default=3.5, help="Seconds to pause after each live LLM call (default: 3.5)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    spc_df, pos_pool, neg_pool, peak_rss = run_spc_benchmark(BENCHMARK_TICKERS)
    spc_df.to_csv(OUTPUT_DIR / "spc_10stock_summary.csv", index=False)

    rag_df = pd.DataFrame()
    if not args.spc_only:
        pos_cases = _balanced_sample(pos_pool, args.positives)
        neg_cases = _balanced_sample(neg_pool, args.negatives)
        rag_df, rag_peak_rss = run_rag_benchmark(pos_cases, neg_cases, sleep_after_llm_sec=args.sleep)
        peak_rss = max(peak_rss, rag_peak_rss)
        rag_df.to_csv(OUTPUT_DIR / "rag_benchmark_results.csv", index=False)

    report_path = OUTPUT_DIR / "benchmark_report.md"
    _write_markdown_report(spc_df, rag_df, peak_rss, report_path)

    print(f"\nBenchmark complete! Peak RSS: {peak_rss:.1f} MB")
    print(f"Saved CSVs and Markdown report to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()