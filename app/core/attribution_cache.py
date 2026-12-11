from __future__ import annotations

import json
import time
from datetime import date, datetime, timezone
from typing import Optional

from google.cloud import bigquery

from app.config import settings
from app.core.bq_client import RAG_ATTRIBUTIONS_SCHEMA, get_bq_client
from app.rag.retriever import retrieve_evidence
from app.rag.synthesis_schemas import AttributionReport, Citation, FinOpsTelemetry
from app.rag.synthesizer import synthesize_root_cause


def get_cached_attribution(client: bigquery.Client, event_id: str) -> Optional[AttributionReport]:
    """Check v_rag_attributions for a cached verified report (0 LLM tokens on hit)."""
    t0 = time.perf_counter()
    query = f"""
        SELECT
            event_id,
            ticker,
            breach_date,
            window_start,
            window_end,
            attribution_status,
            catalyst_category,
            confidence_score,
            headline,
            root_cause_summary,
            direction_alignment,
            citations_json,
            evidence_chunk_count,
            provider_backend,
            model_name,
            input_tokens,
            output_tokens,
            estimated_cost_usd,
            retrieval_latency_ms,
            llm_latency_ms
        FROM `{settings.gcp_project_id}.{settings.bq_dataset}.v_rag_attributions`
        WHERE event_id = @event_id
        LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("event_id", "STRING", event_id)]
    )
    rows = list(client.query(query, job_config=job_config).result())
    if not rows:
        return None

    r = rows[0]
    raw_cits = r.citations_json
    if isinstance(raw_cits, str):
        parsed_cits = json.loads(raw_cits)
    elif isinstance(raw_cits, list):
        parsed_cits = raw_cits
    else:
        parsed_cits = []

    citations = [Citation.model_validate(c) for c in parsed_cits]
    cache_ms = int((time.perf_counter() - t0) * 1000)

    return AttributionReport(
        event_id=r.event_id,
        ticker=r.ticker,
        breach_date=r.breach_date,
        window_start=r.window_start,
        window_end=r.window_end,
        attribution_status=r.attribution_status,
        catalyst_category=r.catalyst_category,
        direction_alignment=r.direction_alignment,
        confidence_score=float(r.confidence_score or 0.0),
        headline=r.headline or "",
        root_cause_summary=r.root_cause_summary or "",
        citations=citations,
        evidence_chunk_count=int(r.evidence_chunk_count or 0),
        guardrail_notes=["Served from BigQuery v_rag_attributions cache."],
        finops=FinOpsTelemetry(
            cache_hit=True,
            provider_backend=r.provider_backend or settings.genai_backend,
            model_name=r.model_name or settings.gemini_model,
            input_tokens=int(r.input_tokens or 0),
            output_tokens=int(r.output_tokens or 0),
            estimated_cost_usd=0.0,  # Marginal cost of a cache hit is $0
            retrieval_latency_ms=cache_ms,
            llm_latency_ms=0,
        ),
    )


def save_attribution_to_bq(client: bigquery.Client, report: AttributionReport) -> None:
    """Sandbox-safe WRITE_APPEND batch load into rag_attributions."""
    table_id = f"{settings.gcp_project_id}.{settings.bq_dataset}.rag_attributions"
    row = {
        "event_id": report.event_id,
        "ticker": report.ticker,
        "breach_date": report.breach_date.isoformat(),
        "window_start": report.window_start.isoformat(),
        "window_end": report.window_end.isoformat(),
        "attribution_status": report.attribution_status,
        "catalyst_category": report.catalyst_category,
        "confidence_score": float(report.confidence_score),
        "headline": report.headline,
        "root_cause_summary": report.root_cause_summary,
        "direction_alignment": report.direction_alignment,
        "citations_json": [c.model_dump(mode="json") for c in report.citations],
        "evidence_chunk_count": int(report.evidence_chunk_count),
        "provider_backend": report.finops.provider_backend,
        "model_name": report.finops.model_name,
        "input_tokens": int(report.finops.input_tokens),
        "output_tokens": int(report.finops.output_tokens),
        "estimated_cost_usd": float(report.finops.estimated_cost_usd),
        "retrieval_latency_ms": int(report.finops.retrieval_latency_ms),
        "llm_latency_ms": int(report.finops.llm_latency_ms),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    job_config = bigquery.LoadJobConfig(
        schema=RAG_ATTRIBUTIONS_SCHEMA,
        source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )
    client.load_table_from_json([row], table_id, job_config=job_config).result()


def get_or_generate_attribution(
    client: bigquery.Client,
    event_id: str,
    ticker: str,
    anchor_date: date,
    direction: str = "NEGATIVE",
    residual_sigma: float | None = None,
    triggered_rules: list[str] | None = None,
    force_refresh: bool = False,
) -> AttributionReport:
    """Cache-first Pillar 3 + Pillar 4 orchestrator."""
    if not force_refresh:
        cached = get_cached_attribution(client, event_id)
        if cached is not None:
            return cached

    bundle = retrieve_evidence(raw_ticker=ticker, anchor_date=anchor_date, direction=direction, top_k=8)
    report = synthesize_root_cause(
        event_id=event_id,
        bundle=bundle,
        residual_sigma=residual_sigma,
        triggered_rules=triggered_rules,
    )
    save_attribution_to_bq(client, report)
    return report


if __name__ == "__main__":
    bq = get_bq_client()

    # Live end-to-end test on 1 US shock + 1 India shock, plus cache-hit replay check
    live_cases = [
        ("demo_nvda_20260827", "NVDA", date(2026, 8, 27), "POSITIVE", 3.66, ["RULE_1_SHOCK", "VOL_BREAKOUT"]),
        ("demo_rel_20261102", "RELIANCE.NS", date(2026, 11, 2), "POSITIVE", 8.66, ["RULE_1_SHOCK", "VOL_BREAKOUT"]),
    ]

    for ev_id, sym, dt, direction, sig, rules in live_cases:
        print(f"\n=== LIVE RUN: {sym} ({dt}) ===")
        rep = get_or_generate_attribution(
            bq, event_id=ev_id, ticker=sym, anchor_date=dt,
            direction=direction, residual_sigma=sig, triggered_rules=rules,
        )
        print(f"Status     : {rep.attribution_status} | Category: {rep.catalyst_category} | Align: {rep.direction_alignment} | Conf: {rep.confidence_score:.2f}")
        print(f"Headline   : {rep.headline}")
        print(f"Summary    : {rep.root_cause_summary}")
        print(f"Citations  : {len(rep.citations)} verified | Notes: {rep.guardrail_notes}")
        for c in rep.citations:
            print(f"  - [{c.published_date}] {c.publisher} ({c.chunk_id}): \"{c.supporting_quote[:100]}...\"")
        print(
            f"FinOps     : cache_hit={rep.finops.cache_hit} | ret={rep.finops.retrieval_latency_ms}ms "
            f"| llm={rep.finops.llm_latency_ms}ms | tok={rep.finops.input_tokens}/{rep.finops.output_tokens} "
            f"| est=${rep.finops.estimated_cost_usd:.6f}"
        )

    # Verify BigQuery cache hit on immediate second call
    print("\n=== CACHE-HIT CHECK: NVDA (2026-08-27) ===")
    cached_rep = get_or_generate_attribution(
        bq, event_id="demo_nvda_20260827", ticker="NVDA", anchor_date=date(2026, 8, 27), direction="POSITIVE"
    )
    print(
        f"Cache Hit  : {cached_rep.finops.cache_hit} | Latency: {cached_rep.finops.retrieval_latency_ms}ms "
        f"| LLM ms: {cached_rep.finops.llm_latency_ms} | Cost: ${cached_rep.finops.estimated_cost_usd:.6f}"
    )