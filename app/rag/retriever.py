from __future__ import annotations

import time
from datetime import date
from typing import Dict, List

from app.core.telemetry import resolve_ticker_context
from app.rag.edgar import fetch_sec_8k_documents
from app.rag.news_rss import deduplicate_documents, fetch_bse_announcements, fetch_google_news_rss
from app.rag.ranker import rank_evidence_chunks
from app.rag.schemas import DateWindow, EvidenceDocument, RetrievalBundle


def retrieve_evidence(
    raw_ticker: str,
    anchor_date: date,
    direction: str = "NEGATIVE",
    top_k: int = 8,
    company_name: str | None = None,
    exchange: str | None = None,
) -> RetrievalBundle:
    """
    Retrieve, filter, deduplicate, and rank date-windowed evidence for a ticker:
      1. Build Monday-aware temporal gate ([t-3, t+1] on Mondays, [t-2, t+1] Tue-Fri).
      2. Query market-specific filings (SEC EDGAR or BSE) and localized Google News RSS.
      3. Enforce strict date bounds, Jaccard dedup, entity-match gating, and BM25+ ranking.
    """
    t0 = time.perf_counter()

    if company_name and exchange:
        ticker = raw_ticker.strip().upper()
        exch = exchange.strip().upper()
        comp = company_name.strip()
    else:
        ctx = resolve_ticker_context(raw_ticker)
        ticker, exch, comp = ctx.ticker, ctx.exchange, ctx.company_name

    window = DateWindow.from_anchor(anchor_date)
    all_docs: List[EvidenceDocument] = []
    statuses: Dict[str, str] = {}

    if exch == "US":
        sec_docs, sec_status = fetch_sec_8k_documents(ticker=ticker, window=window)
        all_docs.extend(sec_docs)
        statuses["sec_edgar"] = sec_status
    else:
        bse_docs, bse_status = fetch_bse_announcements(ticker=ticker, window=window)
        all_docs.extend(bse_docs)
        statuses["bse_announcements"] = bse_status

    rss_docs, query_used, fb_used, rss_status = fetch_google_news_rss(
        ticker=ticker,
        company_name=comp,
        exchange=exch,
        window=window,
    )
    all_docs.extend(rss_docs)
    statuses["google_news_rss"] = rss_status

    # Final defensive date-window enforcement across every connector
    in_window_docs = [d for d in all_docs if window.contains(d.published_date)]
    deduped_docs = deduplicate_documents(in_window_docs, jaccard_threshold=0.75)

    top_chunks, entity_ok = rank_evidence_chunks(
        documents=deduped_docs,
        ticker=ticker,
        company_name=comp,
        direction=direction,
        window=window,
        top_k=top_k,
    )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return RetrievalBundle(
        ticker=ticker,
        company_name=comp,
        exchange=exch,
        direction=direction.upper(),
        window=window,
        query_used=query_used,
        fallback_triggered=fb_used,
        documents_fetched=len(deduped_docs),
        chunks_ranked=top_chunks,
        entity_match_passed=entity_ok,
        retrieval_latency_ms=elapsed_ms,
        connector_statuses=statuses,
    )


if __name__ == "__main__":
    # Manual verification across US and India shock dates
    test_cases = [
        ("NVDA", date(2026, 8, 27), "POSITIVE"),       # Thursday (standard [t-2, t+1])
        ("NVDA", date(2026, 11, 23), "POSITIVE"),      # Monday (widened [t-3, t+1])
        ("RELIANCE.NS", date(2026, 11, 2), "POSITIVE"), # Monday India (widened [t-3, t+1])
    ]

    for sym, anchor, direction in test_cases:
        bundle = retrieve_evidence(sym, anchor_date=anchor, direction=direction, top_k=5)
        w = bundle.window
        print(
            f"\n=== {bundle.ticker} ({bundle.company_name}) | Anchor: {w.anchor_date} "
            f"| Window: [{w.window_start} .. {w.window_end}] (Mon-wide={w.is_monday_widened}) ==="
        )
        print(
            f"Connectors: {bundle.connector_statuses} | Docs: {bundle.documents_fetched} "
            f"| Ranked chunks: {len(bundle.chunks_ranked)} | Entity match: {bundle.entity_match_passed} "
            f"| Latency: {bundle.retrieval_latency_ms} ms"
        )
        for rank_i, ch in enumerate(bundle.chunks_ranked, start=1):
            snippet = ch.text[:110].replace("\n", " ")
            print(
                f"  {rank_i}. [{ch.source_type}] ({ch.published_date}) score={ch.final_score:.2f} "
                f"| {ch.publisher}: {ch.title[:75]}"
            )
            print(f"     {snippet}...")