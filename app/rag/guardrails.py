from __future__ import annotations

import re
from typing import Dict, List, Tuple

from app.rag.schemas import DateWindow, EvidenceChunk, RetrievalBundle
from app.rag.synthesis_schemas import (
    AttributionReport,
    Citation,
    FinOpsTelemetry,
    LLMRootCauseDraft,
)

MAX_QUOTE_DISPLAY_CHARS = 400
MAX_HEADLINE_CHARS = 160
MAX_SUMMARY_CHARS = 900


def _normalize_for_quote_match(text: str) -> str:
    """Normalize whitespace and smart quotes without altering substantive words."""
    cleaned = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _trim_at_word_boundary(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{clipped}..." if clipped else cleaned[: max_chars - 3] + "..."


def should_short_circuit_pre_llm(bundle: RetrievalBundle) -> Tuple[bool, str]:
    """
    Layer 1 Guardrail (Pre-LLM Bouncer):
    Bypass Gemini completely (0 tokens) if no entity-matched chunks exist in the date window.
    """
    if not bundle.chunks_ranked:
        return True, "Layer 1 short-circuit: 0 evidence chunks found inside date window."
    if not bundle.entity_match_passed:
        return True, "Layer 1 short-circuit: no retrieved chunks matched target company entity."
    return False, ""


def build_unattributed_report(
    event_id: str,
    bundle: RetrievalBundle,
    reason: str,
    finops: FinOpsTelemetry,
    extra_notes: List[str] | None = None,
) -> AttributionReport:
    notes = [reason] + (extra_notes or [])
    return AttributionReport(
        event_id=event_id,
        ticker=bundle.ticker,
        breach_date=bundle.window.anchor_date,
        window_start=bundle.window.window_start,
        window_end=bundle.window.window_end,
        attribution_status="UNATTRIBUTED_ANOMALY",
        catalyst_category="UNATTRIBUTED",
        direction_alignment="UNCLEAR",
        confidence_score=0.0,
        headline=f"Unattributed statistical anomaly for {bundle.ticker}",
        root_cause_summary=(
            f"No verifiable public filing or company-specific news inside "
            f"[{bundle.window.window_start.isoformat()} .. {bundle.window.window_end.isoformat()}] "
            f"supports a root-cause attribution. System abstained by design."
        ),
        citations=[],
        evidence_chunk_count=len(bundle.chunks_ranked),
        guardrail_notes=notes,
        finops=finops,
    )


def verify_and_finalize_report(
    event_id: str,
    bundle: RetrievalBundle,
    draft: LLMRootCauseDraft,
    finops: FinOpsTelemetry,
) -> AttributionReport:
    """
    Layer 2 Guardrail (Post-LLM Fact-Checker):
      1. Verify every citation's chunk_id exists in the retrieved chunk registry.
      2. Verify citation URL matches the exact retrieved chunk URL (no hallucinated links).
      3. Verify the chunk's published_date lies inside the strict temporal gate.
      4. Verify supporting_quote is a real substring of that exact chunk (title + text).
      5. Trim verified quotes/text cleanly for display without crashing on verbose LLM output.
      6. Strip invalid citations; if 0 valid citations survive an ATTRIBUTED draft,
         override and downgrade to UNATTRIBUTED_ANOMALY.
    """
    registry: Dict[str, EvidenceChunk] = {c.chunk_id: c for c in bundle.chunks_ranked}
    window: DateWindow = bundle.window

    verified_citations: List[Citation] = []
    notes: List[str] = []

    for cit in draft.citations:
        chunk = registry.get(cit.chunk_id)
        if chunk is None:
            notes.append(f"Dropped citation: unknown chunk_id '{cit.chunk_id}'.")
            continue

        if cit.url.strip() != chunk.url.strip():
            notes.append(f"Dropped citation '{cit.chunk_id}': URL mismatch.")
            continue

        if not window.contains(chunk.published_date):
            notes.append(f"Dropped citation '{cit.chunk_id}': published_date outside window.")
            continue

        norm_quote = _normalize_for_quote_match(cit.supporting_quote)
        norm_haystack = _normalize_for_quote_match(f"{chunk.title} {chunk.text}")
        if len(norm_quote) < 10 or norm_quote not in norm_haystack:
            notes.append(f"Dropped citation '{cit.chunk_id}': supporting_quote not found verbatim in chunk.")
            continue

        verified_citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                url=chunk.url,
                published_date=chunk.published_date.isoformat(),
                publisher=chunk.publisher,
                supporting_quote=_trim_at_word_boundary(cit.supporting_quote, MAX_QUOTE_DISPLAY_CHARS),
            )
        )

    safe_headline = _trim_at_word_boundary(draft.headline, MAX_HEADLINE_CHARS)
    safe_summary = _trim_at_word_boundary(draft.root_cause_summary, MAX_SUMMARY_CHARS)

    if draft.attribution_status == "UNATTRIBUTED_ANOMALY":
        return AttributionReport(
            event_id=event_id,
            ticker=bundle.ticker,
            breach_date=window.anchor_date,
            window_start=window.window_start,
            window_end=window.window_end,
            attribution_status="UNATTRIBUTED_ANOMALY",
            catalyst_category="UNATTRIBUTED",
            direction_alignment="UNCLEAR",
            confidence_score=0.0,
            headline=safe_headline,
            root_cause_summary=safe_summary,
            citations=verified_citations,
            evidence_chunk_count=len(bundle.chunks_ranked),
            guardrail_notes=notes,
            finops=finops,
        )

    if not verified_citations:
        return build_unattributed_report(
            event_id=event_id,
            bundle=bundle,
            reason="Layer 2 override: 0 citations survived URL and verbatim-quote verification; downgraded to UNATTRIBUTED_ANOMALY.",
            finops=finops,
            extra_notes=notes,
        )

    return AttributionReport(
        event_id=event_id,
        ticker=bundle.ticker,
        breach_date=window.anchor_date,
        window_start=window.window_start,
        window_end=window.window_end,
        attribution_status=draft.attribution_status,
        catalyst_category=draft.catalyst_category,
        direction_alignment=draft.direction_alignment,
        confidence_score=draft.confidence_score,
        headline=safe_headline,
        root_cause_summary=safe_summary,
        citations=verified_citations,
        evidence_chunk_count=len(bundle.chunks_ranked),
        guardrail_notes=notes,
        finops=finops,
    )