from __future__ import annotations

from datetime import date

from app.rag.guardrails import should_short_circuit_pre_llm, verify_and_finalize_report
from app.rag.schemas import DateWindow, EvidenceChunk, RetrievalBundle
from app.rag.synthesis_schemas import Citation, FinOpsTelemetry, LLMRootCauseDraft
from app.rag.synthesizer import estimate_cost_usd


def _sample_bundle(with_chunks: bool = True, entity_ok: bool = True) -> RetrievalBundle:
    window = DateWindow.from_anchor(date(2026, 8, 27))
    chunks = []
    if with_chunks:
        chunks.append(
            EvidenceChunk(
                chunk_id="sec8k_abc_c0",
                doc_id="sec8k_abc",
                source_type="SEC_8K",
                title="SEC Form 8-K: Q2 Results (NVDA, 2026-08-26)",
                url="https://www.sec.gov/Archives/edgar/data/1045810/0001/nvda-8k.htm",
                published_date=date(2026, 8, 26),
                publisher="SEC EDGAR",
                text="NVIDIA reported quarterly revenue of $48.2 billion, up 52 percent year over year.",
                is_official_filing=True,
                bm25_score=12.0,
                authority_multiplier=1.35,
                proximity_multiplier=1.10,
                final_score=17.82,
            )
        )
    return RetrievalBundle(
        ticker="NVDA",
        company_name="NVIDIA",
        exchange="US",
        direction="POSITIVE",
        window=window,
        query_used="NVDA earnings",
        fallback_triggered=False,
        documents_fetched=len(chunks),
        chunks_ranked=chunks,
        entity_match_passed=entity_ok,
        retrieval_latency_ms=420,
    )


def _sample_finops() -> FinOpsTelemetry:
    return FinOpsTelemetry(
        cache_hit=False,
        provider_backend="developer",
        model_name="gemini-3.5-flash-lite",
        input_tokens=1000,
        output_tokens=200,
        estimated_cost_usd=estimate_cost_usd("gemini-3.5-flash-lite", 1000, 200),
        retrieval_latency_ms=420,
        llm_latency_ms=850,
    )


def test_layer1_bouncer_short_circuits_empty_or_unmatched() -> None:
    bypass_empty, _ = should_short_circuit_pre_llm(_sample_bundle(with_chunks=False, entity_ok=False))
    assert bypass_empty is True

    bypass_entity, _ = should_short_circuit_pre_llm(_sample_bundle(with_chunks=True, entity_ok=False))
    assert bypass_entity is True

    bypass_ok, _ = should_short_circuit_pre_llm(_sample_bundle(with_chunks=True, entity_ok=True))
    assert bypass_ok is False


def test_layer2_keeps_valid_verbatim_citation_and_contrarian_flag() -> None:
    bundle = _sample_bundle()
    draft = LLMRootCauseDraft(
        attribution_status="ATTRIBUTED",
        catalyst_category="EARNINGS_GUIDANCE",
        direction_alignment="CONTRARIAN",
        confidence_score=0.92,
        headline="NVIDIA beat Q2 revenue expectations",
        root_cause_summary="NVIDIA reported quarterly revenue of $48.2 billion, yet shares fell on profit taking.",
        citations=[
            Citation(
                chunk_id="sec8k_abc_c0",
                url="https://www.sec.gov/Archives/edgar/data/1045810/0001/nvda-8k.htm",
                published_date="2026-08-26",
                publisher="SEC EDGAR",
                supporting_quote="NVIDIA reported quarterly revenue of $48.2 billion, up 52 percent year over year.",
            )
        ],
    )
    report = verify_and_finalize_report("ev_1", bundle, draft, _sample_finops())
    assert report.attribution_status == "ATTRIBUTED"
    assert report.direction_alignment == "CONTRARIAN"
    assert len(report.citations) == 1
    assert report.guardrail_notes == []


def test_layer2_drops_hallucinated_url_and_downgrades_to_unattributed() -> None:
    bundle = _sample_bundle()
    draft = LLMRootCauseDraft(
        attribution_status="ATTRIBUTED",
        catalyst_category="EARNINGS_GUIDANCE",
        direction_alignment="CONSISTENT",
        confidence_score=0.88,
        headline="Hallucinated source URL test",
        root_cause_summary="Claims revenue jumped based on an invented link.",
        citations=[
            Citation(
                chunk_id="sec8k_abc_c0",
                url="https://www.fake-hallucinated-url.com/nvda",
                published_date="2026-08-26",
                publisher="SEC EDGAR",
                supporting_quote="NVIDIA reported quarterly revenue of $48.2 billion",
            )
        ],
    )
    report = verify_and_finalize_report("ev_2", bundle, draft, _sample_finops())
    assert report.attribution_status == "UNATTRIBUTED_ANOMALY"
    assert report.catalyst_category == "UNATTRIBUTED"
    assert report.citations == []
    assert any("URL mismatch" in n for n in report.guardrail_notes)


def test_layer2_drops_fabricated_quote_and_downgrades() -> None:
    bundle = _sample_bundle()
    draft = LLMRootCauseDraft(
        attribution_status="ATTRIBUTED",
        catalyst_category="M_AND_A_CORPORATE_ACTION",
        direction_alignment="CONSISTENT",
        confidence_score=0.90,
        headline="Fabricated quote test",
        root_cause_summary="Claims an acquisition that is not in the filing.",
        citations=[
            Citation(
                chunk_id="sec8k_abc_c0",
                url="https://www.sec.gov/Archives/edgar/data/1045810/0001/nvda-8k.htm",
                published_date="2026-08-26",
                publisher="SEC EDGAR",
                supporting_quote="NVIDIA announced a $50 billion acquisition of a rival chipmaker.",
            )
        ],
    )
    report = verify_and_finalize_report("ev_3", bundle, draft, _sample_finops())
    assert report.attribution_status == "UNATTRIBUTED_ANOMALY"
    assert report.citations == []
    assert any("not found verbatim" in n for n in report.guardrail_notes)

def test_long_verbatim_quote_and_summary_do_not_crash_and_trim_cleanly() -> None:
    long_sentence = (
        "The Vita Coco Company reported strong quarterly net sales growth driven by "
        "coconut water demand across North America and international retail channels, "
        "raising full-year adjusted EBITDA guidance to between $132 million and $138 million "
        "while expanding gross margins significantly across distribution partners and private label contracts "
        "compared to the prior fiscal period in every operating segment worldwide."
    )
    assert len(long_sentence) > 400

    window = DateWindow.from_anchor(date(2026, 8, 27))
    chunk = EvidenceChunk(
        chunk_id="sec8k_coco_c0",
        doc_id="sec8k_coco",
        source_type="SEC_EX99_1",
        title="Vita Coco Q2 Press Release",
        url="https://www.sec.gov/Archives/edgar/data/1482981/0001/ex99-1.htm",
        published_date=date(2026, 8, 27),
        publisher="SEC EDGAR",
        text=long_sentence,
        is_official_filing=True,
        bm25_score=14.0,
        authority_multiplier=1.5,
        proximity_multiplier=1.25,
        final_score=26.25,
    )
    bundle = RetrievalBundle(
        ticker="COCO",
        company_name="Vita Coco",
        exchange="US",
        direction="POSITIVE",
        window=window,
        query_used="Vita Coco earnings",
        fallback_triggered=False,
        documents_fetched=1,
        chunks_ranked=[chunk],
        entity_match_passed=True,
        retrieval_latency_ms=300,
    )
    draft = LLMRootCauseDraft(
        attribution_status="ATTRIBUTED",
        catalyst_category="EARNINGS_GUIDANCE",
        direction_alignment="CONSISTENT",
        confidence_score=0.95,
        headline="H" * 200,
        root_cause_summary="S" * 1000,
        citations=[
            Citation(
                chunk_id="sec8k_coco_c0",
                url=chunk.url,
                published_date="2026-08-27",
                publisher="SEC EDGAR",
                supporting_quote=long_sentence,
            )
        ],
    )

    report = verify_and_finalize_report("ev_long", bundle, draft, _sample_finops())
    assert report.attribution_status == "ATTRIBUTED"
    assert len(report.citations) == 1
    assert len(report.citations[0].supporting_quote) <= 400
    assert report.citations[0].supporting_quote.endswith("...")
    assert len(report.headline) <= 160
    assert len(report.root_cause_summary) <= 900