from __future__ import annotations

import json
import logging
import time
from typing import Dict, List, Tuple

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import settings
from app.rag.guardrails import (
    build_unattributed_report,
    should_short_circuit_pre_llm,
    verify_and_finalize_report,
)
from app.rag.schemas import RetrievalBundle
from app.rag.synthesis_schemas import (
    AttributionReport,
    FinOpsTelemetry,
    LLMRootCauseDraft,
)

logger = logging.getLogger("spc_market_rag.finops")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Published Paid-Tier per-1M-token USD reference rates (input, output incl. thinking)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
}
DEFAULT_PRICING_PER_1M = (0.30, 2.50)

# Transient HTTP status codes that trigger backoff + free-tier model failover
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
FALLBACK_MODEL_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"]


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, DEFAULT_PRICING_PER_1M)
    cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


def build_genai_client() -> genai.Client:
    """
    One-flag enterprise portability:
      - GENAI_BACKEND=developer -> Free-tier Gemini Developer API (GEMINI_API_KEY)
      - GENAI_BACKEND=vertex    -> Enterprise GCP Vertex AI (IAM / ADC / Project ID)
    """
    backend = settings.genai_backend.strip().lower()
    if backend == "vertex":
        return genai.Client(
            vertexai=True,
            project=settings.gcp_project_id,
            location=settings.gcp_vertex_location,
        )
    if backend == "developer":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is missing in .env while GENAI_BACKEND=developer.")
        return genai.Client(api_key=settings.gemini_api_key)
    raise ValueError(f"Unsupported GENAI_BACKEND='{settings.genai_backend}'. Use 'developer' or 'vertex'.")


def _build_grounded_prompt(
    bundle: RetrievalBundle,
    residual_sigma: float | None = None,
    triggered_rules: list[str] | None = None,
) -> str:
    w = bundle.window
    sigma_txt = f"{residual_sigma:+.2f} sigma" if residual_sigma is not None else "statistically abnormal"
    rules_txt = ", ".join(triggered_rules) if triggered_rules else "SPC_BREACH"

    evidence_blocks = []
    for idx, ch in enumerate(bundle.chunks_ranked, start=1):
        evidence_blocks.append(
            f"[EVIDENCE {idx}]\n"
            f"chunk_id: {ch.chunk_id}\n"
            f"source_type: {ch.source_type}\n"
            f"publisher: {ch.publisher}\n"
            f"published_date: {ch.published_date.isoformat()}\n"
            f"url: {ch.url}\n"
            f"title: {ch.title}\n"
            f"text: {ch.text}\n"
        )
    joined_evidence = "\n".join(evidence_blocks)

    return f"""You are an institutional equity risk surveillance analyst.
Assess whether the date-windowed evidence below identifies a plausible company-specific catalyst coinciding with the statistical price anomaly.

ANOMALY CONTEXT:
- Ticker: {bundle.ticker} ({bundle.company_name}, {bundle.exchange})
- Anchor Date: {w.anchor_date.isoformat()}
- Permitted Evidence Window: [{w.window_start.isoformat()} .. {w.window_end.isoformat()}]
- Move Direction: {bundle.direction} ({sigma_txt})
- Triggered SPC Rules: {rules_txt}

STRICT GROUNDING & CAUSAL DISCIPLINE RULES:
1. Use ONLY the evidence chunks provided below. Do NOT rely on outside knowledge or speculate about "general market sentiment".
2. Distinguish event coincidence from proven causation: an SEC/BSE filing proves what the company disclosed, NOT why investors sold or bought. Use calibrated language ("coincided with", "plausible catalyst", "reported alongside") rather than claiming a filing definitively caused the full price move unless a cited source explicitly reports the market reaction.
3. Surface mixed or offsetting signals explicitly (e.g., if earnings beat or organic guidance was reaffirmed while reported revenue was trimmed for FX, state both sides and consider PARTIALLY_ATTRIBUTED if the disclosed items only partially explain the magnitude of the move).
4. If the chunks are routine boilerplate, unrelated, or lack a concrete company-specific catalyst, set attribution_status="UNATTRIBUTED_ANOMALY", catalyst_category="UNATTRIBUTED", direction_alignment="UNCLEAR", confidence_score=0.0, and citations=[].
5. For every claim you attribute, attach a citation using the EXACT chunk_id, EXACT url, EXACT published_date, and a VERBATIM supporting_quote (1-2 sentences, under 300 chars) copied character-for-character from that chunk's title or text (no paraphrasing, no ellipses "...").
6. If positive news coincided with a NEGATIVE move (sell-the-news), or negative news coincided with a POSITIVE move, set direction_alignment="CONTRARIAN".
7. Keep headline under 140 characters and root_cause_summary concise (2-4 factual sentences).

RETRIEVED EVIDENCE:
{joined_evidence}
"""

def _emit_finops_log(report: AttributionReport) -> None:
    payload = {
        "event": "rag_attribution_finops",
        "event_id": report.event_id,
        "ticker": report.ticker,
        "breach_date": report.breach_date.isoformat(),
        "attribution_status": report.attribution_status,
        "catalyst_category": report.catalyst_category,
        "verified_citations": len(report.citations),
        "cache_hit": report.finops.cache_hit,
        "provider_backend": report.finops.provider_backend,
        "model_name": report.finops.model_name,
        "input_tokens": report.finops.input_tokens,
        "output_tokens": report.finops.output_tokens,
        "estimated_cost_usd": report.finops.estimated_cost_usd,
        "retrieval_latency_ms": report.finops.retrieval_latency_ms,
        "llm_latency_ms": report.finops.llm_latency_ms,
    }
    logger.info(json.dumps(payload))


def _generate_with_failover(
    client: genai.Client,
    primary_model: str,
    prompt: str,
    retries_per_model: int = 2,
) -> Tuple[object, str, int]:
    """Call Gemini Structured Outputs with short backoff and automatic model failover on 429/503."""
    candidates: List[str] = [primary_model] + [m for m in FALLBACK_MODEL_CHAIN if m != primary_model]
    last_exc: Exception | None = None

    for model_name in candidates:
        for attempt in range(retries_per_model):
            t0 = time.perf_counter()
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=LLMRootCauseDraft,
                    ),
                )
                return resp, model_name, int((time.perf_counter() - t0) * 1000)
            except genai_errors.APIError as exc:
                last_exc = exc
                status = getattr(exc, "code", None)
                if status in RETRYABLE_STATUS_CODES:
                    wait_sec = 2.0 * (attempt + 1)
                    logger.info(
                        json.dumps(
                            {
                                "event": "gemini_retry_or_failover",
                                "model_attempted": model_name,
                                "attempt": attempt + 1,
                                "status_code": status,
                                "wait_sec": wait_sec,
                            }
                        )
                    )
                    time.sleep(wait_sec)
                    continue
                raise

    assert last_exc is not None
    raise last_exc


def synthesize_root_cause(
    event_id: str,
    bundle: RetrievalBundle,
    residual_sigma: float | None = None,
    triggered_rules: list[str] | None = None,
) -> AttributionReport:
    """
    Full Pillar 4 synthesis pipeline:
      Layer 1 Pre-LLM Bouncer -> Gemini Structured Outputs (with failover) -> Layer 2 Verifier -> FinOps Log.
    """
    backend = settings.genai_backend.strip().lower()
    primary_model = settings.gemini_model

    # Layer 1: Pre-LLM short-circuit (0 tokens, 0 LLM latency)
    bypass, reason = should_short_circuit_pre_llm(bundle)
    if bypass:
        finops = FinOpsTelemetry(
            cache_hit=False,
            provider_backend=backend,
            model_name=primary_model,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            retrieval_latency_ms=bundle.retrieval_latency_ms,
            llm_latency_ms=0,
        )
        report = build_unattributed_report(event_id=event_id, bundle=bundle, reason=reason, finops=finops)
        _emit_finops_log(report)
        return report

    client = build_genai_client()
    prompt = _build_grounded_prompt(bundle, residual_sigma=residual_sigma, triggered_rules=triggered_rules)
    response, actual_model, llm_ms = _generate_with_failover(client, primary_model, prompt)

    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    out_tok = cand_tok + thought_tok
    est_cost = estimate_cost_usd(actual_model, in_tok, out_tok)

    finops = FinOpsTelemetry(
        cache_hit=False,
        provider_backend=backend,
        model_name=actual_model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=est_cost,
        retrieval_latency_ms=bundle.retrieval_latency_ms,
        llm_latency_ms=llm_ms,
    )

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, LLMRootCauseDraft):
        draft = parsed
    else:
        draft = LLMRootCauseDraft.model_validate_json(response.text)

    # Layer 2: Mechanical URL + verbatim quote verification
    report = verify_and_finalize_report(event_id=event_id, bundle=bundle, draft=draft, finops=finops)
    _emit_finops_log(report)
    return report