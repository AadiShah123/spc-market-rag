from __future__ import annotations

from datetime import date
from typing import List, Literal

from pydantic import BaseModel, Field

AttributionStatus = Literal["ATTRIBUTED", "PARTIALLY_ATTRIBUTED", "UNATTRIBUTED_ANOMALY"]
CatalystCategory = Literal[
    "EARNINGS_GUIDANCE",
    "REGULATORY_LEGAL",
    "M_AND_A_CORPORATE_ACTION",
    "LEADERSHIP_GOVERNANCE",
    "ANALYST_RATING",
    "MACRO_SECTOR_SPILLOVER",
    "UNATTRIBUTED",
]
DirectionAlignment = Literal["CONSISTENT", "CONTRARIAN", "UNCLEAR"]


class Citation(BaseModel):
    chunk_id: str = Field(..., description="Exact chunk_id from the provided evidence list.")
    url: str = Field(..., description="Exact URL copied verbatim from that chunk.")
    published_date: str = Field(..., description="ISO date YYYY-MM-DD copied verbatim from that chunk.")
    publisher: str = Field(..., description="Publisher or filing source name.")
    supporting_quote: str = Field(
        ...,
        description="Concise verbatim 1-2 sentence substring (under 300 characters) copied directly from the chunk text.",
    )


class LLMRootCauseDraft(BaseModel):
    """Exact JSON schema enforced via Gemini Structured Outputs (no brittle length walls)."""

    attribution_status: AttributionStatus
    catalyst_category: CatalystCategory
    direction_alignment: DirectionAlignment = Field(
        ...,
        description="CONSISTENT if news matches move direction, CONTRARIAN for sell-the-news/relief rallies, UNCLEAR if mixed or absent.",
    )
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    headline: str = Field(..., description="Concise headline under 140 characters.")
    root_cause_summary: str = Field(..., description="Concise 2-4 sentence factual summary under 700 characters.")
    citations: List[Citation] = Field(default_factory=list)


class FinOpsTelemetry(BaseModel):
    cache_hit: bool = False
    provider_backend: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retrieval_latency_ms: int = 0
    llm_latency_ms: int = 0


class AttributionReport(BaseModel):
    """Final verified, auditable Pillar 4 output stored in BigQuery and returned to the UI."""

    event_id: str
    ticker: str
    breach_date: date
    window_start: date
    window_end: date
    attribution_status: AttributionStatus
    catalyst_category: CatalystCategory
    direction_alignment: DirectionAlignment
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    headline: str
    root_cause_summary: str
    citations: List[Citation] = Field(default_factory=list)
    evidence_chunk_count: int = 0
    guardrail_notes: List[str] = Field(default_factory=list)
    finops: FinOpsTelemetry