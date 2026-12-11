from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List


@dataclass(frozen=True)
class DateWindow:
    """
    Strict calendar-day retrieval gate around an anomaly anchor date:
      - Tuesday-Friday: [t - 2, t + 1]
      - Monday        : [t - 3, t + 1] (captures Friday after-hours disclosures)
    """

    anchor_date: date
    window_start: date
    window_end: date
    is_monday_widened: bool

    @classmethod
    def from_anchor(cls, anchor_date: date) -> "DateWindow":
        is_monday = anchor_date.weekday() == 0
        lookback = 3 if is_monday else 2
        return cls(
            anchor_date=anchor_date,
            window_start=anchor_date - timedelta(days=lookback),
            window_end=anchor_date + timedelta(days=1),
            is_monday_widened=is_monday,
        )

    def contains(self, candidate_date: date) -> bool:
        return self.window_start <= candidate_date <= self.window_end

    def to_dict(self) -> Dict[str, Any]:
        return {
            "anchor_date": self.anchor_date.isoformat(),
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "is_monday_widened": self.is_monday_widened,
        }


@dataclass(frozen=True)
class EvidenceDocument:
    """Single date-verified source document fetched from SEC, BSE, or RSS."""

    doc_id: str
    source_type: str       # "SEC_EX99_1" | "SEC_8K" | "BSE_ANNOUNCEMENT" | "GOOGLE_NEWS_RSS"
    title: str
    url: str
    published_date: date
    publisher: str
    raw_text: str
    is_official_filing: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["published_date"] = self.published_date.isoformat()
        return d


@dataclass(frozen=True)
class EvidenceChunk:
    """Scored text chunk passed to Pillar 4 synthesis and citation verification."""

    chunk_id: str
    doc_id: str
    source_type: str
    title: str
    url: str
    published_date: date
    publisher: str
    text: str
    is_official_filing: bool
    bm25_score: float
    authority_multiplier: float
    proximity_multiplier: float
    final_score: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["published_date"] = self.published_date.isoformat()
        return d


@dataclass
class RetrievalBundle:
    """Complete Pillar 3 output with provenance, connector diagnostics, and top-k chunks."""

    ticker: str
    company_name: str
    exchange: str
    direction: str
    window: DateWindow
    query_used: str
    fallback_triggered: bool
    documents_fetched: int
    chunks_ranked: List[EvidenceChunk] = field(default_factory=list)
    entity_match_passed: bool = False
    retrieval_latency_ms: int = 0
    connector_statuses: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "exchange": self.exchange,
            "direction": self.direction,
            "window": self.window.to_dict(),
            "query_used": self.query_used,
            "fallback_triggered": self.fallback_triggered,
            "documents_fetched": self.documents_fetched,
            "entity_match_passed": self.entity_match_passed,
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "connector_statuses": self.connector_statuses,
            "chunks_ranked": [c.to_dict() for c in self.chunks_ranked],
        }