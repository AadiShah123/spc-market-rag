from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Deque, Dict, List, Optional, Tuple

import pandas as pd

from app.spc.config import MC_V1_1_NORMAL_IID, SPCCalibrationProfile


@dataclass
class SPCState:
    """
    Serializable causal monitoring state for incremental daily processing.
    Preserves rolling buffers, recursive EWMA state (ewma_z, ewma_v),
    and pattern-rule state across batches and missing observations.
    """

    ticker: str
    benchmark_ticker: str
    param_hash: str
    beta_window: int
    residual_window: int

    prev_stock_adj_close: Optional[float] = None
    prev_benchmark_adj_close: Optional[float] = None
    prev_residual: Optional[float] = None

    return_buffer: Deque[Tuple[float, float]] = field(default_factory=deque)
    log_vol_buffer: Deque[float] = field(default_factory=deque)
    mr_buffer: Deque[float] = field(default_factory=deque)

    # Recursive-variance EWMA state (preserved across missing observations)
    ewma_z: float = 0.0
    ewma_v: float = 0.0
    ewma_initialized: bool = False

    # Pattern-rule state
    pos_run: int = 0
    neg_run: int = 0
    zone_b_sides: Deque[int] = field(default_factory=lambda: deque(maxlen=2))
    zone_c_sides: Deque[int] = field(default_factory=lambda: deque(maxlen=4))

    # Monotonic audit counters
    trade_idx: int = 0
    last_trade_date: Optional[date] = None
    missing_obs_count: int = 0

    @classmethod
    def create(
        cls,
        ticker: str,
        benchmark_ticker: str = "^GSPC",
        profile: SPCCalibrationProfile = MC_V1_1_NORMAL_IID,
    ) -> "SPCState":
        return cls(
            ticker=ticker.strip().upper(),
            benchmark_ticker=benchmark_ticker.strip().upper(),
            param_hash=profile.param_hash,
            beta_window=profile.beta_window,
            residual_window=profile.residual_window,
            return_buffer=deque(maxlen=profile.beta_window),
            log_vol_buffer=deque(maxlen=profile.beta_window),
            mr_buffer=deque(maxlen=profile.residual_window - 1),
            zone_b_sides=deque(maxlen=2),
            zone_c_sides=deque(maxlen=4),
        )

    def copy(self) -> "SPCState":
        return SPCState.from_dict(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "benchmark_ticker": self.benchmark_ticker,
            "param_hash": self.param_hash,
            "beta_window": self.beta_window,
            "residual_window": self.residual_window,
            "prev_stock_adj_close": self.prev_stock_adj_close,
            "prev_benchmark_adj_close": self.prev_benchmark_adj_close,
            "prev_residual": self.prev_residual,
            "return_buffer": [list(pair) for pair in self.return_buffer],
            "log_vol_buffer": list(self.log_vol_buffer),
            "mr_buffer": list(self.mr_buffer),
            "ewma_z": self.ewma_z,
            "ewma_v": self.ewma_v,
            "ewma_initialized": self.ewma_initialized,
            "pos_run": self.pos_run,
            "neg_run": self.neg_run,
            "zone_b_sides": list(self.zone_b_sides),
            "zone_c_sides": list(self.zone_c_sides),
            "trade_idx": self.trade_idx,
            "last_trade_date": self.last_trade_date.isoformat() if self.last_trade_date else None,
            "missing_obs_count": self.missing_obs_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SPCState":
        bw = int(data["beta_window"])
        rw = int(data["residual_window"])
        last_dt = date.fromisoformat(data["last_trade_date"]) if data.get("last_trade_date") else None
        return cls(
            ticker=str(data["ticker"]),
            benchmark_ticker=str(data["benchmark_ticker"]),
            param_hash=str(data["param_hash"]),
            beta_window=bw,
            residual_window=rw,
            prev_stock_adj_close=data.get("prev_stock_adj_close"),
            prev_benchmark_adj_close=data.get("prev_benchmark_adj_close"),
            prev_residual=data.get("prev_residual"),
            return_buffer=deque([(float(a), float(b)) for a, b in data.get("return_buffer", [])], maxlen=bw),
            log_vol_buffer=deque([float(v) for v in data.get("log_vol_buffer", [])], maxlen=bw),
            mr_buffer=deque([float(m) for m in data.get("mr_buffer", [])], maxlen=rw - 1),
            ewma_z=float(data.get("ewma_z", 0.0)),
            ewma_v=float(data.get("ewma_v", 0.0)),
            ewma_initialized=bool(data.get("ewma_initialized", False)),
            pos_run=int(data.get("pos_run", 0)),
            neg_run=int(data.get("neg_run", 0)),
            zone_b_sides=deque([int(s) for s in data.get("zone_b_sides", [])], maxlen=2),
            zone_c_sides=deque([int(s) for s in data.get("zone_c_sides", [])], maxlen=4),
            trade_idx=int(data.get("trade_idx", 0)),
            last_trade_date=last_dt,
            missing_obs_count=int(data.get("missing_obs_count", 0)),
        )


@dataclass(frozen=True)
class MRViolation:
    breach_date: date
    moving_range: float
    mr_ucl: float
    mr_sigma: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "breach_date": self.breach_date.isoformat(),
            "moving_range": self.moving_range,
            "mr_ucl": self.mr_ucl,
            "mr_sigma": self.mr_sigma,
        }


@dataclass(frozen=True)
class DailyAlert:
    event_id: str
    trade_idx: int
    ticker: str
    breach_date: date
    param_hash: str
    direction: str                     # "POSITIVE" | "NEGATIVE"
    residual: float
    residual_sigma: float
    sigma_mr: float
    moving_range: Optional[float]
    mr_ucl: Optional[float]
    ewma_val: float
    ewma_ucl: float
    volume_zscore: Optional[float]
    triggered_rules: Tuple[str, ...]
    is_primary_surveillance: bool
    severity: str                      # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["breach_date"] = self.breach_date.isoformat()
        d["triggered_rules"] = list(self.triggered_rules)
        return d


@dataclass(frozen=True)
class ShockEpisode:
    episode_id: str
    ticker: str
    param_hash: str
    first_detection_date: date
    last_detection_date: date
    peak_date: date
    rag_anchor_date: date
    duration_trading_days: int
    event_count: int
    direction: str                     # "POSITIVE" | "NEGATIVE"
    max_residual_magnitude: float
    signed_peak_residual: float
    max_standardized_severity: float
    max_volume_zscore: Optional[float]
    severity: str
    triggering_rules: Tuple[str, ...]
    mr_violations: Tuple[MRViolation, ...]
    member_events: Tuple[DailyAlert, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "ticker": self.ticker,
            "param_hash": self.param_hash,
            "first_detection_date": self.first_detection_date.isoformat(),
            "last_detection_date": self.last_detection_date.isoformat(),
            "peak_date": self.peak_date.isoformat(),
            "rag_anchor_date": self.rag_anchor_date.isoformat(),
            "duration_trading_days": self.duration_trading_days,
            "event_count": self.event_count,
            "direction": self.direction,
            "max_residual_magnitude": self.max_residual_magnitude,
            "signed_peak_residual": self.signed_peak_residual,
            "max_standardized_severity": self.max_standardized_severity,
            "max_volume_zscore": self.max_volume_zscore,
            "severity": self.severity,
            "triggering_rules": list(self.triggering_rules),
            "mr_violations": [m.to_dict() for m in self.mr_violations],
            "member_event_ids": [e.event_id for e in self.member_events],
            "member_events": [e.to_dict() for e in self.member_events],
        }


@dataclass
class SPCResult:
    """Complete structured output from an SPCEngine run."""

    ticker: str
    benchmark_ticker: str
    profile_metadata: Dict[str, Any]
    metrics_df: pd.DataFrame
    alerts: List[DailyAlert]
    episodes: List[ShockEpisode]
    terminal_state: SPCState