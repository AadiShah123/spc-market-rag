from __future__ import annotations

import hashlib
from datetime import date
from typing import List, Optional, Sequence

from app.spc.config import MC_V1_1_NORMAL_IID
from app.spc.schemas import DailyAlert, MRViolation, ShockEpisode

SEVERITY_RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def _make_episode_id(ticker: str, first_date: date, param_hash: str) -> str:
    raw = f"EP|{ticker.upper()}|{first_date.isoformat()}|{param_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _finalize_episode(members: List[DailyAlert]) -> ShockEpisode:
    first_ev = members[0]
    last_ev = members[-1]
    peak_ev = max(members, key=lambda m: abs(m.residual_sigma))

    all_rules = tuple(sorted({r for m in members for r in m.triggered_rules}))
    has_shock = "RULE_1_SHOCK" in all_rules
    rag_anchor = peak_ev.breach_date if has_shock else first_ev.breach_date

    vol_vals = [m.volume_zscore for m in members if m.volume_zscore is not None]
    max_vol = max(vol_vals) if vol_vals else None
    top_sev = max(members, key=lambda m: SEVERITY_RANK.get(m.severity, 0)).severity

    mr_violations = tuple(
        MRViolation(
            breach_date=m.breach_date,
            moving_range=m.moving_range,
            mr_ucl=m.mr_ucl,
            mr_sigma=m.moving_range / m.sigma_mr,
        )
        for m in members
        if "MR_VOL_BREAK" in m.triggered_rules
        and m.moving_range is not None
        and m.mr_ucl is not None
        and m.sigma_mr > 0
    )

    return ShockEpisode(
        episode_id=_make_episode_id(first_ev.ticker, first_ev.breach_date, first_ev.param_hash),
        ticker=first_ev.ticker,
        param_hash=first_ev.param_hash,
        first_detection_date=first_ev.breach_date,
        last_detection_date=last_ev.breach_date,
        peak_date=peak_ev.breach_date,
        rag_anchor_date=rag_anchor,
        duration_trading_days=int(last_ev.trade_idx - first_ev.trade_idx + 1),
        event_count=len(members),
        direction="POSITIVE" if peak_ev.residual >= 0.0 else "NEGATIVE",
        max_residual_magnitude=max(abs(m.residual) for m in members),
        signed_peak_residual=float(peak_ev.residual),
        max_standardized_severity=max(abs(m.residual_sigma) for m in members),
        max_volume_zscore=float(max_vol) if max_vol is not None else None,
        severity=top_sev,
        triggering_rules=all_rules,
        mr_violations=mr_violations,
        member_events=tuple(members),
    )


def group_shock_episodes(
    alerts: Sequence[DailyAlert],
    max_gap_days: int = MC_V1_1_NORMAL_IID.episode_max_gap_days,
) -> List[ShockEpisode]:
    """
    Deterministically group overlapping daily alerts into ShockEpisodes while
    preserving every underlying DailyAlert and MRViolation.

    Rules:
      1. Alerts separated by <= max_gap_days (default 2 trading days) merge.
      2. A new RULE_1_SHOCK with opposite sign to the open episode's primary shock
         closes the prior episode and opens a new one.
      3. Standalone settling MR_VOL_BREAK alerts within max_gap_days attach to
         the parent episode rather than spawning a duplicate episode.
    """
    if max_gap_days < 0:
        raise ValueError("max_gap_days must be non-negative.")
    if not alerts:
        return []

    ordered = sorted(alerts, key=lambda a: (a.trade_idx, a.breach_date))
    episodes: List[ShockEpisode] = []
    current: List[DailyAlert] = []
    current_shock_dir: Optional[str] = None

    for ev in ordered:
        ev_is_shock = "RULE_1_SHOCK" in ev.triggered_rules
        ev_dir = ev.direction

        if not current:
            current = [ev]
            current_shock_dir = ev_dir if ev_is_shock else None
            continue

        gap = int(ev.trade_idx - current[-1].trade_idx)
        opposite_primary_shock = (
            ev_is_shock and current_shock_dir is not None and ev_dir != current_shock_dir
        )

        if gap <= max_gap_days and not opposite_primary_shock:
            current.append(ev)
            if ev_is_shock and current_shock_dir is None:
                current_shock_dir = ev_dir
        else:
            episodes.append(_finalize_episode(current))
            current = [ev]
            current_shock_dir = ev_dir if ev_is_shock else None

    if current:
        episodes.append(_finalize_episode(current))

    return episodes