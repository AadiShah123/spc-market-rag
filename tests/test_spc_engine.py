from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.spc.config import MC_V1_1_NORMAL_IID
from app.spc.engine import SPCEngine
from app.spc.episodes import group_shock_episodes
from app.spc.schemas import DailyAlert, SPCState


def _make_dates(n: int, start: date = date(2024, 1, 1)) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def _make_synthetic_price_df(
    n: int = 200,
    seed: int = 123,
    true_beta: float = 1.5,
    sigma_m: float = 0.01,
    sigma_e: float = 0.015,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rm = rng.normal(0.0, sigma_m, size=n - 1)
    eps = rng.normal(0.0, sigma_e, size=n - 1)
    rs = true_beta * rm + eps

    bench_p = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(rm)]))
    stock_p = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(rs)]))
    vol = rng.integers(1_000_000, 2_000_000, size=n)

    return pd.DataFrame(
        {
            "trade_date": _make_dates(n),
            "stock_adj_close": stock_p,
            "benchmark_adj_close": bench_p,
            "volume": vol,
        }
    )


# 1. Known numerical examples for returns, beta, and residuals
def test_known_numerical_returns_beta_and_residuals() -> None:
    # Construct exact relationship r_s = 2.0 * r_m for first 60 returns, then test day 61
    n = 62
    rm = np.array([0.01 if i % 2 == 0 else -0.005 for i in range(n - 1)], dtype=np.float64)
    rs = 2.0 * rm.copy()
    rs[-1] = 2.0 * rm[-1] + 0.03  # Inject exact +0.03 idiosyncratic residual on last day

    bench_p = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(rm)]))
    stock_p = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(rs)]))
    df = pd.DataFrame(
        {
            "trade_date": _make_dates(n),
            "stock_adj_close": stock_p,
            "benchmark_adj_close": bench_p,
            "volume": np.full(n, 1_000_000),
        }
    )

    res = SPCEngine(MC_V1_1_NORMAL_IID).run_batch(df, ticker="TEST")
    last = res.metrics_df.iloc[-1]

    assert np.isclose(last["stock_log_return"], rs[-1], atol=1e-12)
    assert np.isclose(last["benchmark_log_return"], rm[-1], atol=1e-12)
    assert np.isclose(last["rolling_beta"], 2.0, atol=1e-10)
    assert np.isclose(last["residual"], 0.03, atol=1e-10)


# 2. Strictly lagged rolling calculations (zero look-ahead bias)
def test_strictly_lagged_causality_no_lookahead() -> None:
    df_base = _make_synthetic_price_df(n=180, seed=7)
    df_mutated = df_base.copy()
    # Inject a massive 10x price and volume shock on the final day
    df_mutated.loc[df_mutated.index[-1], "stock_adj_close"] *= 3.0
    df_mutated.loc[df_mutated.index[-1], "volume"] *= 500

    engine = SPCEngine(MC_V1_1_NORMAL_IID)
    r_base = engine.run_batch(df_base, ticker="CAUSAL").metrics_df.iloc[-1]
    r_mut = engine.run_batch(df_mutated, ticker="CAUSAL").metrics_df.iloc[-1]

    # Today's shock MUST NOT alter today's beta, sigma_mr, I-UCL, or MR-UCL
    assert np.isclose(r_base["rolling_beta"], r_mut["rolling_beta"], atol=1e-12)
    assert np.isclose(r_base["sigma_mr"], r_mut["sigma_mr"], atol=1e-12)
    assert np.isclose(r_base["i_ucl"], r_mut["i_ucl"], atol=1e-12)
    assert np.isclose(r_base["mr_ucl"], r_mut["mr_ucl"], atol=1e-12)
    # Today's raw residual & raw MR MUST reflect the shock untouched
    assert abs(r_mut["residual"]) > abs(r_base["residual"]) + 0.5
    assert r_mut["moving_range"] > r_base["moving_range"] + 0.5
    assert "RULE_1_SHOCK" in r_mut["triggered_rules"]
    assert "VOL_BREAKOUT" in r_mut["triggered_rules"]
    assert r_mut["severity"] == "CRITICAL"


# 3. I-MR control limits & Winsor_MR_95 verification
def test_imr_winsorized_limits_exact_match() -> None:
    rng = np.random.default_rng(99)
    e = rng.normal(0.0, 0.02, size=65)
    e[30] += 0.25  # Extreme shock inside the 60-day baseline window

    df = pd.DataFrame({"trade_date": _make_dates(65), "residual": e})
    res = SPCEngine(MC_V1_1_NORMAL_IID).run_batch(df, ticker="IMR")
    row = res.metrics_df.iloc[60]  # First monitored day: baseline uses e[0:60] -> 59 MRs

    mr_hist = np.abs(np.diff(e[:60]))
    cap = np.percentile(mr_hist, 95.0, method="linear")
    expected_sigma = float(np.mean(np.minimum(mr_hist, cap)) / MC_V1_1_NORMAL_IID.d2_cal)

    assert np.isclose(row["sigma_mr"], expected_sigma, atol=1e-12)
    assert np.isclose(row["i_ucl"], MC_V1_1_NORMAL_IID.k_i_cal * expected_sigma, atol=1e-12)
    assert np.isclose(row["mr_ucl"], MC_V1_1_NORMAL_IID.k_mr_cal * expected_sigma, atol=1e-12)
    # Raw MR on day 30 and day 31 must stay un-Winsorized
    assert np.isclose(res.metrics_df.iloc[30]["moving_range"], abs(e[30] - e[29]), atol=1e-12)


# 4. Recursive-variance EWMA exact hand-verified recurrence
def test_ewma_recursive_variance_exact_recurrence() -> None:
    # Alternating +/- 0.01 residuals give constant MR = 0.02 across all 59 warmup MRs
    e_warm = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(60)], dtype=np.float64)
    e_test = np.array([0.02, -0.01, 0.03], dtype=np.float64)
    df = pd.DataFrame({"trade_date": _make_dates(63), "residual": np.concatenate([e_warm, e_test])})

    p = MC_V1_1_NORMAL_IID
    res = SPCEngine(p).run_batch(df, ticker="EWMA_T").metrics_df

    z_prev, v_prev = 0.0, 0.0
    for idx in range(60, 63):
        sig_t = float(res.iloc[idx]["sigma_mr"])
        e_t = float(res.iloc[idx]["residual"])
        z_exp = p.ewma_lambda * e_t + (1.0 - p.ewma_lambda) * z_prev
        v_exp = (p.ewma_lambda ** 2) * (sig_t ** 2) + ((1.0 - p.ewma_lambda) ** 2) * v_prev
        ucl_exp = p.ewma_l_cal * np.sqrt(v_exp)

        assert np.isclose(res.iloc[idx]["ewma_val"], z_exp, atol=1e-12)
        assert np.isclose(res.iloc[idx]["ewma_var"], v_exp, atol=1e-15)
        assert np.isclose(res.iloc[idx]["ewma_ucl"], ucl_exp, atol=1e-12)
        z_prev, v_prev = z_exp, v_exp


# 5. Missing-data handling preserves accumulated EWMA state without silent reset
def test_missing_observation_preserves_ewma_state() -> None:
    e_warm = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(60)], dtype=np.float64)
    # 3 positive days build up positive EWMA, then NaN missing day, then another positive day
    e_tail = np.array([0.015, 0.015, 0.015, np.nan, 0.015], dtype=np.float64)
    df = pd.DataFrame({"trade_date": _make_dates(65), "residual": np.concatenate([e_warm, e_tail])})

    p = MC_V1_1_NORMAL_IID
    out = SPCEngine(p).run_batch(df, ticker="GAP")
    mdf = out.metrics_df

    z_before_gap = float(mdf.iloc[62]["ewma_val"])
    v_before_gap = float(mdf.iloc[62]["ewma_var"])
    assert z_before_gap > 0.0
    assert v_before_gap > 0.0

    # Missing day itself emits NaN and triggers no alert
    assert bool(mdf.iloc[63]["is_missing"]) is True
    assert pd.isna(mdf.iloc[63]["ewma_val"])
    assert bool(mdf.iloc[63]["is_anomaly"]) is False
    assert out.terminal_state.missing_obs_count == 1

    # Next valid day MUST resume from preserved (z_before_gap, v_before_gap), NOT zero!
    sig_after = float(mdf.iloc[64]["sigma_mr"])
    expected_z_after = p.ewma_lambda * 0.015 + (1.0 - p.ewma_lambda) * z_before_gap
    expected_v_after = (p.ewma_lambda ** 2) * (sig_after ** 2) + ((1.0 - p.ewma_lambda) ** 2) * v_before_gap

    assert np.isclose(mdf.iloc[64]["ewma_val"], expected_z_after, atol=1e-12)
    assert np.isclose(mdf.iloc[64]["ewma_var"], expected_v_after, atol=1e-15)
    # MR immediately after a missing residual must be NaN (no fabricated 2-day jump)
    assert pd.isna(mdf.iloc[64]["moving_range"])


# 6. Incremental daily processing vs. full batch processing + state serialization
def test_incremental_matches_batch_bit_for_bit() -> None:
    df = _make_synthetic_price_df(n=210, seed=42)
    # Inject a missing price day in the second half to test gap handling incrementally too
    df.loc[165, "stock_adj_close"] = np.nan

    engine = SPCEngine(MC_V1_1_NORMAL_IID)
    batch_res = engine.run_batch(df, ticker="NVDA", benchmark_ticker="^GSPC")

    # Split at day 150, serialize terminal state to dict, reload, then process remaining days 1-by-1
    part1 = engine.run_batch(df.iloc[:150], ticker="NVDA", benchmark_ticker="^GSPC")
    saved_dict = part1.terminal_state.to_dict()
    restored_state = SPCState.from_dict(saved_dict)

    inc_rows = list(part1.metrics_df.to_dict(orient="records"))
    inc_alerts = list(part1.alerts)
    for row in df.iloc[150:].to_dict(orient="records"):
        m_row, alert, restored_state = engine.step(row, restored_state, mode="prices")
        inc_rows.append(m_row)
        if alert is not None:
            inc_alerts.append(alert)

    inc_df = pd.DataFrame(inc_rows)
    numeric_cols = ["rolling_beta", "residual", "sigma_mr", "i_ucl", "mr_ucl", "ewma_val", "ewma_ucl", "volume_zscore"]
    for col in numeric_cols:
        np.testing.assert_allclose(
            batch_res.metrics_df[col].to_numpy(dtype=np.float64),
            inc_df[col].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    assert [a.to_dict() for a in batch_res.alerts] == [a.to_dict() for a in inc_alerts]
    assert batch_res.terminal_state.to_dict() == restored_state.to_dict()


# 7. Pattern-rule boundary conditions (Nelson R2=9, Nelson R5=2.0s, Nelson R6 toggle)
def test_pattern_rule_boundaries() -> None:
    # Constant warmup MR = 0.02 -> sigma_mr = 0.02 / d2_cal (~0.018145)
    e_warm = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(60)], dtype=np.float64)
    sig_const = 0.02 / MC_V1_1_NORMAL_IID.d2_cal

    # Nelson Rule 2: 8 positive days must NOT fire; 9th positive day MUST fire
    e_run = np.concatenate([e_warm, np.full(9, 0.001)])
    mdf_run = SPCEngine(MC_V1_1_NORMAL_IID).run_batch(
        pd.DataFrame({"trade_date": _make_dates(len(e_run)), "residual": e_run}), ticker="RUN9"
    ).metrics_df
    assert "NELSON_R2_RUN9" not in mdf_run.iloc[67]["triggered_rules"]  # 8th day
    assert "NELSON_R2_RUN9" in mdf_run.iloc[68]["triggered_rules"]      # 9th day

    # Nelson Rule 5 (2 of 3 beyond 2.0 * sigma_mr same side):
    # Day 60: +2.05s, Day 61: -2.05s (opposite side -> NO), Day 62: +2.05s (2 of 3 positive -> YES)
    e_r5 = np.concatenate([e_warm, [2.05 * sig_const, -2.05 * sig_const, 2.05 * sig_const]])
    mdf_r5 = SPCEngine(MC_V1_1_NORMAL_IID).run_batch(
        pd.DataFrame({"trade_date": _make_dates(len(e_r5)), "residual": e_r5}), ticker="R5"
    ).metrics_df
    assert "NELSON_R5_WECO_R2" not in mdf_r5.iloc[61]["triggered_rules"]
    assert "NELSON_R5_WECO_R2" in mdf_r5.iloc[62]["triggered_rules"]

    # Nelson Rule 6 disabled by default; fires when explicitly enabled on 4-of-5 > 1.0s
    e_r6 = np.concatenate([e_warm, [1.1 * sig_const, 1.1 * sig_const, 0.2 * sig_const, 1.1 * sig_const, 1.1 * sig_const]])
    df_r6 = pd.DataFrame({"trade_date": _make_dates(len(e_r6)), "residual": e_r6})
    mdf_default = SPCEngine(MC_V1_1_NORMAL_IID).run_batch(df_r6, ticker="R6_OFF").metrics_df
    assert "NELSON_R6_WECO_R3" not in mdf_default.iloc[-1]["triggered_rules"]

    prof_r6 = replace(MC_V1_1_NORMAL_IID, nelson_r6_enabled=True)
    mdf_enabled = SPCEngine(prof_r6).run_batch(df_r6, ticker="R6_ON").metrics_df
    assert "NELSON_R6_WECO_R3" in mdf_enabled.iloc[-1]["triggered_rules"]


# 8. Shock-episode grouping (2-day gap, 3-day split, opposite-shock split, MR retention)
def test_shock_episode_grouping_rules() -> None:
    def _alert(idx: int, day_offset: int, residual: float, rules: tuple[str, ...], sev: str) -> DailyAlert:
        return DailyAlert(
            event_id=f"ev_{idx}",
            trade_idx=idx,
            ticker="NVDA",
            breach_date=date(2025, 1, 1) + timedelta(days=day_offset),
            param_hash=MC_V1_1_NORMAL_IID.param_hash,
            direction="POSITIVE" if residual >= 0 else "NEGATIVE",
            residual=residual,
            residual_sigma=residual / 0.01,
            sigma_mr=0.01,
            moving_range=0.05 if "MR_VOL_BREAK" in rules else 0.01,
            mr_ucl=0.044,
            ewma_val=residual * 0.2,
            ewma_ucl=0.01,
            volume_zscore=3.0 if "VOL_BREAKOUT" in rules else 0.5,
            triggered_rules=rules,
            is_primary_surveillance=("RULE_1_SHOCK" in rules or "EWMA_DRIFT" in rules),
            severity=sev,
        )

    alerts = [
        # Episode 1: Day 10 +5s shock, Day 11 settling MR break (gap=1), Day 13 EWMA echo (gap=2) -> ALL MERGE
        _alert(10, 10, +0.05, ("RULE_1_SHOCK", "VOL_BREAKOUT"), "CRITICAL"),
        _alert(11, 11, -0.005, ("MR_VOL_BREAK",), "LOW"),
        _alert(13, 13, +0.01, ("EWMA_DRIFT",), "MEDIUM"),
        # Episode 2: Day 14 opposite-sign RULE_1_SHOCK (gap=1, opposite sign) -> MUST SPLIT!
        _alert(14, 14, -0.06, ("RULE_1_SHOCK",), "HIGH"),
        # Episode 3: Day 17 (gap=3 > 2) -> MUST SPLIT!
        _alert(17, 17, -0.04, ("RULE_1_SHOCK",), "HIGH"),
    ]

    episodes = group_shock_episodes(alerts, max_gap_days=2)
    assert len(episodes) == 3

    ep1, ep2, ep3 = episodes
    assert ep1.event_count == 3
    assert ep1.first_detection_date == date(2025, 1, 11)
    assert ep1.last_detection_date == date(2025, 1, 14)
    assert ep1.peak_date == date(2025, 1, 11)
    assert ep1.severity == "CRITICAL"
    assert len(ep1.mr_violations) == 1
    assert [e.event_id for e in ep1.member_events] == ["ev_10", "ev_11", "ev_13"]

    assert ep2.event_count == 1
    assert ep2.direction == "NEGATIVE"
    assert ep3.event_count == 1


# 9. Reproducibility & Checkpoint 3A OOS Gaussian Regression Check
def test_replay_reproducibility_and_oos_regression() -> None:
    engine = SPCEngine(MC_V1_1_NORMAL_IID)
    df = _make_synthetic_price_df(n=250, seed=555)

    r1 = engine.run_batch(df, ticker="REPRO")
    r2 = engine.run_batch(df, ticker="REPRO")
    assert [a.to_dict() for a in r1.alerts] == [a.to_dict() for a in r2.alerts]
    assert [e.to_dict() for e in r1.episodes] == [e.to_dict() for e in r2.episodes]

    # Quick OOS Gaussian regression (120 independent paths x 60 eval days = 7,200 daily tests)
    # Benchmark from Checkpoint 3A: I-Chart ~0.27%, Primary ~1.01%
    n_paths = 120
    eval_days = 60
    total_days = 1 + 60 + 60 + eval_days  # 1 price anchor + 60 beta + 60 residual + 60 eval
    i_hits, prim_hits, total_eval = 0, 0, 0
    for i in range(n_paths):
        p_df = _make_synthetic_price_df(n=total_days, seed=10_000 + i, true_beta=1.2, sigma_m=0.01, sigma_e=0.015)
        out = engine.run_batch(p_df, ticker=f"SIM_{i}")
        monitored = out.metrics_df[out.metrics_df["sigma_mr"].notna()]
        assert len(monitored) == eval_days
        i_hits += int(monitored["triggered_rules"].apply(lambda r: "RULE_1_SHOCK" in r).sum())
        prim_hits += int(monitored["is_primary_surveillance"].sum())
        total_eval += len(monitored)

    i_rate = 100.0 * i_hits / total_eval
    prim_rate = 100.0 * prim_hits / total_eval
    # Generous finite-sample sanity bands centered on Checkpoint 3A OOS (0.27% and 1.01%)
    assert 0.05 <= i_rate <= 0.70, f"Unexpected I-Chart OOS regression rate: {i_rate:.3f}%"
    assert 0.50 <= prim_rate <= 1.80, f"Unexpected Primary OOS regression rate: {prim_rate:.3f}%"