from __future__ import annotations

import hashlib
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.spc.config import MC_V1_1_NORMAL_IID, SPCCalibrationProfile
from app.spc.episodes import group_shock_episodes
from app.spc.schemas import DailyAlert, SPCResult, SPCState


def make_event_id(ticker: str, breach_date: date, param_hash: str) -> str:
    raw = f"{ticker.upper()}|{breach_date.isoformat()}|{param_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    fval = float(val)
    return fval if np.isfinite(fval) else None


def _compute_lagged_ols_beta(return_buffer: List[Tuple[float, float]]) -> Optional[float]:
    arr = np.asarray(return_buffer, dtype=np.float64)
    rs = arr[:, 0]
    rm = arr[:, 1]
    rs_c = rs - rs.mean()
    rm_c = rm - rm.mean()
    denom = float(np.sum(rm_c * rm_c))
    if denom <= 1e-18:
        return None
    return float(np.sum(rs_c * rm_c) / denom)


def _compute_lagged_volume_zscore(log_vol_buffer: List[float], current_log_vol: float) -> Optional[float]:
    arr = np.asarray(log_vol_buffer, dtype=np.float64)
    std = float(np.std(arr, ddof=1))
    if std <= 1e-18:
        return None
    return float((current_log_vol - float(np.mean(arr))) / std)


def _estimate_baseline_sigma(mr_buffer: List[float], profile: SPCCalibrationProfile) -> float:
    mr_arr = np.asarray(mr_buffer, dtype=np.float64)
    if profile.estimator_kind == "median":
        raw_stat = float(np.median(mr_arr))
    elif profile.estimator_kind == "winsor_mean":
        if profile.winsor_percentile >= 100.0:
            raw_stat = float(np.mean(mr_arr))
        else:
            cap = float(np.percentile(mr_arr, profile.winsor_percentile, method=profile.percentile_method))
            raw_stat = float(np.mean(np.minimum(mr_arr, cap)))
    else:
        raise ValueError(f"Unsupported estimator_kind: {profile.estimator_kind}")
    return max(raw_stat / profile.d2_cal, 1e-12)


class SPCEngine:
    """
    Standalone, strictly causal Market-Adjusted SPC Engine (mc_v1_1_normal_iid).
    Accepts either:
      - Raw price DataFrames: [trade_date, stock_adj_close, benchmark_adj_close, volume]
      - Pre-computed residual DataFrames: [trade_date, residual] (+ optional volume_zscore)

    Guarantees:
      1. Zero look-ahead bias (today's observation never enters its own beta, volume, or sigma baseline).
      2. Raw observations and individual rule alerts are preserved untouched.
      3. Missing observations pause monitoring without resetting accumulated EWMA state.
      4. Single-day incremental updates (step) match full batch runs bit-for-bit.
    """

    def __init__(self, profile: SPCCalibrationProfile = MC_V1_1_NORMAL_IID) -> None:
        profile.validate()
        self.profile = profile
        self._primary_rules = {"RULE_1_SHOCK", "EWMA_DRIFT", "NELSON_R2_RUN9", "NELSON_R5_WECO_R2"}
        if profile.nelson_r6_enabled:
            self._primary_rules.add("NELSON_R6_WECO_R3")

    def _classify_severity(self, rules: List[str]) -> Tuple[bool, bool, str]:
        rule_set = set(rules)
        is_primary = bool(rule_set & self._primary_rules)
        has_mr = "MR_VOL_BREAK" in rule_set
        has_vol = "VOL_BREAKOUT" in rule_set
        is_any_anomaly = is_primary or has_mr

        if has_vol and is_primary:
            return is_primary, is_any_anomaly, "CRITICAL"
        if "RULE_1_SHOCK" in rule_set:
            return is_primary, is_any_anomaly, "HIGH"
        if is_primary:
            return is_primary, is_any_anomaly, "MEDIUM"
        if has_mr:
            return is_primary, is_any_anomaly, "LOW"
        return False, False, "NONE"

    def step(
        self,
        row: Dict[str, Any],
        state: SPCState,
        mode: str = "prices",
    ) -> Tuple[Dict[str, Any], Optional[DailyAlert], SPCState]:
        """
        Process a single chronological trading day causally and mutate/return state.
        mode: "prices" (computes returns, beta, residuals, vol_z) or "residuals" (uses precomputed residual).
        """
        p = self.profile
        if state.param_hash != p.param_hash:
            raise ValueError(
                f"State param_hash ({state.param_hash}) does not match engine profile ({p.param_hash})."
            )

        trade_dt = pd.Timestamp(row["trade_date"]).date()
        if state.last_trade_date is not None and trade_dt <= state.last_trade_date:
            raise ValueError(
                f"Non-monotonic trade_date {trade_dt} received after {state.last_trade_date}."
            )

        current_idx = state.trade_idx
        state.trade_idx += 1
        state.last_trade_date = trade_dt

        stock_ret: Optional[float] = None
        bench_ret: Optional[float] = None
        beta_t: Optional[float] = None
        residual_t: Optional[float] = None
        vol_z_t: Optional[float] = None
        is_missing = False

        if mode == "prices":
            p_s = _to_finite_float(row.get("stock_adj_close"))
            p_m = _to_finite_float(row.get("benchmark_adj_close"))
            vol = _to_finite_float(row.get("volume"))

            if p_s is None or p_s <= 0.0 or p_m is None or p_m <= 0.0:
                # Missing price observation: freeze EWMA state, do NOT fabricate multi-day returns/MRs
                is_missing = True
                state.missing_obs_count += 1
                state.prev_stock_adj_close = None
                state.prev_benchmark_adj_close = None
                state.prev_residual = None
                state.pos_run = 0
                state.neg_run = 0
                state.zone_b_sides.clear()
                state.zone_c_sides.clear()
            else:
                if state.prev_stock_adj_close is not None and state.prev_benchmark_adj_close is not None:
                    stock_ret = float(np.log(p_s / state.prev_stock_adj_close))
                    bench_ret = float(np.log(p_m / state.prev_benchmark_adj_close))

                    if len(state.return_buffer) == p.beta_window:
                        beta_t = _compute_lagged_ols_beta(list(state.return_buffer))
                        if beta_t is not None:
                            residual_t = float(stock_ret - beta_t * bench_ret)

                    log_vol = float(np.log(vol + 1.0)) if (vol is not None and vol >= 0.0) else None
                    if log_vol is not None and len(state.log_vol_buffer) == p.beta_window:
                        vol_z_t = _compute_lagged_volume_zscore(list(state.log_vol_buffer), log_vol)

                    # Strictly causal buffer updates AFTER day-t estimation
                    state.return_buffer.append((stock_ret, bench_ret))
                    if log_vol is not None:
                        state.log_vol_buffer.append(log_vol)
                else:
                    # Day 0 or first valid day after a missing-price gap: anchor price without fake jump
                    state.prev_residual = None

                state.prev_stock_adj_close = p_s
                state.prev_benchmark_adj_close = p_m

        elif mode == "residuals":
            stock_ret = _to_finite_float(row.get("stock_log_return"))
            bench_ret = _to_finite_float(row.get("benchmark_log_return"))
            beta_t = _to_finite_float(row.get("rolling_beta"))
            residual_t = _to_finite_float(row.get("residual"))
            vol_z_t = _to_finite_float(row.get("volume_zscore"))

            if residual_t is None:
                is_missing = True
                state.missing_obs_count += 1
                state.prev_residual = None
                state.pos_run = 0
                state.neg_run = 0
                state.zone_b_sides.clear()
                state.zone_c_sides.clear()
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        # --- Statistical Control & Pattern Rules ---
        mr_t: Optional[float] = None
        sigma_mr_t: Optional[float] = None
        i_ucl_t: Optional[float] = None
        i_lcl_t: Optional[float] = None
        mr_ucl_t: Optional[float] = None
        res_sig_t: Optional[float] = None
        ewma_val_t: Optional[float] = None
        ewma_var_t: Optional[float] = None
        ewma_ucl_t: Optional[float] = None
        ewma_lcl_t: Optional[float] = None

        rules: List[str] = []
        is_primary = False
        is_anomaly = False
        severity = "NONE"
        alert: Optional[DailyAlert] = None

        if residual_t is not None:
            if state.prev_residual is not None:
                mr_t = abs(residual_t - state.prev_residual)

            # Monitoring activates once exactly (residual_window - 1) = 59 historical MRs exist
            if len(state.mr_buffer) == p.residual_window - 1:
                sigma_mr_t = _estimate_baseline_sigma(list(state.mr_buffer), p)
                i_ucl_t = p.k_i_cal * sigma_mr_t
                i_lcl_t = -i_ucl_t
                mr_ucl_t = p.k_mr_cal * sigma_mr_t
                res_sig_t = residual_t / sigma_mr_t

                # Recursive-variance EWMA: Z_t and V_t carry forward cleanly across any earlier gaps
                lam = p.ewma_lambda
                one_m = 1.0 - lam
                z_curr = lam * residual_t + one_m * state.ewma_z
                v_curr = (lam * lam) * (sigma_mr_t * sigma_mr_t) + (one_m * one_m) * state.ewma_v
                ewma_lim = p.ewma_l_cal * float(np.sqrt(max(v_curr, 1e-24)))

                state.ewma_z = z_curr
                state.ewma_v = v_curr
                state.ewma_initialized = True

                ewma_val_t = z_curr
                ewma_var_t = v_curr
                ewma_ucl_t = ewma_lim
                ewma_lcl_t = -ewma_lim

                # 1. I-Chart sudden shock
                if abs(residual_t) > i_ucl_t:
                    rules.append("RULE_1_SHOCK")

                # 2. Recursive-variance EWMA drift
                if abs(z_curr) > ewma_lim:
                    rules.append("EWMA_DRIFT")

                # 3. Nelson Rule 2 (9+ consecutive strictly on one side of centerline CL = 0)
                if residual_t > 0.0:
                    state.pos_run += 1
                    state.neg_run = 0
                elif residual_t < 0.0:
                    state.neg_run += 1
                    state.pos_run = 0
                else:
                    state.pos_run = 0
                    state.neg_run = 0
                if state.pos_run >= p.nelson_r2_run_length or state.neg_run >= p.nelson_r2_run_length:
                    rules.append("NELSON_R2_RUN9")

                # 4. Nelson Rule 5 / WECO Rule 2 (2 of 3 beyond +/- 2.0 * sigma_mr on same side)
                zb_thresh = p.nelson_r5_sigma * sigma_mr_t
                side_b = 1 if residual_t > zb_thresh else (-1 if residual_t < -zb_thresh else 0)
                if len(state.zone_b_sides) == 2 and side_b != 0:
                    same_cnt = sum(1 for s in state.zone_b_sides if s == side_b) + 1
                    if same_cnt >= 2:
                        rules.append("NELSON_R5_WECO_R2")
                state.zone_b_sides.append(side_b)

                # 5. Optional Nelson Rule 6 / WECO Rule 3 (disabled by default in mc_v1_1_normal_iid)
                if p.nelson_r6_enabled:
                    zc_thresh = p.nelson_r6_sigma * sigma_mr_t
                    side_c = 1 if residual_t > zc_thresh else (-1 if residual_t < -zc_thresh else 0)
                    if len(state.zone_c_sides) == 4 and side_c != 0:
                        same_c = sum(1 for s in state.zone_c_sides if s == side_c) + 1
                        if same_c >= 4:
                            rules.append("NELSON_R6_WECO_R3")
                    state.zone_c_sides.append(side_c)

                # 6. Diagnostic MR-Chart volatility break
                if mr_t is not None and mr_t > mr_ucl_t:
                    rules.append("MR_VOL_BREAK")

                # 7. Institutional volume confirmation modifier
                if vol_z_t is not None and vol_z_t > p.vol_z_threshold:
                    rules.append("VOL_BREAKOUT")

                is_primary, is_anomaly, severity = self._classify_severity(rules)

                if is_anomaly:
                    alert = DailyAlert(
                        event_id=make_event_id(state.ticker, trade_dt, state.param_hash),
                        trade_idx=current_idx,
                        ticker=state.ticker,
                        breach_date=trade_dt,
                        param_hash=state.param_hash,
                        direction="POSITIVE" if residual_t >= 0.0 else "NEGATIVE",
                        residual=residual_t,
                        residual_sigma=res_sig_t,
                        sigma_mr=sigma_mr_t,
                        moving_range=mr_t,
                        mr_ucl=mr_ucl_t,
                        ewma_val=z_curr,
                        ewma_ucl=ewma_lim,
                        volume_zscore=vol_z_t,
                        triggered_rules=tuple(rules),
                        is_primary_surveillance=is_primary,
                        severity=severity,
                    )

            # Strictly causal update of raw MR history AFTER testing day t
            state.prev_residual = residual_t
            if mr_t is not None:
                state.mr_buffer.append(mr_t)

        metric_row = {
            "trade_idx": current_idx,
            "ticker": state.ticker,
            "benchmark_ticker": state.benchmark_ticker,
            "trade_date": trade_dt,
            "param_hash": state.param_hash,
            "is_missing": is_missing,
            "stock_log_return": stock_ret if stock_ret is not None else np.nan,
            "benchmark_log_return": bench_ret if bench_ret is not None else np.nan,
            "rolling_beta": beta_t if beta_t is not None else np.nan,
            "residual": residual_t if residual_t is not None else np.nan,
            "moving_range": mr_t if mr_t is not None else np.nan,
            "sigma_mr": sigma_mr_t if sigma_mr_t is not None else np.nan,
            "residual_sigma": res_sig_t if res_sig_t is not None else np.nan,
            "i_ucl": i_ucl_t if i_ucl_t is not None else np.nan,
            "i_lcl": i_lcl_t if i_lcl_t is not None else np.nan,
            "mr_ucl": mr_ucl_t if mr_ucl_t is not None else np.nan,
            "ewma_val": ewma_val_t if ewma_val_t is not None else np.nan,
            "ewma_var": ewma_var_t if ewma_var_t is not None else np.nan,
            "ewma_ucl": ewma_ucl_t if ewma_ucl_t is not None else np.nan,
            "ewma_lcl": ewma_lcl_t if ewma_lcl_t is not None else np.nan,
            "volume_zscore": vol_z_t if vol_z_t is not None else np.nan,
            "triggered_rules": rules,
            "is_primary_surveillance": is_primary,
            "is_anomaly": is_anomaly,
            "severity": severity,
        }
        return metric_row, alert, state

    def run_batch(
        self,
        df: pd.DataFrame,
        ticker: str,
        benchmark_ticker: str = "^GSPC",
        initial_state: Optional[SPCState] = None,
    ) -> SPCResult:
        """
        Process a DataFrame chronologically (either full history or incremental chunk).
        Automatically detects 'prices' vs 'residuals' input mode.
        """
        if df.empty:
            raise ValueError("Input DataFrame cannot be empty.")
        if "trade_date" not in df.columns:
            raise ValueError("Input DataFrame must contain a 'trade_date' column.")

        cols = set(df.columns)
        if {"stock_adj_close", "benchmark_adj_close"}.issubset(cols):
            mode = "prices"
        elif "residual" in cols:
            mode = "residuals"
        else:
            raise ValueError(
                "Input DataFrame must contain either ('stock_adj_close', 'benchmark_adj_close') or 'residual'."
            )

        ordered_df = df.sort_values("trade_date").reset_index(drop=True)
        state = initial_state.copy() if initial_state is not None else SPCState.create(
            ticker=ticker, benchmark_ticker=benchmark_ticker, profile=self.profile
        )

        metric_rows: List[Dict[str, Any]] = []
        alerts: List[DailyAlert] = []

        for row in ordered_df.to_dict(orient="records"):
            m_row, alert, state = self.step(row, state, mode=mode)
            metric_rows.append(m_row)
            if alert is not None:
                alerts.append(alert)

        episodes = group_shock_episodes(alerts, max_gap_days=self.profile.episode_max_gap_days)
        return SPCResult(
            ticker=state.ticker,
            benchmark_ticker=state.benchmark_ticker,
            profile_metadata=self.profile.to_metadata_dict(),
            metrics_df=pd.DataFrame(metric_rows),
            alerts=alerts,
            episodes=episodes,
            terminal_state=state,
        )