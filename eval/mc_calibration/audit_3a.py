from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from eval.mc_calibration.estimators import (
    EstimatorSpec,
    compute_causal_rolling_residuals,
    compute_causal_sigma_series,
    compute_ewma_series,
    compute_ewma_series_recursive_var,
)
from eval.mc_calibration.generators import (
    generate_ar1_residuals,
    generate_garch11_residuals,
    generate_moving_block_bootstrap,
    generate_normal_residuals,
    generate_regime_change_residuals,
    generate_student_t_residuals,
    simulate_market_and_stock,
)
from eval.mc_calibration.mc_calibration import load_real_residuals_from_bq

# Provisional mc_v1_normal_iid I-MR constants (retained unchanged)
MC_V1_SPEC = EstimatorSpec(name="Winsor_MR_95", kind="winsor_mean", percentile=95.0)
MC_V1_D2 = 1.1022224227
MC_V1_K_I = 3.2060270529
MC_V1_K_MR = 4.4457484248

CAL_SEED = 42          # Calibration seed (strictly separate from OOS)
OOS_SEED = 20260401    # Independent OOS validation seed
DET_SEED = 20260402    # Independent detection power seed
BOOT_SEED = 20260403   # Cluster bootstrap seed

BETA_WINDOW = 60
RESIDUAL_WINDOW = 60
EVAL_DAYS = 60
BATCH_SIZE = 5_000
EWMA_LAMBDA = 0.2
TARGET_ALPHA_EWMA = 0.0027
SIGMA_MARKET = 0.010
SIGMA_RESIDUAL = 0.015
TRUE_BETA = 1.2
BOOTSTRAP_REPS = 2_000


def wilson_ci_pct(alerts: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = alerts / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def cluster_bootstrap_ci_pct(
    path_alerts: np.ndarray,
    eval_days: int,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_REPS,
) -> tuple[float, float, float]:
    """
    Path-level cluster bootstrap 95% CI (in %) + Design Effect (DEFF).
    Resamples independent simulation paths in memory-safe chunks.
    """
    n_paths = path_alerts.size
    path_rates = path_alerts.astype(np.float64) / float(eval_days)
    p_hat = float(path_rates.mean())

    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n_paths, size=(end - start, n_paths))
        boot_means[start:end] = path_rates[idx].mean(axis=1)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    var_cluster = float(np.var(path_rates, ddof=1) / n_paths)
    var_naive = (p_hat * (1.0 - p_hat)) / (n_paths * eval_days) if 0.0 < p_hat < 1.0 else np.nan
    deff = (var_cluster / var_naive) if (np.isfinite(var_naive) and var_naive > 0.0) else np.nan
    return float(100.0 * lo), float(100.0 * hi), float(deff)


def _compute_pattern_masks(res_eval: np.ndarray, sig_eval: np.ndarray, i_ucl: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute legacy vs. standard Nelson / Western Electric pattern rules on (B, T_eval)."""
    b, t_len = res_eval.shape

    # Run rules (7 vs 8 vs 9 consecutive strictly on one side of 0)
    pos_run = np.zeros(b, dtype=np.int32)
    neg_run = np.zeros(b, dtype=np.int32)
    run7 = np.zeros((b, t_len), dtype=bool)
    run8 = np.zeros((b, t_len), dtype=bool)
    run9 = np.zeros((b, t_len), dtype=bool)
    for j in range(t_len):
        pos_run = np.where(res_eval[:, j] > 0.0, pos_run + 1, 0)
        neg_run = np.where(res_eval[:, j] < 0.0, neg_run + 1, 0)
        max_run = np.maximum(pos_run, neg_run)
        run7[:, j] = max_run >= 7
        run8[:, j] = max_run >= 8
        run9[:, j] = max_run >= 9

    def _k_of_m(thresh: np.ndarray, k: int, m: int) -> np.ndarray:
        side = np.where(res_eval > thresh, 1, np.where(res_eval < -thresh, -1, 0))
        out = np.zeros((b, t_len), dtype=bool)
        for j in range(m - 1, t_len):
            cur = side[:, j]
            same_cnt = np.sum(side[:, j - m + 1 : j + 1] == cur[:, None], axis=1)
            out[:, j] = (cur != 0) & (same_cnt >= k)
        return out

    return {
        "LEGACY_RUN7": run7,
        "WECO_R4_RUN8": run8,
        "NELSON_R2_RUN9": run9,
        "LEGACY_2_OF_3_UCL": _k_of_m((2.0 / 3.0) * i_ucl, k=2, m=3),
        "NELSON_R5_WECO_R2_2SIG": _k_of_m(2.0 * sig_eval, k=2, m=3),
        "NELSON_R6_WECO_R3_1SIG": _k_of_m(1.0 * sig_eval, k=4, m=5),
    }


def calibrate_ewma_multipliers(n_paths: int = 10_000) -> Dict[str, float]:
    """
    Part A: Calibrate L_old* and L_rec* on the calibration seed (seed=42)
    through the complete causal rolling-OLS + Winsor_MR_95 pipeline.
    """
    rng = np.random.default_rng(CAL_SEED + 500)
    first_test_day = BETA_WINDOW + RESIDUAL_WINDOW
    total_days = first_test_day + EVAL_DAYS

    ratios_old: List[np.ndarray] = []
    ratios_rec: List[np.ndarray] = []

    remaining = n_paths
    while remaining > 0:
        b = min(BATCH_SIZE, remaining)
        remaining -= b
        eps = generate_normal_residuals(rng, b, total_days, sigma=SIGMA_RESIDUAL)
        r_stock, r_market = simulate_market_and_stock(rng, eps, TRUE_BETA, SIGMA_MARKET)
        residuals = compute_causal_rolling_residuals(r_stock, r_market, BETA_WINDOW)
        sigma_hat = compute_causal_sigma_series(
            residuals, MC_V1_SPEC, MC_V1_D2, RESIDUAL_WINDOW, BETA_WINDOW, "linear"
        )

        # Evaluate standardized EWMA pivots with L=1.0 so UCL equals 1-sigma EWMA scale
        ew_old = compute_ewma_series(residuals, sigma_hat, first_test_day, lam=EWMA_LAMBDA, l_mult=1.0)
        ew_rec = compute_ewma_series_recursive_var(residuals, sigma_hat, first_test_day, lam=EWMA_LAMBDA, l_mult=1.0)

        z_old = np.abs(ew_old["ewma"][:, first_test_day:]) / ew_old["ewma_ucl"][:, first_test_day:]
        z_rec = np.abs(ew_rec["ewma"][:, first_test_day:]) / ew_rec["ewma_ucl"][:, first_test_day:]
        ratios_old.append(z_old.ravel())
        ratios_rec.append(z_rec.ravel())

    all_old = np.concatenate(ratios_old)
    all_rec = np.concatenate(ratios_rec)
    return {
        "L_old_cal": float(np.quantile(all_old, 1.0 - TARGET_ALPHA_EWMA)),
        "L_rec_cal": float(np.quantile(all_rec, 1.0 - TARGET_ALPHA_EWMA)),
    }


def evaluate_oos_audit_scenario(
    scenario_name: str,
    metric_type: str,
    n_paths: int,
    rng: np.random.Generator,
    boot_rng: np.random.Generator,
    eps_generator,
    l_old_cal: float,
    l_rec_cal: float,
) -> List[dict]:
    """Part B: Independent OOS evaluation with path-level cluster bootstrap CIs."""
    first_test_day = BETA_WINDOW + RESIDUAL_WINDOW
    total_days = first_test_day + EVAL_DAYS

    rule_keys = [
        "I_CHART (RULE_1_SHOCK)",
        "MR_CHART (MR_VOL_BREAK)",
        "COMBINED_I_MR",
        "EWMA_OLD (L=3.0)",
        "EWMA_REC (L=3.0)",
        f"EWMA_OLD_CAL (L={l_old_cal:.3f})",
        f"EWMA_REC_CAL (L={l_rec_cal:.3f})",
        "LEGACY_RUN7",
        "WECO_R4_RUN8",
        "NELSON_R2_RUN9",
        "LEGACY_2_OF_3_UCL (2.137s)",
        "NELSON_R5_WECO_R2 (2.0s)",
        "NELSON_R6_WECO_R3 (1.0s)",
        "BUNDLE_BEFORE_PRIMARY (I+EWMA_old3+R7+Leg2of3)",
        "BUNDLE_BEFORE_ALL (incl. MR)",
        "BUNDLE_A_PRIMARY (I+EWMA_recCal+R9+R5_2s)",
        "BUNDLE_A_ALL (incl. MR)",
        "BUNDLE_B_PRIMARY (I+EWMA_recCal+R8+R5_2s)",
        "BUNDLE_C_PRIMARY (I+EWMA_recCal+R9+R5_2s+R6_1s)",
    ]
    path_alert_lists: Dict[str, List[np.ndarray]] = {k: [] for k in rule_keys}

    remaining = n_paths
    while remaining > 0:
        b = min(BATCH_SIZE, remaining)
        remaining -= b

        eps = eps_generator(rng, b, total_days)
        r_stock, r_market = simulate_market_and_stock(rng, eps, TRUE_BETA, SIGMA_MARKET)
        residuals = compute_causal_rolling_residuals(r_stock, r_market, BETA_WINDOW)
        sigma_hat = compute_causal_sigma_series(
            residuals, MC_V1_SPEC, MC_V1_D2, RESIDUAL_WINDOW, BETA_WINDOW, "linear"
        )

        res_eval = residuals[:, first_test_day:]
        mr_eval = np.abs(residuals[:, first_test_day:] - residuals[:, first_test_day - 1 : -1])
        sig_eval = sigma_hat[:, first_test_day:]
        i_ucl = MC_V1_K_I * sig_eval
        mr_ucl = MC_V1_K_MR * sig_eval

        r1 = np.abs(res_eval) > i_ucl
        mr_b = mr_eval > mr_ucl
        i_mr = r1 | mr_b

        ew_old_1 = compute_ewma_series(residuals, sigma_hat, first_test_day, lam=EWMA_LAMBDA, l_mult=1.0)
        ew_rec_1 = compute_ewma_series_recursive_var(residuals, sigma_hat, first_test_day, lam=EWMA_LAMBDA, l_mult=1.0)
        abs_z_old = np.abs(ew_old_1["ewma"][:, first_test_day:]) / ew_old_1["ewma_ucl"][:, first_test_day:]
        abs_z_rec = np.abs(ew_rec_1["ewma"][:, first_test_day:]) / ew_rec_1["ewma_ucl"][:, first_test_day:]

        ew_old_3 = abs_z_old > 3.0
        ew_rec_3 = abs_z_rec > 3.0
        ew_old_c = abs_z_old > l_old_cal
        ew_rec_c = abs_z_rec > l_rec_cal

        pat = _compute_pattern_masks(res_eval, sig_eval, i_ucl)

        before_prim = r1 | ew_old_3 | pat["LEGACY_RUN7"] | pat["LEGACY_2_OF_3_UCL"]
        bundle_a_prim = r1 | ew_rec_c | pat["NELSON_R2_RUN9"] | pat["NELSON_R5_WECO_R2_2SIG"]
        bundle_b_prim = r1 | ew_rec_c | pat["WECO_R4_RUN8"] | pat["NELSON_R5_WECO_R2_2SIG"]
        bundle_c_prim = bundle_a_prim | pat["NELSON_R6_WECO_R3_1SIG"]

        masks = {
            "I_CHART (RULE_1_SHOCK)": r1,
            "MR_CHART (MR_VOL_BREAK)": mr_b,
            "COMBINED_I_MR": i_mr,
            "EWMA_OLD (L=3.0)": ew_old_3,
            "EWMA_REC (L=3.0)": ew_rec_3,
            f"EWMA_OLD_CAL (L={l_old_cal:.3f})": ew_old_c,
            f"EWMA_REC_CAL (L={l_rec_cal:.3f})": ew_rec_c,
            "LEGACY_RUN7": pat["LEGACY_RUN7"],
            "WECO_R4_RUN8": pat["WECO_R4_RUN8"],
            "NELSON_R2_RUN9": pat["NELSON_R2_RUN9"],
            "LEGACY_2_OF_3_UCL (2.137s)": pat["LEGACY_2_OF_3_UCL"],
            "NELSON_R5_WECO_R2 (2.0s)": pat["NELSON_R5_WECO_R2_2SIG"],
            "NELSON_R6_WECO_R3 (1.0s)": pat["NELSON_R6_WECO_R3_1SIG"],
            "BUNDLE_BEFORE_PRIMARY (I+EWMA_old3+R7+Leg2of3)": before_prim,
            "BUNDLE_BEFORE_ALL (incl. MR)": before_prim | mr_b,
            "BUNDLE_A_PRIMARY (I+EWMA_recCal+R9+R5_2s)": bundle_a_prim,
            "BUNDLE_A_ALL (incl. MR)": bundle_a_prim | mr_b,
            "BUNDLE_B_PRIMARY (I+EWMA_recCal+R8+R5_2s)": bundle_b_prim,
            "BUNDLE_C_PRIMARY (I+EWMA_recCal+R9+R5_2s+R6_1s)": bundle_c_prim,
        }
        for k, mat in masks.items():
            path_alert_lists[k].append(mat.sum(axis=1))

    total_obs = n_paths * EVAL_DAYS
    rows = []
    for k in rule_keys:
        p_counts = np.concatenate(path_alert_lists[k])
        alerts = int(p_counts.sum())
        rate_pct = 100.0 * alerts / total_obs
        w_lo, w_hi = wilson_ci_pct(alerts, total_obs)
        c_lo, c_hi, deff = cluster_bootstrap_ci_pct(p_counts, EVAL_DAYS, boot_rng)
        rows.append(
            {
                "scenario": scenario_name,
                "metric_type": metric_type,
                "rule": k,
                "alerts": alerts,
                "total_obs": total_obs,
                "rate_pct": round(rate_pct, 4),
                "wilson_ci95_lo": round(w_lo, 4),
                "wilson_ci95_hi": round(w_hi, 4),
                "cluster_boot_ci95_lo": round(c_lo, 4),
                "cluster_boot_ci95_hi": round(c_hi, 4),
                "deff": round(deff, 2) if np.isfinite(deff) else np.nan,
            }
        )
    return rows


def evaluate_detection_power(
    l_old_cal: float,
    l_rec_cal: float,
    n_paths: int = 5_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Part C:
      1) Sustained drift detection (+0.5s, +1.0s over 40 days): Old vs Rec EWMA + Pattern rules
      2) Volatility regime shift (2x step) + Isolated 6s shock: Old vs Rec EWMA behavior
    """
    rng = np.random.default_rng(DET_SEED)
    first_test_day = BETA_WINDOW + RESIDUAL_WINDOW
    horizon = 40
    total_days = first_test_day + horizon

    base_eps = generate_normal_residuals(rng, n_paths, total_days, sigma=SIGMA_RESIDUAL)
    base_mkt = rng.normal(0.0, SIGMA_MARKET, size=base_eps.shape)

    drift_rows = []
    for delta in (0.5, 1.0):
        eps = base_eps.copy()
        eps[:, first_test_day:] += delta * SIGMA_RESIDUAL
        residuals = compute_causal_rolling_residuals(TRUE_BETA * base_mkt + eps, base_mkt, BETA_WINDOW)
        sigma_hat = compute_causal_sigma_series(
            residuals, MC_V1_SPEC, MC_V1_D2, RESIDUAL_WINDOW, BETA_WINDOW, "linear"
        )
        res_eval = residuals[:, first_test_day:]
        sig_eval = sigma_hat[:, first_test_day:]
        i_ucl = MC_V1_K_I * sig_eval

        ew_old = compute_ewma_series(residuals, sigma_hat, first_test_day, lam=EWMA_LAMBDA, l_mult=l_old_cal)
        ew_rec = compute_ewma_series_recursive_var(residuals, sigma_hat, first_test_day, lam=EWMA_LAMBDA, l_mult=l_rec_cal)
        pat = _compute_pattern_masks(res_eval, sig_eval, i_ucl)

        candidates = {
            "I_CHART": np.abs(res_eval) > i_ucl,
            "EWMA_OLD_CAL": np.abs(ew_old["ewma"][:, first_test_day:]) > ew_old["ewma_ucl"][:, first_test_day:],
            "EWMA_REC_CAL": np.abs(ew_rec["ewma"][:, first_test_day:]) > ew_rec["ewma_ucl"][:, first_test_day:],
            "LEGACY_RUN7": pat["LEGACY_RUN7"],
            "WECO_R4_RUN8": pat["WECO_R4_RUN8"],
            "NELSON_R2_RUN9": pat["NELSON_R2_RUN9"],
            "LEGACY_2_OF_3_UCL": pat["LEGACY_2_OF_3_UCL"],
            "NELSON_R5_WECO_R2_2SIG": pat["NELSON_R5_WECO_R2_2SIG"],
            "NELSON_R6_WECO_R3_1SIG": pat["NELSON_R6_WECO_R3_1SIG"],
        }
        for name, mat in candidates.items():
            det = mat.any(axis=1)
            first_hit = np.argmax(mat, axis=1) + 1
            drift_rows.append(
                {
                    "drift_sigma_per_day": delta,
                    "rule": name,
                    "det_within_40d_pct": round(100.0 * float(np.mean(det)), 2),
                    "cond_mean_delay_days": round(float(np.mean(first_hit[det])), 2) if det.any() else np.nan,
                    "censored_ARL1_days": round(float(np.mean(np.where(det, first_hit, horizon))), 2),
                }
            )

    # Volatility regime shift (sigma -> 2*sigma at first_test_day) & isolated +6s shock
    regime_rows = []
    eps_reg = generate_regime_change_residuals(
        rng, n_paths, total_days, change_idx=first_test_day, sigma_pre=SIGMA_RESIDUAL, multiplier=2.0
    )
    r_s_reg, r_m_reg = simulate_market_and_stock(rng, eps_reg, TRUE_BETA, SIGMA_MARKET)
    res_reg = compute_causal_rolling_residuals(r_s_reg, r_m_reg, BETA_WINDOW)
    sig_reg = compute_causal_sigma_series(res_reg, MC_V1_SPEC, MC_V1_D2, RESIDUAL_WINDOW, BETA_WINDOW, "linear")

    ew_old_reg = compute_ewma_series(res_reg, sig_reg, first_test_day, lam=EWMA_LAMBDA, l_mult=l_old_cal)
    ew_rec_reg = compute_ewma_series_recursive_var(res_reg, sig_reg, first_test_day, lam=EWMA_LAMBDA, l_mult=l_rec_cal)
    for label, ew in [("EWMA_OLD_CAL", ew_old_reg), ("EWMA_REC_CAL", ew_rec_reg)]:
        brk = np.abs(ew["ewma"][:, first_test_day:]) > ew["ewma_ucl"][:, first_test_day:]
        regime_rows.append(
            {
                "test": "Regime_2x_Volatility",
                "rule": label,
                "first_20d_alert_rate_pct": round(100.0 * float(np.mean(brk[:, :20])), 4),
                "full_40d_alert_rate_pct": round(100.0 * float(np.mean(brk)), 4),
                "days_21_to_40_alert_rate_pct": round(100.0 * float(np.mean(brk[:, 20:])), 4),
            }
        )

    # Isolated +6 sigma shock at first_test_day: immediate hit + residual echo alerts days 2..10
    eps_shk = base_eps.copy()
    eps_shk[:, first_test_day] += 6.0 * SIGMA_RESIDUAL
    res_shk = compute_causal_rolling_residuals(TRUE_BETA * base_mkt + eps_shk, base_mkt, BETA_WINDOW)
    sig_shk = compute_causal_sigma_series(res_shk, MC_V1_SPEC, MC_V1_D2, RESIDUAL_WINDOW, BETA_WINDOW, "linear")
    ew_old_shk = compute_ewma_series(res_shk, sig_shk, first_test_day, lam=EWMA_LAMBDA, l_mult=l_old_cal)
    ew_rec_shk = compute_ewma_series_recursive_var(res_shk, sig_shk, first_test_day, lam=EWMA_LAMBDA, l_mult=l_rec_cal)
    for label, ew in [("EWMA_OLD_CAL", ew_old_shk), ("EWMA_REC_CAL", ew_rec_shk)]:
        brk = np.abs(ew["ewma"][:, first_test_day:]) > ew["ewma_ucl"][:, first_test_day:]
        regime_rows.append(
            {
                "test": "Isolated_6s_Shock",
                "rule": label,
                "first_20d_alert_rate_pct": round(100.0 * float(np.mean(brk[:, 0])), 4),  # Day-0 detection %
                "full_40d_alert_rate_pct": round(100.0 * float(np.mean(brk[:, 1:6])), 4),  # Days 1-5 echo %
                "days_21_to_40_alert_rate_pct": round(100.0 * float(np.mean(brk[:, 10:20])), 4),  # Days 10-19 %
            }
        )

    return pd.DataFrame(drift_rows), pd.DataFrame(regime_rows)


def main() -> None:
    out_dir = Path("eval/mc_calibration/mc_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Part A) Calibrating EWMA L multipliers on calibration seed (seed=42, 10,000 paths)...")
    ewma_cal = calibrate_ewma_multipliers(n_paths=10_000)
    l_old_cal = ewma_cal["L_old_cal"]
    l_rec_cal = ewma_cal["L_rec_cal"]
    print(f"   Calibrated L_old* (target 0.27%) = {l_old_cal:.6f}")
    print(f"   Calibrated L_rec* (target 0.27%) = {l_rec_cal:.6f}")

    print("\nPart B) Running Independent OOS Audit with Path-Cluster Bootstrap CIs (seed=20260401)...")
    rng = np.random.default_rng(OOS_SEED)
    boot_rng = np.random.default_rng(BOOT_SEED)
    oos_rows: List[dict] = []

    scenario_specs = [
        ("A_Normal_IID_OOS", "True_FPR", 20_000, lambda r, b, t: generate_normal_residuals(r, b, t, SIGMA_RESIDUAL)),
        ("B_StudentT_df5_OOS", "FatTail_FPR", 10_000, lambda r, b, t: generate_student_t_residuals(r, b, t, 5, SIGMA_RESIDUAL)),
        ("C_AR1_phi+0.2_OOS", "AR1_Pos_Trigger_Rate", 10_000, lambda r, b, t: generate_ar1_residuals(r, b, t, 0.2, SIGMA_RESIDUAL)),
        ("C_AR1_phi-0.2_OOS", "AR1_Neg_Trigger_Rate", 10_000, lambda r, b, t: generate_ar1_residuals(r, b, t, -0.2, SIGMA_RESIDUAL)),
        ("D_GARCH_1_1_OOS", "GARCH_Trigger_Rate", 10_000, lambda r, b, t: generate_garch11_residuals(r, b, t, SIGMA_RESIDUAL, 0.08, 0.88)),
    ]
    for name, mtype, n_p, gen in scenario_specs:
        print(f"   Evaluating {name} ({n_p:,} paths = {n_p * EVAL_DAYS:,} obs)...")
        oos_rows.extend(evaluate_oos_audit_scenario(name, mtype, n_p, rng, boot_rng, gen, l_old_cal, l_rec_cal))

    hist_res = load_real_residuals_from_bq("NVDA")
    if hist_res is not None:
        print("   Evaluating F_NVDA_BlockBootstrap_OOS (10,000 paths = 600,000 obs)...")
        oos_rows.extend(
            evaluate_oos_audit_scenario(
                "F_NVDA_BlockBootstrap_OOS",
                "Empirical_Trigger_Rate",
                10_000,
                rng,
                boot_rng,
                lambda r, b, t: generate_moving_block_bootstrap(r, hist_res, b, t, block_len=5),
                l_old_cal,
                l_rec_cal,
            )
        )

    oos_df = pd.DataFrame(oos_rows)
    oos_df.to_csv(out_dir / "audit_3a_oos_validation.csv", index=False)

    print("\nPart C) Evaluating Drift Detection Power & Volatility Regime Behavior (seed=20260402)...")
    drift_df, regime_df = evaluate_detection_power(l_old_cal, l_rec_cal, n_paths=5_000)
    drift_df.to_csv(out_dir / "audit_3a_drift_power.csv", index=False)
    regime_df.to_csv(out_dir / "audit_3a_regime_behavior.csv", index=False)

    print("\n=== AUDIT 3A: Normal IID OOS (Naive Wilson vs. Path-Cluster Bootstrap 95% CI) ===")
    norm_df = oos_df[oos_df["scenario"] == "A_Normal_IID_OOS"]
    print(
        norm_df[
            ["rule", "alerts", "rate_pct", "wilson_ci95_lo", "wilson_ci95_hi", "cluster_boot_ci95_lo", "cluster_boot_ci95_hi", "deff"]
        ].to_string(index=False)
    )

    print("\n=== AUDIT 3A: Cross-Scenario Trigger Rates (Key Rules & Bundles) ===")
    key_rules = [
        "I_CHART (RULE_1_SHOCK)",
        "COMBINED_I_MR",
        "EWMA_OLD (L=3.0)",
        f"EWMA_OLD_CAL (L={l_old_cal:.3f})",
        f"EWMA_REC_CAL (L={l_rec_cal:.3f})",
        "WECO_R4_RUN8",
        "NELSON_R2_RUN9",
        "NELSON_R5_WECO_R2 (2.0s)",
        "NELSON_R6_WECO_R3 (1.0s)",
        "BUNDLE_BEFORE_PRIMARY (I+EWMA_old3+R7+Leg2of3)",
        "BUNDLE_A_PRIMARY (I+EWMA_recCal+R9+R5_2s)",
        "BUNDLE_A_ALL (incl. MR)",
        "BUNDLE_B_PRIMARY (I+EWMA_recCal+R8+R5_2s)",
        "BUNDLE_C_PRIMARY (I+EWMA_recCal+R9+R5_2s+R6_1s)",
    ]
    piv = oos_df[oos_df["rule"].isin(key_rules)].pivot(index="rule", columns="scenario", values="rate_pct")
    piv = piv.reindex(key_rules)
    print(piv.to_string())

    print("\n=== AUDIT 3A: Sustained Drift Detection Power (40-Day Horizon) ===")
    print(drift_df.to_string(index=False))

    print("\n=== AUDIT 3A: Volatility Regime Shift & Isolated Shock Behavior (Old vs. Rec EWMA) ===")
    print(regime_df.to_string(index=False))

    print(f"\nSaved audit CSVs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()