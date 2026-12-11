from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.core.bq_client import fetch_spc_features, get_bq_client
from eval.mc_calibration.calibration_config import CalibrationConfig
from eval.mc_calibration.estimators import (
    D2_GAUSSIAN_ASYMPTOTIC,
    K_I_CONVENTIONAL,
    K_MR_CONVENTIONAL,
    EstimatorSpec,
    build_candidate_estimators,
    compute_causal_rolling_residuals,
    compute_causal_sigma_series,
    compute_ewma_series,
    compute_mr_raw_stat,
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


def load_real_residuals_from_bq(ticker: str) -> Optional[np.ndarray]:
    """Fetch empirical residuals from BigQuery v_spc_features for Scenario F block bootstrap."""
    try:
        bq = get_bq_client()
        df = fetch_spc_features(bq, ticker)
        vals = df["residual"].dropna().to_numpy(dtype=np.float64)
        if vals.size >= 60:
            print(f"   Loaded {vals.size} real {ticker} residuals from BigQuery for Scenario F.")
            return vals
    except Exception as exc:
        print(f"   Warning: Could not load real {ticker} residuals ({exc}); skipping Scenario F.")
    return None


def run_stage1_d2_calibration(
    cfg: CalibrationConfig,
    estimators: List[EstimatorSpec],
    historical_residuals: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, Dict[str, float]]:
    rng = np.random.default_rng(cfg.seed)
    n_sims, w, sigma_true = cfg.n_sims_stage1, cfg.residual_window, 1.0

    scenarios: Dict[str, np.ndarray] = {
        "A_Normal_IID": generate_normal_residuals(rng, n_sims, w, sigma=sigma_true),
        "D_GARCH_1_1": generate_garch11_residuals(
            rng, n_sims, w, sigma=sigma_true, alpha=cfg.garch_alpha, beta=cfg.garch_beta
        ),
    }
    for df in cfg.student_t_dfs:
        scenarios[f"B_StudentT_df{df}"] = generate_student_t_residuals(rng, n_sims, w, df=df, sigma=sigma_true)
    for phi in cfg.ar1_phis:
        scenarios[f"C_AR1_phi{phi:+.1f}"] = generate_ar1_residuals(rng, n_sims, w, phi=phi, sigma=sigma_true)

    if historical_residuals is not None:
        hist_std = float(np.nanstd(historical_residuals, ddof=1))
        if hist_std > 0:
            scenarios["F_BlockBootstrap"] = generate_moving_block_bootstrap(
                rng, historical_residuals / hist_std, n_sims, w, block_len=cfg.bootstrap_block_len
            )

    mr_normal = np.abs(np.diff(scenarios["A_Normal_IID"], axis=1))
    d2_calibrated: Dict[str, float] = {}
    for spec in estimators:
        raw_stat = compute_mr_raw_stat(mr_normal, spec, percentile_method=cfg.percentile_method)
        d2_calibrated[spec.name] = float(np.mean(raw_stat) / sigma_true)

    e_shocked = scenarios["A_Normal_IID"].copy()
    e_shocked[:, w // 2] += cfg.masking_initial_shock * sigma_true
    mr_shocked = np.abs(np.diff(e_shocked, axis=1))

    rows = []
    for scen_name, e_win in scenarios.items():
        mr_win = np.abs(np.diff(e_win, axis=1))
        for spec in estimators:
            raw_stat = compute_mr_raw_stat(mr_win, spec, percentile_method=cfg.percentile_method)
            d2_cal = d2_calibrated[spec.name]
            sigma_cal = raw_stat / d2_cal
            sigma_naive = raw_stat / D2_GAUSSIAN_ASYMPTOTIC

            shock_inflation_pct = np.nan
            if scen_name == "A_Normal_IID":
                stat_shocked = compute_mr_raw_stat(mr_shocked, spec, percentile_method=cfg.percentile_method)
                sigma_shocked = stat_shocked / d2_cal
                shock_inflation_pct = float(100.0 * np.mean((sigma_shocked - sigma_cal) / sigma_cal))

            rows.append(
                {
                    "scenario": scen_name,
                    "estimator": spec.name,
                    "d2_asymptotic": spec.asymptotic_gaussian_d2(),
                    "d2_calibrated_59": d2_cal,
                    "naive_1128_bias_pct": float(100.0 * (np.mean(sigma_naive) - sigma_true) / sigma_true),
                    "cal_bias_pct": float(100.0 * (np.mean(sigma_cal) - sigma_true) / sigma_true),
                    "cal_std": float(np.std(sigma_cal, ddof=1)),
                    "cal_rel_rmse": float(np.sqrt(np.mean((sigma_cal - sigma_true) ** 2)) / sigma_true),
                    "shock_6sig_inflation_pct": shock_inflation_pct,
                }
            )

    return pd.DataFrame(rows), d2_calibrated


def _evaluate_chronological_scenario(
    rng: np.random.Generator,
    cfg: CalibrationConfig,
    estimators: List[EstimatorSpec],
    d2_calibrated: Dict[str, float],
    eps_paths: np.ndarray,
    calibrated_limits: Optional[Dict[str, tuple[float, float]]] = None,
) -> tuple[List[dict], Dict[str, tuple[float, float]]]:
    r_stock, r_market = simulate_market_and_stock(rng, eps_paths, cfg.true_beta, cfg.sigma_market)
    residuals = compute_causal_rolling_residuals(r_stock, r_market, beta_window=cfg.beta_window)
    first_test_day = cfg.beta_window + cfg.residual_window

    raw_e_eval = np.abs(residuals[:, first_test_day:])
    raw_mr_eval = np.abs(residuals[:, first_test_day:] - residuals[:, first_test_day - 1 : -1])

    new_limits: Dict[str, tuple[float, float]] = {}
    records: List[dict] = []

    for spec in estimators:
        sigma_hat = compute_causal_sigma_series(
            residuals,
            spec,
            d2_constant=d2_calibrated[spec.name],
            residual_window=cfg.residual_window,
            start_valid_idx=cfg.beta_window,
            percentile_method=cfg.percentile_method,
        )
        sig_eval = sigma_hat[:, first_test_day:]
        z_i = raw_e_eval / sig_eval
        z_mr = raw_mr_eval / sig_eval

        conv_i = z_i > K_I_CONVENTIONAL
        conv_mr = z_mr > K_MR_CONVENTIONAL
        conv_comb = conv_i | conv_mr

        if calibrated_limits is None:
            k_i_cal = float(np.quantile(z_i, 1.0 - cfg.target_alpha_i))
            k_mr_cal = float(np.quantile(z_mr, 1.0 - cfg.target_alpha_mr))
            new_limits[spec.name] = (k_i_cal, k_mr_cal)
        else:
            k_i_cal, k_mr_cal = calibrated_limits[spec.name]

        cal_i = z_i > k_i_cal
        cal_mr = z_mr > k_mr_cal
        cal_comb = cal_i | cal_mr

        records.append(
            {
                "estimator": spec.name,
                "k_I_cal": k_i_cal,
                "k_MR_cal": k_mr_cal,
                "D4_equiv_cal": k_mr_cal / d2_calibrated[spec.name],
                "conv_fpr_I_pct": float(100.0 * np.mean(conv_i)),
                "conv_fpr_MR_pct": float(100.0 * np.mean(conv_mr)),
                "conv_fpr_comb_pct": float(100.0 * np.mean(conv_comb)),
                "cal_fpr_I_pct": float(100.0 * np.mean(cal_i)),
                "cal_fpr_MR_pct": float(100.0 * np.mean(cal_mr)),
                "cal_fpr_comb_pct": float(100.0 * np.mean(cal_comb)),
            }
        )

    return records, new_limits


def run_stage2_limit_calibration(
    cfg: CalibrationConfig,
    estimators: List[EstimatorSpec],
    d2_calibrated: Dict[str, float],
    historical_residuals: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, Dict[str, tuple[float, float]]]:
    rng = np.random.default_rng(cfg.seed + 100)
    total_days = cfg.beta_window + cfg.residual_window + cfg.eval_days_stage2

    eps_norm = generate_normal_residuals(rng, cfg.n_paths_stage2, total_days, sigma=cfg.sigma_residual)
    norm_recs, cal_limits = _evaluate_chronological_scenario(
        rng, cfg, estimators, d2_calibrated, eps_norm, calibrated_limits=None
    )
    all_rows = [{"scenario": "A_Normal_IID", **r} for r in norm_recs]

    stress_eps: Dict[str, np.ndarray] = {
        "B_StudentT_df5": generate_student_t_residuals(
            rng, cfg.n_paths_stage2, total_days, df=5, sigma=cfg.sigma_residual
        ),
        "C_AR1_phi+0.2": generate_ar1_residuals(
            rng, cfg.n_paths_stage2, total_days, phi=0.2, sigma=cfg.sigma_residual
        ),
        "C_AR1_phi-0.2": generate_ar1_residuals(
            rng, cfg.n_paths_stage2, total_days, phi=-0.2, sigma=cfg.sigma_residual
        ),
        "D_GARCH_1_1": generate_garch11_residuals(
            rng, cfg.n_paths_stage2, total_days, sigma=cfg.sigma_residual,
            alpha=cfg.garch_alpha, beta=cfg.garch_beta,
        ),
    }
    if historical_residuals is not None:
        stress_eps["F_BlockBootstrap"] = generate_moving_block_bootstrap(
            rng, historical_residuals, cfg.n_paths_stage2, total_days, block_len=cfg.bootstrap_block_len
        )

    for scen_name, eps_mat in stress_eps.items():
        print(f"   Stage 2 stress scenario: {scen_name}...")
        recs, _ = _evaluate_chronological_scenario(
            rng, cfg, estimators, d2_calibrated, eps_mat, calibrated_limits=cal_limits
        )
        all_rows.extend({"scenario": scen_name, **r} for r in recs)

    return pd.DataFrame(all_rows), cal_limits


def run_stage3_detection_evaluation(
    cfg: CalibrationConfig,
    estimators: List[EstimatorSpec],
    d2_calibrated: Dict[str, float],
    cal_limits: Dict[str, tuple[float, float]],
) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed + 200)
    first_test_day = cfg.beta_window + cfg.residual_window
    n_paths = cfg.n_paths_stage3

    # 3A. One-day shocks + post-shock masking
    total_shock_T = first_test_day + cfg.masking_gap_days + 5
    base_eps = generate_normal_residuals(rng, n_paths, total_shock_T, sigma=cfg.sigma_residual)
    base_r_market = rng.normal(0.0, cfg.sigma_market, size=base_eps.shape)

    shock_rows = []
    for mag in cfg.shock_magnitudes:
        eps_s = base_eps.copy()
        eps_s[:, first_test_day] += mag * cfg.sigma_residual
        residuals = compute_causal_rolling_residuals(
            cfg.true_beta * base_r_market + eps_s, base_r_market, cfg.beta_window
        )
        e_day = np.abs(residuals[:, first_test_day])
        mr_day = np.abs(residuals[:, first_test_day] - residuals[:, first_test_day - 1])

        for spec in estimators:
            sigma_hat = compute_causal_sigma_series(
                residuals, spec, d2_calibrated[spec.name], cfg.residual_window, cfg.beta_window, cfg.percentile_method
            )
            k_i, k_mr = cal_limits[spec.name]
            sig_day = sigma_hat[:, first_test_day]
            det_i = e_day > k_i * sig_day
            det_mr = mr_day > k_mr * sig_day
            shock_rows.append(
                {
                    "shock_sigma": mag,
                    "estimator": spec.name,
                    "det_rate_I_pct": float(100.0 * np.mean(det_i)),
                    "det_rate_MR_pct": float(100.0 * np.mean(det_mr)),
                    "det_rate_comb_pct": float(100.0 * np.mean(det_i | det_mr)),
                }
            )

    t_second = first_test_day + cfg.masking_gap_days
    eps_clean2 = base_eps.copy()
    eps_clean2[:, t_second] += cfg.masking_followup_shock * cfg.sigma_residual
    eps_masked2 = eps_clean2.copy()
    eps_masked2[:, first_test_day] += cfg.masking_initial_shock * cfg.sigma_residual

    res_clean2 = compute_causal_rolling_residuals(
        cfg.true_beta * base_r_market + eps_clean2, base_r_market, cfg.beta_window
    )
    res_masked2 = compute_causal_rolling_residuals(
        cfg.true_beta * base_r_market + eps_masked2, base_r_market, cfg.beta_window
    )

    masking_rows = []
    for spec in estimators:
        k_i, _ = cal_limits[spec.name]
        sig_c = compute_causal_sigma_series(
            res_clean2, spec, d2_calibrated[spec.name], cfg.residual_window, cfg.beta_window, cfg.percentile_method
        )[:, t_second]
        sig_m = compute_causal_sigma_series(
            res_masked2, spec, d2_calibrated[spec.name], cfg.residual_window, cfg.beta_window, cfg.percentile_method
        )[:, t_second]
        det_clean = float(100.0 * np.mean(np.abs(res_clean2[:, t_second]) > k_i * sig_c))
        det_masked = float(100.0 * np.mean(np.abs(res_masked2[:, t_second]) > k_i * sig_m))
        masking_rows.append(
            {
                "estimator": spec.name,
                "clean_followup_det_pct": det_clean,
                "post_6sig_followup_det_pct": det_masked,
                "masking_power_loss_pp": det_clean - det_masked,
                "sigma_hat_inflation_pct": float(100.0 * np.mean((sig_m - sig_c) / sig_c)),
            }
        )

    # 3B. Sustained drifts (I-Chart vs EWMA)
    total_drift_T = first_test_day + cfg.drift_horizon
    drift_base_eps = generate_normal_residuals(rng, n_paths, total_drift_T, sigma=cfg.sigma_residual)
    drift_r_market = rng.normal(0.0, cfg.sigma_market, size=drift_base_eps.shape)

    drift_rows = []
    for delta in cfg.drift_magnitudes:
        eps_d = drift_base_eps.copy()
        eps_d[:, first_test_day:] += delta * cfg.sigma_residual
        residuals = compute_causal_rolling_residuals(
            cfg.true_beta * drift_r_market + eps_d, drift_r_market, cfg.beta_window
        )
        for spec in estimators:
            k_i, _ = cal_limits[spec.name]
            sigma_hat = compute_causal_sigma_series(
                residuals, spec, d2_calibrated[spec.name], cfg.residual_window, cfg.beta_window, cfg.percentile_method
            )
            ewma_out = compute_ewma_series(
                residuals, sigma_hat, first_test_day, lam=cfg.ewma_lambda, l_mult=cfg.ewma_l
            )
            breach_i = np.abs(residuals[:, first_test_day:]) > k_i * sigma_hat[:, first_test_day:]
            breach_ewma = np.abs(ewma_out["ewma"][:, first_test_day:]) > ewma_out["ewma_ucl"][:, first_test_day:]
            for chart_label, breach_mat in [("I_Chart", breach_i), ("EWMA", breach_ewma)]:
                detected = breach_mat.any(axis=1)
                first_hit = np.argmax(breach_mat, axis=1) + 1
                drift_rows.append(
                    {
                        "drift_sigma_per_day": delta,
                        "estimator": spec.name,
                        "chart": chart_label,
                        "det_within_horizon_pct": float(100.0 * np.mean(detected)),
                        "cond_mean_delay_days": float(np.mean(first_hit[detected])) if detected.any() else np.nan,
                        "censored_ARL1_days": float(np.mean(np.where(detected, first_hit, cfg.drift_horizon))),
                    }
                )

    # 3C. Persistent 2x volatility regime shift
    regime_horizon = 90
    eps_reg = generate_regime_change_residuals(
        rng, n_paths, first_test_day + regime_horizon,
        change_idx=first_test_day, sigma_pre=cfg.sigma_residual, multiplier=cfg.regime_multiplier,
    )
    r_stock_reg, r_mkt_reg = simulate_market_and_stock(rng, eps_reg, cfg.true_beta, cfg.sigma_market)
    res_reg = compute_causal_rolling_residuals(r_stock_reg, r_mkt_reg, cfg.beta_window)
    mr_reg = np.abs(res_reg[:, first_test_day:] - res_reg[:, first_test_day - 1 : -1])
    target_adapted_sigma = 0.90 * cfg.regime_multiplier * cfg.sigma_residual

    regime_rows = []
    for spec in estimators:
        k_i, k_mr = cal_limits[spec.name]
        sigma_hat = compute_causal_sigma_series(
            res_reg, spec, d2_calibrated[spec.name], cfg.residual_window, cfg.beta_window, cfg.percentile_method
        )
        sig_post = sigma_hat[:, first_test_day:]
        median_sig_path = np.median(sig_post, axis=0)
        reached = np.where(median_sig_path >= target_adapted_sigma)[0]
        adapt_days = int(reached[0] + 1) if reached.size > 0 else regime_horizon

        mr_alerts = mr_reg > k_mr * sig_post
        mr_det = mr_alerts.any(axis=1)
        mr_first = np.argmax(mr_alerts, axis=1) + 1
        i_first20 = np.abs(res_reg[:, first_test_day : first_test_day + 20]) > (k_i * sig_post[:, :20])

        regime_rows.append(
            {
                "estimator": spec.name,
                "days_to_90pct_sigma_adaptation": adapt_days,
                "mr_regime_censored_ARL1_days": float(np.mean(np.where(mr_det, mr_first, regime_horizon))),
                "transient_I_alert_rate_first20d_pct": float(100.0 * np.mean(i_first20)),
                "final_median_sigma_ratio": float(median_sig_path[-1] / (cfg.regime_multiplier * cfg.sigma_residual)),
            }
        )

    return {
        "shocks": pd.DataFrame(shock_rows),
        "masking": pd.DataFrame(masking_rows),
        "drifts": pd.DataFrame(drift_rows),
        "regime": pd.DataFrame(regime_rows),
    }


def recommend_estimator(
    stage1_df: pd.DataFrame, stage2_df: pd.DataFrame, stage3_dfs: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    s1 = stage1_df[stage1_df["scenario"] == "A_Normal_IID"][
        ["estimator", "d2_calibrated_59", "cal_rel_rmse", "shock_6sig_inflation_pct"]
    ]
    s2_norm = stage2_df[stage2_df["scenario"] == "A_Normal_IID"][["estimator", "k_I_cal", "k_MR_cal"]]
    s2_t5 = stage2_df[stage2_df["scenario"] == "B_StudentT_df5"][["estimator", "cal_fpr_comb_pct"]].rename(
        columns={"cal_fpr_comb_pct": "t5_comb_fpr_pct"}
    )
    s3_4s = (
        stage3_dfs["shocks"][stage3_dfs["shocks"]["shock_sigma"].abs() == 4.0]
        .groupby("estimator", as_index=False)["det_rate_I_pct"]
        .mean()
        .rename(columns={"det_rate_I_pct": "det_4sig_I_pct"})
    )
    s3_mask = stage3_dfs["masking"][["estimator", "masking_power_loss_pp"]]
    s3_reg = stage3_dfs["regime"][["estimator", "days_to_90pct_sigma_adaptation"]]

    summary = (
        s1.merge(s2_norm, on="estimator")
        .merge(s2_t5, on="estimator")
        .merge(s3_4s, on="estimator")
        .merge(s3_mask, on="estimator")
        .merge(s3_reg, on="estimator")
    )
    if "F_BlockBootstrap" in set(stage2_df["scenario"]):
        s2_boot = stage2_df[stage2_df["scenario"] == "F_BlockBootstrap"][
            ["estimator", "cal_fpr_comb_pct"]
        ].rename(columns={"cal_fpr_comb_pct": "nvda_boot_fpr_pct"})
        summary = summary.merge(s2_boot, on="estimator")

    rank_cols = {
        "cal_rel_rmse": True,
        "masking_power_loss_pp": True,
        "det_4sig_I_pct": False,
        "t5_comb_fpr_pct": True,
        "days_to_90pct_sigma_adaptation": True,
    }
    rank_sum = np.zeros(len(summary), dtype=np.float64)
    for col, asc in rank_cols.items():
        rank_sum += summary[col].rank(ascending=asc).to_numpy()
    summary["composite_rank_score"] = rank_sum
    return summary.sort_values("composite_rank_score").reset_index(drop=True)


def generate_plots(
    cfg: CalibrationConfig,
    stage1_df: pd.DataFrame,
    stage2_df: pd.DataFrame,
    stage3_dfs: Dict[str, pd.DataFrame],
) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    s1_norm = stage1_df[stage1_df["scenario"] == "A_Normal_IID"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(s1_norm["estimator"], s1_norm["naive_1128_bias_pct"], color="#e76f51")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Bias from Naively Dividing by 1.12838 (%)")
    axes[0].tick_params(axis="x", rotation=30)

    mask_df = stage3_dfs["masking"]
    axes[1].bar(mask_df["estimator"], mask_df["masking_power_loss_pp"], color="#2a9d8f")
    axes[1].set_title("Post-6σ Masking Loss on Follow-Up 3.5σ Shock (pp)")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "stage1_bias_and_masking.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    s2_n = stage2_df[stage2_df["scenario"] == "A_Normal_IID"]
    x = np.arange(len(s2_n))
    width = 0.35
    ax.bar(x - width / 2, s2_n["conv_fpr_I_pct"], width, label="Conventional k_I = 3.0", color="#e63946")
    ax.bar(x + width / 2, s2_n["cal_fpr_I_pct"], width, label="Calibrated k_I*", color="#457b9d")
    ax.axhline(cfg.target_alpha_i * 100.0, color="black", linestyle="--", label="Target FPR (0.27%)")
    ax.set_xticks(x)
    ax.set_xticklabels(s2_n["estimator"], rotation=30)
    ax.set_ylabel("I-Chart False-Alarm Rate (%)")
    ax.set_title("Causal Rolling I-Chart False-Alarm Rate (Scenario A)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "stage2_fpr_calibration.png", dpi=150)
    plt.close(fig)

    s3_4s = (
        stage3_dfs["shocks"][stage3_dfs["shocks"]["shock_sigma"] == 4.0]
        .merge(stage3_dfs["regime"], on="estimator")
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(s3_4s["days_to_90pct_sigma_adaptation"], s3_4s["det_rate_I_pct"], s=90, color="#1d3557")
    for _, row in s3_4s.iterrows():
        ax.annotate(
            row["estimator"],
            (row["days_to_90pct_sigma_adaptation"], row["det_rate_I_pct"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax.set_xlabel("Days to 90% Adaptation After 2x Volatility Regime Shift (Lower Better)")
    ax.set_ylabel("Immediate +4σ Shock Detection Power (%) (Higher Better)")
    ax.set_title("Sensitivity vs. Regime-Adaptation Frontier (Matched FPR)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "stage3_sensitivity_vs_regime.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = CalibrationConfig()
    cfg.validate()
    estimators = build_candidate_estimators(cfg.winsor_percentiles)

    print("0) Loading real residuals for Scenario F (Moving Block Bootstrap)...")
    hist_res = load_real_residuals_from_bq(cfg.bootstrap_ticker)

    print("\n1) Running Stage 1: Finite-window (m=59) d2 calibration & shock-inflation stress...")
    stage1_df, d2_cal = run_stage1_d2_calibration(cfg, estimators, historical_residuals=hist_res)
    print("\n--- Stage 1 (Scenario A: Normal IID) ---")
    print(stage1_df[stage1_df["scenario"] == "A_Normal_IID"].to_string(index=False))

    print("\n2) Running Stage 2: Chronological causal rolling OLS control-limit calibration...")
    stage2_df, cal_limits = run_stage2_limit_calibration(cfg, estimators, d2_cal, historical_residuals=hist_res)
    print("\n--- Stage 2 (Scenario A: Calibrated Multipliers & FPR) ---")
    print(stage2_df[stage2_df["scenario"] == "A_Normal_IID"].to_string(index=False))

    print("\n3) Running Stage 3: Detection power, post-shock masking, drift ARL & regime shift...")
    stage3_dfs = run_stage3_detection_evaluation(cfg, estimators, d2_cal, cal_limits)

    summary_df = recommend_estimator(stage1_df, stage2_df, stage3_dfs)
    print("\n=== Composite Recommendation Table (Sorted Best-to-Worst) ===")
    print(summary_df.to_string(index=False))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stage1_df.to_csv(cfg.output_dir / "stage1_d2_calibration.csv", index=False)
    stage2_df.to_csv(cfg.output_dir / "stage2_limit_calibration.csv", index=False)
    for key, df in stage3_dfs.items():
        df.to_csv(cfg.output_dir / f"stage3_{key}.csv", index=False)
    summary_df.to_csv(cfg.output_dir / "recommendation_summary.csv", index=False)

    generate_plots(cfg, stage1_df, stage2_df, stage3_dfs)
    print(f"\nSaved all CSV tables and PNG charts to: {cfg.output_dir.resolve()}")


if __name__ == "__main__":
    main()