from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.stats import norm

D2_GAUSSIAN_ASYMPTOTIC: float = 2.0 / np.sqrt(np.pi)  # 1.1283791670955126
D4_CONVENTIONAL: float = 3.267
K_I_CONVENTIONAL: float = 3.0
K_MR_CONVENTIONAL: float = D4_CONVENTIONAL * D2_GAUSSIAN_ASYMPTOTIC  # ~3.6864


@dataclass(frozen=True)
class EstimatorSpec:
    """Identifies a candidate baseline volatility estimator."""

    name: str
    kind: str  # "winsor_mean" | "median"
    percentile: float | None = None

    def asymptotic_gaussian_d2(self) -> float:
        """Exact analytical infinite-sample constant under i.i.d. Normal residuals."""
        if self.kind == "median":
            return float(np.sqrt(2.0) * norm.ppf(0.75))
        if self.percentile is None or self.percentile >= 100.0:
            return D2_GAUSSIAN_ASYMPTOTIC
        p = self.percentile / 100.0
        q_p = float(norm.ppf((1.0 + p) / 2.0))
        return float(
            D2_GAUSSIAN_ASYMPTOTIC
            - 2.0 * np.sqrt(2.0) * norm.pdf(q_p)
            + np.sqrt(2.0) * q_p * (1.0 - p)
        )


def build_candidate_estimators(percentiles: tuple[float, ...]) -> List[EstimatorSpec]:
    specs: List[EstimatorSpec] = []
    for p in percentiles:
        if p == 100.0:
            specs.append(EstimatorSpec(name="Mean_MR_100", kind="winsor_mean", percentile=100.0))
        else:
            specs.append(EstimatorSpec(name=f"Winsor_MR_{p:g}", kind="winsor_mean", percentile=p))
    specs.append(EstimatorSpec(name="Median_MR", kind="median", percentile=None))
    return specs


def compute_mr_raw_stat(
    mr_window: np.ndarray,
    spec: EstimatorSpec,
    percentile_method: str = "linear",
) -> np.ndarray:
    """Compute unscaled moving-range baseline statistic along axis=-1 without altering raw input."""
    if mr_window.ndim < 1 or mr_window.shape[-1] < 2:
        raise ValueError("mr_window must have at least 2 moving ranges along the last axis.")

    if spec.kind == "median":
        return np.median(mr_window, axis=-1)

    if spec.kind == "winsor_mean":
        if spec.percentile is None or spec.percentile >= 100.0:
            return np.mean(mr_window, axis=-1)
        cap = np.percentile(
            mr_window,
            spec.percentile,
            axis=-1,
            method=percentile_method,
            keepdims=True,
        )
        return np.mean(np.minimum(mr_window, cap), axis=-1)

    raise ValueError(f"Unsupported estimator kind: {spec.kind}")


def compute_causal_rolling_residuals(
    r_stock: np.ndarray,
    r_market: np.ndarray,
    beta_window: int = 60,
) -> np.ndarray:
    """Strictly causal lagged rolling OLS market adjustment (no intercept subtraction)."""
    if r_stock.shape != r_market.shape or r_stock.ndim != 2:
        raise ValueError("r_stock and r_market must both have shape (n_paths, T).")

    n_paths, total_days = r_stock.shape
    if total_days <= beta_window:
        raise ValueError("Time dimension T must exceed beta_window.")

    residuals = np.full((n_paths, total_days), np.nan, dtype=np.float64)
    for t in range(beta_window, total_days):
        rs_win = r_stock[:, t - beta_window : t]
        rm_win = r_market[:, t - beta_window : t]
        rs_c = rs_win - rs_win.mean(axis=1, keepdims=True)
        rm_c = rm_win - rm_win.mean(axis=1, keepdims=True)
        beta_t = np.sum(rs_c * rm_c, axis=1) / np.maximum(np.sum(rm_c * rm_c, axis=1), 1e-12)
        residuals[:, t] = r_stock[:, t] - beta_t * r_market[:, t]

    return residuals


def compute_causal_sigma_series(
    residuals: np.ndarray,
    spec: EstimatorSpec,
    d2_constant: float,
    residual_window: int = 60,
    start_valid_idx: int = 60,
    percentile_method: str = "linear",
) -> np.ndarray:
    """Strictly causal lagged rolling sigma_hat_t (day t never enters its own baseline)."""
    if d2_constant <= 0.0:
        raise ValueError("d2_constant must be strictly positive.")

    n_paths, total_days = residuals.shape
    first_test_day = start_valid_idx + residual_window
    sigma_hat = np.full((n_paths, total_days), np.nan, dtype=np.float64)

    for t in range(first_test_day, total_days):
        e_win = residuals[:, t - residual_window : t]  # 60 historical residuals
        mr_win = np.abs(np.diff(e_win, axis=1))        # 59 historical moving ranges
        raw_stat = compute_mr_raw_stat(mr_win, spec, percentile_method=percentile_method)
        sigma_hat[:, t] = np.maximum(raw_stat / d2_constant, 1e-12)

    return sigma_hat


def compute_ewma_series(
    residuals: np.ndarray,
    sigma_hat: np.ndarray,
    first_test_day: int,
    lam: float = 0.2,
    l_mult: float = 3.0,
) -> Dict[str, np.ndarray]:
    """Compute recursive EWMA statistic Z_t and exact time-varying control limits."""
    n_paths, total_days = residuals.shape
    z_val = np.full((n_paths, total_days), np.nan, dtype=np.float64)
    ucl = np.full((n_paths, total_days), np.nan, dtype=np.float64)

    z_prev = np.zeros(n_paths, dtype=np.float64)
    for step, t in enumerate(range(first_test_day, total_days), start=1):
        z_curr = lam * residuals[:, t] + (1.0 - lam) * z_prev
        factor = np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * step)))
        z_val[:, t] = z_curr
        ucl[:, t] = l_mult * sigma_hat[:, t] * factor
        z_prev = z_curr

    return {"ewma": z_val, "ewma_ucl": ucl}

def compute_ewma_series_recursive_var(
    residuals: np.ndarray,
    sigma_hat: np.ndarray,
    first_test_day: int,
    lam: float = 0.2,
    l_mult: float = 3.0,
) -> Dict[str, np.ndarray]:
    """
    Compute recursive EWMA statistic Z_t with time-varying recursive variance:
        Z_t = lam * e_t + (1 - lam) * Z_{t-1},                 Z_{t0-1} = 0
        V_t = lam^2 * sigma_hat_t^2 + (1 - lam)^2 * V_{t-1},   V_{t0-1} = 0
        UCL_t = +l_mult * sqrt(V_t),  LCL_t = -UCL_t
    Handles NaN gaps defensively by resetting state if an observation is non-finite.
    """
    if not (0.0 < lam <= 1.0):
        raise ValueError("lam must lie in (0, 1].")
    if l_mult <= 0.0:
        raise ValueError("l_mult must be strictly positive.")

    n_paths, total_days = residuals.shape
    z_val = np.full((n_paths, total_days), np.nan, dtype=np.float64)
    var_val = np.full((n_paths, total_days), np.nan, dtype=np.float64)
    ucl = np.full((n_paths, total_days), np.nan, dtype=np.float64)
    lcl = np.full((n_paths, total_days), np.nan, dtype=np.float64)

    z_prev = np.zeros(n_paths, dtype=np.float64)
    v_prev = np.zeros(n_paths, dtype=np.float64)
    lam_sq = lam * lam
    one_m_lam = 1.0 - lam
    one_m_lam_sq = one_m_lam * one_m_lam

    for t in range(first_test_day, total_days):
        e_t = residuals[:, t]
        s_t = sigma_hat[:, t]
        valid = np.isfinite(e_t) & np.isfinite(s_t)

        z_curr = np.where(valid, lam * e_t + one_m_lam * z_prev, 0.0)
        v_curr = np.where(valid, lam_sq * (s_t * s_t) + one_m_lam_sq * v_prev, 0.0)
        lim = l_mult * np.sqrt(np.maximum(v_curr, 1e-24))

        z_val[:, t] = np.where(valid, z_curr, np.nan)
        var_val[:, t] = np.where(valid, v_curr, np.nan)
        ucl[:, t] = np.where(valid, lim, np.nan)
        lcl[:, t] = np.where(valid, -lim, np.nan)

        z_prev = z_curr
        v_prev = v_curr

    return {"ewma": z_val, "ewma_var": var_val, "ewma_ucl": ucl, "ewma_lcl": lcl}