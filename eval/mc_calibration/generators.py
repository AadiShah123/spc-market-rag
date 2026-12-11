from __future__ import annotations

import numpy as np


def generate_normal_residuals(
    rng: np.random.Generator, n_paths: int, n_steps: int, sigma: float = 1.0
) -> np.ndarray:
    """Scenario A: Ideal i.i.d. Normal residuals."""
    return rng.normal(loc=0.0, scale=sigma, size=(n_paths, n_steps))


def generate_student_t_residuals(
    rng: np.random.Generator, n_paths: int, n_steps: int, df: int = 5, sigma: float = 1.0
) -> np.ndarray:
    """Scenario B: Standardized Student-t residuals with exact marginal variance sigma^2."""
    if df <= 2:
        raise ValueError("df must be > 2 for finite variance.")
    raw = rng.standard_t(df=df, size=(n_paths, n_steps))
    return raw * (sigma * np.sqrt((df - 2.0) / df))


def generate_ar1_residuals(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    phi: float = 0.2,
    sigma: float = 1.0,
    burn_in: int = 100,
) -> np.ndarray:
    """Scenario C: Stationary AR(1) residuals with exact marginal variance sigma^2."""
    if abs(phi) >= 1.0:
        raise ValueError("AR(1) phi must satisfy |phi| < 1.")
    total = n_steps + burn_in
    innov = rng.normal(0.0, sigma * np.sqrt(1.0 - phi ** 2), size=(n_paths, total))
    out = np.empty((n_paths, total), dtype=np.float64)
    out[:, 0] = rng.normal(0.0, sigma, size=n_paths)
    for t in range(1, total):
        out[:, t] = phi * out[:, t - 1] + innov[:, t]
    return out[:, burn_in:]


def generate_garch11_residuals(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    sigma: float = 1.0,
    alpha: float = 0.08,
    beta: float = 0.88,
    burn_in: int = 150,
) -> np.ndarray:
    """Scenario D: Covariance-stationary GARCH(1,1) with unconditional std = sigma."""
    if alpha + beta >= 1.0:
        raise ValueError("GARCH(1,1) requires alpha + beta < 1.")
    total = n_steps + burn_in
    omega = (sigma ** 2) * (1.0 - alpha - beta)
    z = rng.standard_normal(size=(n_paths, total))
    eps = np.empty((n_paths, total), dtype=np.float64)
    var_t = np.full(n_paths, sigma ** 2, dtype=np.float64)
    for t in range(total):
        eps[:, t] = np.sqrt(var_t) * z[:, t]
        var_t = omega + alpha * (eps[:, t] ** 2) + beta * var_t
    return eps[:, burn_in:]


def generate_regime_change_residuals(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    change_idx: int,
    sigma_pre: float = 1.0,
    multiplier: float = 2.0,
) -> np.ndarray:
    """Scenario E: Persistent volatility step change from sigma_pre to multiplier * sigma_pre."""
    if not (0 < change_idx < n_steps):
        raise ValueError("change_idx must lie strictly inside (0, n_steps).")
    eps = rng.normal(0.0, sigma_pre, size=(n_paths, n_steps))
    eps[:, change_idx:] *= multiplier
    return eps


def generate_moving_block_bootstrap(
    rng: np.random.Generator,
    historical_residuals: np.ndarray,
    n_paths: int,
    n_steps: int,
    block_len: int = 5,
) -> np.ndarray:
    """Scenario F: Circular Moving Block Bootstrap preserving real equity tail/cluster structure."""
    hist = np.asarray(historical_residuals, dtype=np.float64)
    hist = hist[np.isfinite(hist)]
    if hist.size < max(block_len * 4, 60):
        raise ValueError("historical_residuals must contain at least max(4*block_len, 60) finite points.")

    n_blocks = int(np.ceil(n_steps / block_len))
    starts = rng.integers(0, hist.size, size=(n_paths, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    indices = (starts[:, :, None] + offsets) % hist.size
    return hist[indices].reshape(n_paths, n_blocks * block_len)[:, :n_steps]


def simulate_market_and_stock(
    rng: np.random.Generator, eps: np.ndarray, true_beta: float, sigma_market: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generate benchmark returns r_m and market-coupled stock returns r_s = beta * r_m + eps."""
    r_market = rng.normal(0.0, sigma_market, size=eps.shape)
    r_stock = true_beta * r_market + eps
    return r_stock, r_market