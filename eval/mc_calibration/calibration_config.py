from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class CalibrationConfig:
    """Centralized, validated configuration for SPC Monte Carlo calibration."""

    seed: int = 42
    beta_window: int = 60
    residual_window: int = 60  # Produces exactly 59 moving ranges
    percentile_method: str = "linear"  # NumPy default (Hyndman & Fan Type 7)

    # Monte Carlo sample sizes
    n_sims_stage1: int = 10_000
    n_paths_stage2: int = 10_000
    eval_days_stage2: int = 60  # 10,000 * 60 = 600,000 causal daily tests
    n_paths_stage3: int = 5_000

    # Market model parameters for chronological rolling OLS simulation
    true_beta: float = 1.2
    sigma_market: float = 0.010
    sigma_residual: float = 0.015

    # Target false-alarm rates (classic 3-sigma two-sided Gaussian equivalent)
    target_alpha_i: float = 0.0027
    target_alpha_mr: float = 0.0027

    # EWMA parameters for Stage 3 drift evaluation
    ewma_lambda: float = 0.2
    ewma_l: float = 3.0

    # Candidate Winsorization percentiles (100.0 = ordinary unmodified Mean MR)
    winsor_percentiles: Tuple[float, ...] = (90.0, 95.0, 97.5, 99.0, 100.0)

    # Scenario grids
    student_t_dfs: Tuple[int, ...] = (4, 5, 8)
    ar1_phis: Tuple[float, ...] = (-0.2, 0.2, 0.4)
    garch_alpha: float = 0.08
    garch_beta: float = 0.88
    regime_multiplier: float = 2.0
    bootstrap_block_len: int = 5
    bootstrap_ticker: str = "NVDA"

    # Stage 3 anomaly grids
    shock_magnitudes: Tuple[float, ...] = (-6.0, -4.0, -3.0, 3.0, 4.0, 6.0)
    drift_magnitudes: Tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
    drift_horizon: int = 40
    masking_initial_shock: float = 6.0
    masking_followup_shock: float = 3.5
    masking_gap_days: int = 10

    output_dir: Path = field(default_factory=lambda: Path("eval/mc_calibration/mc_outputs"))

    def validate(self) -> None:
        if self.beta_window < 20 or self.residual_window < 20:
            raise ValueError("Rolling windows must be at least 20 trading days.")
        if self.n_sims_stage1 < 100 or self.n_paths_stage2 < 100 or self.n_paths_stage3 < 100:
            raise ValueError("Monte Carlo sample sizes must be at least 100.")
        if not (0.0 < self.target_alpha_i < 0.25 and 0.0 < self.target_alpha_mr < 0.25):
            raise ValueError("Target false-alarm rates must lie in (0, 0.25).")
        if self.garch_alpha + self.garch_beta >= 1.0:
            raise ValueError("GARCH(1,1) requires alpha + beta < 1.")
        for p in self.winsor_percentiles:
            if not (50.0 < p <= 100.0):
                raise ValueError(f"Invalid Winsorization percentile: {p}")
        for df in self.student_t_dfs:
            if df <= 2:
                raise ValueError(f"Student-t df must exceed 2: {df}")
        for phi in self.ar1_phis:
            if abs(phi) >= 1.0:
                raise ValueError(f"AR(1) phi must satisfy |phi| < 1: {phi}")