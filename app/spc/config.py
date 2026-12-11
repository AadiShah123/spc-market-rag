from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class SPCCalibrationProfile:
    """Versioned, immutable SPC calibration profile (independent of BigQuery/env)."""

    calibration_version: str = "mc_v1_1_normal_iid"
    calibration_basis: str = "Synthetic Gaussian IID + 60d causal rolling OLS beta (seed=42)"
    oos_validation_seed: int = 20260401

    # I-MR baseline parameters
    estimator_kind: str = "winsor_mean"  # "winsor_mean" | "median"
    winsor_percentile: float = 95.0
    percentile_method: str = "linear"    # NumPy Hyndman & Fan Type 7
    beta_window: int = 60
    residual_window: int = 60            # Produces 59 lagged moving ranges

    # Frozen OOS-validated I-MR constants (mc_v1_1_normal_iid)
    d2_cal: float = 1.1022224227
    k_i_cal: float = 3.2060270529
    k_mr_cal: float = 4.4457484248       # Equivalent D4 = 4.0334403775

    # Frozen recursive-variance EWMA constants (OOS verified: 0.2735% FPR)
    ewma_lambda: float = 0.2
    ewma_l_cal: float = 3.185830

    # Standardized Nelson / Western Electric rules (Bundle A)
    nelson_r2_run_length: int = 9        # Nelson Rule 2: 9+ consecutive strictly same side
    nelson_r5_sigma: float = 2.0         # Nelson Rule 5 / WECO Rule 2: 2 of 3 beyond +/- 2.0 sigma
    nelson_r6_enabled: bool = False      # Nelson Rule 6 / WECO Rule 3: disabled by default
    nelson_r6_sigma: float = 1.0         # 4 of 5 beyond +/- 1.0 sigma (when enabled)

    # Institutional volume confirmation modifier
    vol_z_threshold: float = 2.5

    # Deterministic shock-episode grouping
    episode_max_gap_days: int = 2

    def validate(self) -> None:
        if self.beta_window < 20 or self.residual_window < 20:
            raise ValueError("beta_window and residual_window must be at least 20.")
        if self.estimator_kind not in {"winsor_mean", "median"}:
            raise ValueError(f"Unsupported estimator_kind: {self.estimator_kind}")
        if not (50.0 < self.winsor_percentile <= 100.0):
            raise ValueError(f"winsor_percentile must be in (50, 100]: {self.winsor_percentile}")
        if self.d2_cal <= 0 or self.k_i_cal <= 0 or self.k_mr_cal <= 0:
            raise ValueError("I-MR calibration constants must be strictly positive.")
        if not (0.0 < self.ewma_lambda <= 1.0) or self.ewma_l_cal <= 0:
            raise ValueError("EWMA lambda must be in (0, 1] and ewma_l_cal > 0.")
        if self.nelson_r2_run_length < 2 or self.episode_max_gap_days < 0:
            raise ValueError("Invalid pattern rule or episode grouping parameters.")

    @property
    def param_hash(self) -> str:
        raw = (
            f"{self.calibration_version}|{self.estimator_kind}|{self.winsor_percentile:g}|"
            f"{self.percentile_method}|bw={self.beta_window}|rw={self.residual_window}|"
            f"d2={self.d2_cal:.10f}|ki={self.k_i_cal:.10f}|kmr={self.k_mr_cal:.10f}|"
            f"lam={self.ewma_lambda:.4f}|el={self.ewma_l_cal:.6f}|"
            f"r2={self.nelson_r2_run_length}|r5={self.nelson_r5_sigma:.2f}|"
            f"r6={int(self.nelson_r6_enabled)}:{self.nelson_r6_sigma:.2f}|"
            f"vz={self.vol_z_threshold:.2f}|gap={self.episode_max_gap_days}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def to_metadata_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["param_hash"] = self.param_hash
        return data


MC_V1_1_NORMAL_IID = SPCCalibrationProfile()
MC_V1_1_NORMAL_IID.validate()

PROFILE_REGISTRY: Dict[str, SPCCalibrationProfile] = {
    MC_V1_1_NORMAL_IID.calibration_version: MC_V1_1_NORMAL_IID,
}


def get_profile(version: str = "mc_v1_1_normal_iid") -> SPCCalibrationProfile:
    if version not in PROFILE_REGISTRY:
        raise KeyError(f"Unknown SPC calibration profile: {version}")
    return PROFILE_REGISTRY[version]