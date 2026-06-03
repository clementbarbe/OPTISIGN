"""Statistical power and minimum detectable effect (MDE) estimation."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.stats import norm

from fmri_optimizer.core.types import DesignCandidate


class PowerAnalyzer:
    """Compute MDE and power estimates.

    Parameters
    ----------
    alpha : float
        Significance level (two-tailed).
    target_power : float
        Target power level for MDE computation.
    """

    def __init__(self, alpha: float = 0.05, target_power: float = 0.80) -> None:
        self.alpha = alpha
        self.target_power = target_power
        self.z_alpha = norm.ppf(1 - alpha / 2)
        self.z_beta = norm.ppf(target_power)

    def compute(
        self,
        candidate: DesignCandidate,
        sigma_noise: float = 1.5,
        typical_effect: float = 1.0,
    ) -> None:
        """Populate power fields of ``candidate.metrics``.

        Parameters
        ----------
        sigma_noise : float
            Noise standard deviation (% BOLD signal).
        typical_effect : float
            Expected effect size (% BOLD signal).
        """
        m = candidate.metrics
        if m.individual_variance is None:
            return

        mean_ind_var = float(np.mean(m.individual_variance))
        se_ind = np.sqrt(mean_ind_var) * sigma_noise

        pw_vars = list(m.pairwise_variance.values()) if m.pairwise_variance else [0]
        mean_diff_var = float(np.mean(pw_vars))
        se_diff = np.sqrt(mean_diff_var) * sigma_noise

        # MDE at target power
        m.mde_individual = (self.z_alpha + self.z_beta) * se_ind
        m.mde_differential = (self.z_alpha + self.z_beta) * se_diff

        # Power for typical effect
        if se_ind > 0:
            z_pow = typical_effect / se_ind - self.z_alpha
            m.power_individual = float(norm.cdf(z_pow) * 100)
        if se_diff > 0:
            z_pow = typical_effect / se_diff - self.z_alpha
            m.power_differential = float(norm.cdf(z_pow) * 100)

    def compute_roi_table(
        self,
        candidate: DesignCandidate,
        roi_configs: Dict[str, Dict[str, float]],
    ) -> Dict[str, Dict[str, float]]:
        """Compute MDE/power for multiple ROIs.

        Parameters
        ----------
        roi_configs : dict
            ``{roi_name: {"sigma": ..., "effect": ...}, ...}``

        Returns
        -------
        dict
            Nested dict of MDE / power per ROI.
        """
        m = candidate.metrics
        if m.individual_variance is None:
            return {}

        mean_iv = float(np.mean(m.individual_variance))
        pw_vars = list(m.pairwise_variance.values()) if m.pairwise_variance else [0]
        mean_dv = float(np.mean(pw_vars))

        results: Dict[str, Dict[str, float]] = {}
        for name, cfg in roi_configs.items():
            sig = cfg.get("sigma", 1.5)
            eff = cfg.get("effect", 1.0)

            se_i = np.sqrt(mean_iv) * sig
            se_d = np.sqrt(mean_dv) * sig

            mde_i = (self.z_alpha + self.z_beta) * se_i
            mde_d = (self.z_alpha + self.z_beta) * se_d

            pow_i = norm.cdf(eff / se_i - self.z_alpha) * 100 if se_i > 0 else 0
            pow_d = norm.cdf(eff / se_d - self.z_alpha) * 100 if se_d > 0 else 0

            results[name] = {
                "mde_individual": mde_i,
                "mde_differential": mde_d,
                "power_individual": pow_i,
                "power_differential": pow_d,
            }
        return results