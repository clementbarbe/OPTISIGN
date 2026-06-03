"""
Statistical efficiency metrics for fMRI designs.

Implements A-optimality (detection power), estimation efficiency,
combined weighted efficiency, and per-contrast efficiency.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from fmri_optimizer.core.types import DesignCandidate, DesignMetrics
from fmri_optimizer.core.contrasts import Contrast


class EfficiencyCalculator:
    """Compute efficiency metrics for a design candidate.

    Parameters
    ----------
    n_conditions : int
        Number of experimental conditions.
    n_basis : int
        Number of HRF basis functions per condition (1, 2, or 3).
    contrasts : list[Contrast]
        List of contrasts to evaluate.
    weights : dict[str, float]
        ``{"detection": w_d, "estimation": w_e}`` for combined score.
    """

    def __init__(
        self,
        n_conditions: int,
        n_basis: int = 1,
        contrasts: Optional[List[Contrast]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.n_cond = n_conditions
        self.n_basis = n_basis
        self.n_cond_cols = n_conditions * n_basis
        self.contrasts = contrasts or []
        self.w_det = (weights or {}).get("detection", 0.5)
        self.w_est = (weights or {}).get("estimation", 0.5)

    def compute(self, candidate: DesignCandidate) -> DesignMetrics:
        """Compute all efficiency metrics and store in ``candidate.metrics``.

        Parameters
        ----------
        candidate : DesignCandidate
            Must have ``design_matrix`` already built.

        Returns
        -------
        DesignMetrics
        """
        X = candidate.design_matrix
        if X is None:
            raise ValueError("Design matrix not built — call DesignMatrixBuilder first.")

        m = DesignMetrics()

        try:
            XtX_inv = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            candidate.metrics = m
            return m

        cov = XtX_inv[:self.n_cond_cols, :self.n_cond_cols]

        # Use only canonical columns (first of each basis set) for main metrics
        canon_idx = list(range(0, self.n_cond_cols, self.n_basis))
        cov_canon = cov[np.ix_(canon_idx, canon_idx)]

        # ── Individual (A-optimality) ────────────────────────────
        ind_var = np.diag(cov_canon)
        m.individual_variance = ind_var
        m.individual_efficiency = 1.0 / ind_var
        m.efficiency_detection = 1.0 / np.trace(cov_canon)

        # ── Pairwise (differential) ──────────────────────────────
        pw_var: Dict[str, float] = {}
        pw_eff: Dict[str, float] = {}
        total_dv, n_pairs = 0.0, 0
        for i in range(self.n_cond):
            for j in range(i + 1, self.n_cond):
                v = cov_canon[i, i] + cov_canon[j, j] - 2 * cov_canon[i, j]
                key = f"C{i + 1}>C{j + 1}"
                pw_var[key] = v
                pw_eff[key] = 1.0 / v if v > 0 else 0.0
                total_dv += v
                n_pairs += 1

        m.pairwise_variance = pw_var
        m.pairwise_efficiency = pw_eff
        m.efficiency_estimation = n_pairs / total_dv if total_dv > 0 else 0.0

        # ── Combined ─────────────────────────────────────────────
        m.efficiency_combined = (
            self.w_det * m.efficiency_detection
            + self.w_est * m.efficiency_estimation
        )

        # ── Per-contrast efficiency ──────────────────────────────
        ce: Dict[str, float] = {}
        for con in self.contrasts:
            c_vec = con.as_array()
            if len(c_vec) == self.n_cond:
                var_c = float(c_vec @ cov_canon @ c_vec)
                ce[con.name] = 1.0 / var_c if var_c > 0 else 0.0
        m.contrast_efficiency = ce

        candidate.metrics = m
        return m