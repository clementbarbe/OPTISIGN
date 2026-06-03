"""Collinearity diagnostics: correlation, VIF, condition number."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from fmri_optimizer.core.types import DesignCandidate


class CollinearityAnalyzer:
    """Compute collinearity diagnostics for a design.

    Parameters
    ----------
    condition_names : list[str]
        Labels for each condition column.
    n_basis : int
        Number of HRF basis columns per condition.
    """

    def __init__(
        self,
        condition_names: List[str],
        n_basis: int = 1,
    ) -> None:
        self.names = condition_names
        self.n_cond = len(condition_names)
        self.n_basis = n_basis

    def analyze(self, candidate: DesignCandidate) -> None:
        """Populate collinearity fields of ``candidate.metrics``.

        Mutates ``candidate.metrics`` in-place.
        """
        X = candidate.design_matrix
        if X is None:
            return

        m = candidate.metrics
        n_tp = X.shape[0]
        n_cond_cols = self.n_cond * self.n_basis

        # Canonical-only columns
        canon_idx = list(range(0, n_cond_cols, self.n_basis))
        X_cond = X[:, canon_idx]

        # ── Correlation matrix ───────────────────────────────────
        corr = np.corrcoef(X_cond.T)
        m.correlation_matrix = corr

        mask = ~np.eye(self.n_cond, dtype=bool)
        abs_corr = np.abs(corr[mask])
        m.max_abs_correlation = float(np.max(abs_corr)) if abs_corr.size else 0.0
        m.mean_abs_correlation = float(np.mean(abs_corr)) if abs_corr.size else 0.0

        # ── VIF ──────────────────────────────────────────────────
        vif: Dict[str, float] = {}
        for i in range(self.n_cond):
            others = [j for j in range(self.n_cond) if j != i]
            if not others:
                vif[self.names[i]] = 1.0
                continue
            X_o = np.column_stack([X_cond[:, others], np.ones(n_tp)])
            y = X_cond[:, i]
            beta, _, _, _ = np.linalg.lstsq(X_o, y, rcond=None)
            pred = X_o @ beta
            ss_res = np.sum((y - pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            vif[self.names[i]] = 1.0 / (1.0 - r2) if r2 < 1.0 else np.inf
        m.vif = vif
        m.max_vif = max(vif.values()) if vif else 0.0

        # ── Condition number ─────────────────────────────────────
        m.condition_number = float(np.linalg.cond(X))


def compute_transition_matrix(
    conditions: np.ndarray,
    n_cond: int,
) -> np.ndarray:
    """Count condition → condition transitions."""
    trans = np.zeros((n_cond, n_cond), dtype=int)
    for i in range(len(conditions) - 1):
        trans[conditions[i], conditions[i + 1]] += 1
    return trans