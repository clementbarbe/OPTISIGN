"""
Design matrix construction: high-resolution convolution → down-sampling.

Supports canonical HRF, temporal/dispersion derivatives, and
polynomial drift regressors.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from fmri_optimizer.core.types import DesignCandidate, Event
from fmri_optimizer.core.protocol import Protocol
from fmri_optimizer.hrf.models import HRFModel, get_hrf, TemporalDerivativeHRF, DispersionDerivativeHRF


class DesignMatrixBuilder:
    """Construct the full design matrix for a candidate.

    Parameters
    ----------
    protocol : Protocol
        Protocol specifying scanner, HRF, and drift parameters.
    """

    def __init__(self, protocol: Protocol) -> None:
        self.proto = protocol
        self._hrf = get_hrf(protocol.hrf_model)

    def build(self, candidate: DesignCandidate) -> DesignCandidate:
        """Populate *candidate* with design-matrix arrays and column names.

        Mutates the candidate in-place and returns it for chaining.

        Returns
        -------
        DesignCandidate
            Same object, with ``design_matrix``, ``condition_matrix``,
            ``column_names``, and ``high_res_matrix`` filled in.
        """
        p = self.proto
        sc = p.scanner
        n_cond = p.n_conditions
        n_tp = sc.n_volumes
        ter = sc.oversampling
        total_time = sc.total_duration
        n_bins = sc.n_bins
        ds = sc.downsample_factor

        # ── HRF kernels ─────────────────────────────────────────
        hrfs = self._build_hrf_set(ter)
        n_basis = len(hrfs)  # 1, 2, or 3

        # ── Stimulus matrix (high-resolution) ────────────────────
        X_hr = np.zeros((n_bins, n_cond))
        for ev in candidate.events:
            start_bin = int(round(ev.onset / ter))
            dur_bins = max(1, int(round(ev.duration / ter)))
            for b in range(start_bin, min(start_bin + dur_bins, n_bins)):
                X_hr[b, ev.condition_index] += ev.parametric_value

        # ── Convolve with each HRF kernel ────────────────────────
        n_cond_cols = n_cond * n_basis
        X_conv = np.zeros((n_bins, n_cond_cols))

        for ci in range(n_cond):
            for hi, (_, hrf_kernel) in enumerate(hrfs):
                col = ci * n_basis + hi
                X_conv[:, col] = np.convolve(
                    X_hr[:, ci], hrf_kernel
                )[:n_bins]

        # ── Down-sample to TR ────────────────────────────────────
        X_ds = X_conv[::ds, :][:n_tp, :]

        # ── Polynomial drift regressors ──────────────────────────
        t_norm = np.linspace(-1, 1, n_tp)
        polys = np.column_stack([
            t_norm ** i for i in range(p.polyfit_order + 1)
        ])

        # ── Assemble ─────────────────────────────────────────────
        X_full = np.column_stack([X_ds, polys])

        # ── Column names ─────────────────────────────────────────
        col_names: List[str] = []
        basis_labels = [""] + (["_td"] if n_basis >= 2 else []) + (["_dd"] if n_basis >= 3 else [])
        for ci in range(n_cond):
            for bl in basis_labels:
                col_names.append(f"{p.conditions[ci].name}{bl}")
        for i in range(p.polyfit_order + 1):
            col_names.append(f"poly_{i}")

        # ── Store ────────────────────────────────────────────────
        candidate.design_matrix = X_full
        candidate.condition_matrix = X_ds[:, :n_cond_cols]
        candidate.high_res_matrix = X_hr
        candidate.column_names = col_names

        return candidate

    # ── helpers ──────────────────────────────────────────────────

    def _build_hrf_set(self, ter: float) -> List[Tuple[str, np.ndarray]]:
        """Build list of (label, kernel_array) for the selected HRF config."""
        p = self.proto
        t_win = 32.0
        pre = 2.0

        _, h_main = self._hrf.kernel(ter, t_win, pre)
        hrfs = [("canonical", h_main)]

        if p.hrf_include_deriv_temp:
            td = TemporalDerivativeHRF(self._hrf)
            _, h_td = td.kernel(ter, t_win, pre)
            hrfs.append(("temporal_deriv", h_td))

        if p.hrf_include_deriv_disp:
            dd = DispersionDerivativeHRF(
                self._hrf if hasattr(self._hrf, '_a1') else None
            )
            _, h_dd = dd.kernel(ter, t_win, pre)
            hrfs.append(("dispersion_deriv", h_dd))

        return hrfs