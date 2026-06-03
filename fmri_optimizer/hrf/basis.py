"""Basis-set HRF models (FIR and Fourier)."""

from __future__ import annotations

import numpy as np


class FIRBasis:
    """Finite Impulse Response basis set.

    Creates *n_basis* delta functions spaced *dt* apart starting at
    stimulus onset, allowing non-parametric estimation of the
    hemodynamic response.

    Parameters
    ----------
    n_basis : int
        Number of FIR time-bins (e.g. 12 for 24 s at dt = 2).
    dt : float
        Width of each FIR bin in seconds (typically equal to TR).
    """

    name = "FIR"

    def __init__(self, n_basis: int = 12, dt: float = 2.0) -> None:
        self.n_basis = n_basis
        self.dt = dt

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Return shape (len(t), n_basis) — one column per lag."""
        basis = np.zeros((len(t), self.n_basis))
        for k in range(self.n_basis):
            lo = k * self.dt
            hi = (k + 1) * self.dt
            basis[:, k] = ((t >= lo) & (t < hi)).astype(float)
        return basis


class FourierBasis:
    """Fourier basis set for flexible HRF estimation.

    Parameters
    ----------
    n_harmonics : int
        Number of sine/cosine pairs (total columns = 1 + 2 * n_harmonics).
    t_window : float
        Window duration in seconds.
    """

    name = "Fourier"

    def __init__(self, n_harmonics: int = 3, t_window: float = 32.0) -> None:
        self.n_harmonics = n_harmonics
        self.t_window = t_window

    @property
    def n_basis(self) -> int:
        return 1 + 2 * self.n_harmonics

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Return shape (len(t), n_basis)."""
        cols = [np.ones_like(t)]
        for k in range(1, self.n_harmonics + 1):
            w = 2 * np.pi * k / self.t_window
            cols.append(np.sin(w * t))
            cols.append(np.cos(w * t))
        basis = np.column_stack(cols)
        # Zero out pre-stimulus
        basis[t < 0] = 0.0
        return basis