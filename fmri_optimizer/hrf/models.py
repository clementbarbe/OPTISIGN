"""
HRF model library.

Provides canonical double-gamma HRFs, field-strength variants,
temporal and dispersion derivatives, and a registry for look-up.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Type

import numpy as np
from scipy.stats import gamma as gamma_dist


# ════════════════════════════════════════════════════════════════════
#  Abstract base
# ════════════════════════════════════════════════════════════════════

class HRFModel(ABC):
    """Abstract base for all HRF models."""

    name: str = "abstract"

    @abstractmethod
    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the HRF at time-points *t* (seconds)."""

    def kernel(
        self,
        ter: float,
        t_window: float = 32.0,
        prestim: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(time, amplitude)`` arrays for convolution kernel.

        Parameters
        ----------
        ter : float
            Temporal resolution (seconds).
        t_window : float
            Total window length (seconds from -prestim).
        prestim : float
            Pre-stimulus padding (seconds).
        """
        t = np.arange(-prestim, t_window - prestim, ter)
        h = self.evaluate(t)
        h[t < 0] = 0.0
        peak = h.max()
        if peak > 0:
            h /= peak
        return t, h


# ════════════════════════════════════════════════════════════════════
#  Double-gamma implementations
# ════════════════════════════════════════════════════════════════════

class _DoubleGammaHRF(HRFModel):
    """Generic double-gamma HRF: h(t) = γ(a1) − c · γ(a2)."""

    def __init__(
        self,
        a1: float = 6.0,
        b1: float = 1.0,
        a2: float = 16.0,
        b2: float = 1.0,
        c: float = 1 / 6,
    ) -> None:
        self._a1 = a1
        self._b1 = b1
        self._a2 = a2
        self._b2 = b2
        self._c = c

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        h = (
            gamma_dist.pdf(t, self._a1, scale=self._b1)
            - self._c * gamma_dist.pdf(t, self._a2, scale=self._b2)
        )
        return h


class CanonicalHRF(_DoubleGammaHRF):
    """SPM canonical HRF (peak ≈ 6 s)."""

    name = "canonical"

    def __init__(self) -> None:
        super().__init__(a1=6.0, b1=1.0, a2=16.0, b2=1.0, c=1 / 6)


class BOLD7THRF(_DoubleGammaHRF):
    """7 T BOLD-optimised HRF (peak ≈ 5 s, sharper)."""

    name = "7T_BOLD"

    def __init__(self) -> None:
        super().__init__(a1=5.0, b1=1.0, a2=15.0, b2=1.0, c=1 / 6)


class VASOHRF(_DoubleGammaHRF):
    """7 T VASO CBV HRF (peak ≈ 6.5 s, reduced undershoot)."""

    name = "7T_VASO"

    def __init__(self) -> None:
        super().__init__(a1=6.5, b1=1.0, a2=18.0, b2=1.0, c=1 / 10)


# ════════════════════════════════════════════════════════════════════
#  Derivative models
# ════════════════════════════════════════════════════════════════════

class TemporalDerivativeHRF(HRFModel):
    """Temporal derivative of any base HRF (numerical dh/dt)."""

    name = "temporal_derivative"

    def __init__(self, base: Optional[HRFModel] = None) -> None:
        self._base = base or CanonicalHRF()

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        dt = 1e-4
        h_plus = self._base.evaluate(t + dt)
        h_minus = self._base.evaluate(t - dt)
        return (h_plus - h_minus) / (2 * dt)


class DispersionDerivativeHRF(HRFModel):
    """Dispersion derivative: partial derivative w.r.t. peak-width."""

    name = "dispersion_derivative"

    def __init__(self, base: Optional[_DoubleGammaHRF] = None) -> None:
        self._base = base or CanonicalHRF()

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        da = 0.01
        b = self._base
        h1 = _DoubleGammaHRF(b._a1 + da, b._b1, b._a2, b._b2, b._c).evaluate(t)
        h0 = b.evaluate(t)
        return (h1 - h0) / da


# ════════════════════════════════════════════════════════════════════
#  Registry
# ════════════════════════════════════════════════════════════════════

HRF_REGISTRY: Dict[str, Type[HRFModel]] = {
    "canonical": CanonicalHRF,
    "7T_BOLD": BOLD7THRF,
    "7T_VASO": VASOHRF,
    "temporal_derivative": TemporalDerivativeHRF,
    "dispersion_derivative": DispersionDerivativeHRF,
}


def get_hrf(name: str) -> HRFModel:
    """Instantiate an HRF model by name.

    Parameters
    ----------
    name : str
        Key in ``HRF_REGISTRY``.

    Returns
    -------
    HRFModel
        Instantiated model.

    Raises
    ------
    KeyError
        If *name* is not registered.
    """
    if name not in HRF_REGISTRY:
        available = ", ".join(HRF_REGISTRY)
        raise KeyError(f"Unknown HRF '{name}'. Available: {available}")
    return HRF_REGISTRY[name]()