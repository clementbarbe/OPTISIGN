"""Scanner and acquisition parameters."""

from __future__ import annotations

import dataclasses as dc


@dc.dataclass
class ScannerParams:
    """MRI scanner and acquisition configuration.

    Parameters
    ----------
    field_strength : float
        Magnetic field strength in Tesla (e.g. 3.0, 7.0).
    tr : float
        Repetition time in seconds.
    n_volumes : int
        Number of acquired volumes (time-points).
    oversampling : float
        Internal temporal resolution in seconds for convolution
        (e.g. 0.1 s gives 10× oversampling at TR = 1.0).
    """

    field_strength: float = 3.0
    tr: float = 2.0
    n_volumes: int = 300
    oversampling: float = 0.1

    # ── derived ──────────────────────────────────────────────────
    @property
    def total_duration(self) -> float:
        """Total scan duration in seconds."""
        return self.n_volumes * self.tr

    @property
    def n_bins(self) -> int:
        """Number of high-resolution time bins."""
        return int(round(self.total_duration / self.oversampling))

    @property
    def downsample_factor(self) -> int:
        """Ratio TR / oversampling."""
        return max(1, int(round(self.tr / self.oversampling)))

    def validate(self) -> None:
        """Raise ``ValueError`` on invalid parameter combinations."""
        if self.tr <= 0:
            raise ValueError(f"TR must be positive, got {self.tr}")
        if self.n_volumes < 10:
            raise ValueError(f"Need ≥10 volumes, got {self.n_volumes}")
        if self.oversampling <= 0 or self.oversampling > self.tr:
            raise ValueError(
                f"Oversampling ({self.oversampling}) must be in (0, TR]."
            )
        if self.field_strength not in (1.5, 3.0, 7.0, 9.4, 11.7):
            import warnings
            warnings.warn(
                f"Unusual field strength {self.field_strength} T — "
                "HRF presets may be inaccurate.",
                stacklevel=2,
            )