"""Contrast vector definitions."""

from __future__ import annotations

import dataclasses as dc
from typing import List

import numpy as np


@dc.dataclass(frozen=True, slots=True)
class Contrast:
    """A single linear contrast vector.

    Parameters
    ----------
    name : str
        Human-readable label (e.g. ``"D1 > D2"``).
    vector : tuple[float, ...]
        Weights for each condition column.
    """

    name: str
    vector: tuple

    @staticmethod
    def pairwise_all(n_cond: int) -> List[Contrast]:
        """Generate all pairwise difference contrasts."""
        contrasts: List[Contrast] = []
        for i in range(n_cond):
            for j in range(i + 1, n_cond):
                v = [0.0] * n_cond
                v[i] = 1.0
                v[j] = -1.0
                contrasts.append(Contrast(
                    name=f"C{i + 1}>C{j + 1}",
                    vector=tuple(v),
                ))
        return contrasts

    @staticmethod
    def each_vs_baseline(n_cond: int) -> List[Contrast]:
        """Each condition versus implicit baseline."""
        contrasts: List[Contrast] = []
        for i in range(n_cond):
            v = [0.0] * n_cond
            v[i] = 1.0
            contrasts.append(Contrast(
                name=f"C{i + 1}>Baseline",
                vector=tuple(v),
            ))
        return contrasts

    @staticmethod
    def mean_activation(n_cond: int) -> Contrast:
        """Average activation across all conditions."""
        v = tuple(1.0 / n_cond for _ in range(n_cond))
        return Contrast(name="MeanActivation", vector=v)

    def as_array(self) -> np.ndarray:
        return np.array(self.vector, dtype=np.float64)