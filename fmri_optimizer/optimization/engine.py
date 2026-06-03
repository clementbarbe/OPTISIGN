"""
High-level optimisation engine.

Orchestrates strategy selection, execution, and result aggregation.
Fully reusable: calling ``run()`` multiple times always works.
"""

from __future__ import annotations

import dataclasses as dc
import time
from typing import Callable, Dict, List, Optional

from fmri_optimizer.core.types import DesignCandidate
from fmri_optimizer.core.protocol import Protocol
from fmri_optimizer.optimization.strategies import (
    OptimizationStrategy,
    ProgressCallback,
    RandomSearchStrategy,
    GeneticStrategy,
    SimulatedAnnealingStrategy,
)


@dc.dataclass
class OptimizationResult:
    """Container for optimisation outcomes."""

    candidates: List[DesignCandidate]
    elapsed_seconds: float = 0.0
    n_evaluated: int = 0
    convergence_history: List[float] = dc.field(default_factory=list)
    auto_mode_used: bool = False
    best_event_count: Optional[int] = None

    def best(self) -> DesignCandidate:
        """Return the highest-scoring candidate."""
        if not self.candidates:
            raise RuntimeError("No candidates in result.")
        return max(
            self.candidates,
            key=lambda c: c.metrics.efficiency_combined,
        )


class OptimizationEngine:
    """Top-level optimisation facade.

    Parameters
    ----------
    protocol : Protocol
        Full experimental protocol.
    strategy : str
        ``"random"`` | ``"genetic"`` | ``"annealing"``.
    n_iterations : int
        Number of iterations (generations for GA, steps for SA).
    population_size : int
        Population size (GA only).
    n_keep : int
        Number of best candidates to retain.
    weights : dict
        ``{"detection": w, "estimation": w}``.
    seed : int, optional
        Master RNG seed.
    """

    def __init__(
        self,
        protocol: Protocol,
        strategy: str = "random",
        n_iterations: int = 10_000,
        population_size: int = 60,
        n_keep: int = 5,
        weights: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.protocol = protocol
        self.strategy_name = strategy
        self.n_iter = n_iterations
        self.pop_size = population_size
        self.n_keep = n_keep
        self.weights = weights or {"detection": 0.5, "estimation": 0.5}
        self.seed = seed
        self._strategy: Optional[OptimizationStrategy] = None

    def run(
        self,
        verbose: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        """Execute the optimisation.

        Can be called multiple times — creates a fresh strategy each time.

        Parameters
        ----------
        verbose : bool
            Print progress to stdout.
        progress_callback : callable, optional
            ``(iter, total, best_score, n_valid, status_msg) → None``.

        Returns
        -------
        OptimizationResult
        """
        self.protocol.validate()

        history: List[float] = []

        def _progress(
            it: int, total: int, best: float, n_valid: int, msg: str = "",
        ) -> None:
            history.append(best)
            if verbose:
                pct = it / max(total, 1) * 100
                print(
                    f"  [{it:>7d}/{total}] ({pct:5.1f}%)  "
                    f"best={best:.6f}  valid={n_valid}  {msg}"
                )
            if progress_callback:
                progress_callback(it, total, best, n_valid, msg)

        # ── Create a FRESH strategy each time ────────────────────
        base_kwargs = dict(
            protocol=self.protocol,
            n_iterations=self.n_iter,
            n_keep=self.n_keep,
            weights=self.weights,
            seed=self.seed,
        )

        if self.strategy_name == "genetic":
            strat = GeneticStrategy(
                population_size=self.pop_size, **base_kwargs
            )
        elif self.strategy_name == "annealing":
            strat = SimulatedAnnealingStrategy(**base_kwargs)
        else:
            strat = RandomSearchStrategy(**base_kwargs)

        self._strategy = strat

        is_auto = self.protocol.constraints.is_auto

        if verbose:
            mode_str = "AUTO (sweep)" if is_auto else "MANUAL (fixed)"
            print(f"\n{'═' * 60}")
            print(f"  Strategy:   {self.strategy_name}")
            print(f"  Mode:       {mode_str}")
            print(f"  Iterations: {self.n_iter}")
            w_d = self.weights.get("detection", 0.5)
            w_e = self.weights.get("estimation", 0.5)
            print(f"  Weights:    det={w_d:.0%} est={w_e:.0%}")
            if is_auto:
                lo, hi, step = self.protocol.feasible_event_range()
                print(f"  Auto range: [{lo}, {hi}] step={step}")
            print(f"{'═' * 60}\n")

        t0 = time.time()
        candidates = strat.run(progress=_progress)
        elapsed = time.time() - t0

        # Determine best event count if AUTO
        best_n: Optional[int] = None
        if is_auto and candidates:
            best_n = candidates[0].n_events // self.protocol.n_conditions

        if verbose:
            print(
                f"\n  ✓ Done in {elapsed:.1f}s — "
                f"{len(candidates)} candidates retained."
            )
            if is_auto and best_n:
                print(f"  Best event count per condition: {best_n}")
            print()

        # Clean up reference (allow GC)
        self._strategy = None

        return OptimizationResult(
            candidates=candidates,
            elapsed_seconds=elapsed,
            n_evaluated=self.n_iter,
            convergence_history=history,
            auto_mode_used=is_auto,
            best_event_count=best_n,
        )

    def cancel(self) -> None:
        """Request cancellation of a running optimisation."""
        if self._strategy is not None:
            self._strategy.cancel()