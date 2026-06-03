"""
Optimisation strategies: random search, genetic algorithm,
simulated annealing — all supporting MANUAL and AUTO event-count modes.

In AUTO mode each strategy wraps an outer loop that sweeps over
candidate event-counts, running the inner optimiser for each count
and retaining the globally best candidates.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from fmri_optimizer.core.types import DesignCandidate, Event
from fmri_optimizer.core.protocol import Protocol
from fmri_optimizer.design.generator import DesignGenerator
from fmri_optimizer.design.matrix import DesignMatrixBuilder
from fmri_optimizer.metrics.efficiency import EfficiencyCalculator
from fmri_optimizer.metrics.collinearity import CollinearityAnalyzer
from fmri_optimizer.optimization.objectives import penalized_efficiency


# ════════════════════════════════════════════════════════════════════
#  Types
# ════════════════════════════════════════════════════════════════════

ProgressCallback = Callable[[int, int, float, int, str], None]
"""(iteration, total, best_score, n_valid, status_msg) → None"""


# ════════════════════════════════════════════════════════════════════
#  Abstract base
# ════════════════════════════════════════════════════════════════════

class OptimizationStrategy(ABC):
    """Base class for all optimisation strategies."""

    def __init__(
        self,
        protocol: Protocol,
        n_iterations: int,
        n_keep: int,
        weights: Dict[str, float],
        seed: Optional[int],
    ) -> None:
        self.proto = protocol
        self.n_iter = n_iterations
        self.n_keep = n_keep
        self.weights = weights
        self.base_seed = seed

        self.generator = DesignGenerator(protocol)
        self._n_basis = (
            1
            + int(protocol.hrf_include_deriv_temp)
            + int(protocol.hrf_include_deriv_disp)
        )
        self.builder = DesignMatrixBuilder(protocol)
        self.efficiency = EfficiencyCalculator(
            protocol.n_conditions, self._n_basis, protocol.contrasts, weights,
        )
        self.collinearity = CollinearityAnalyzer(
            protocol.condition_names, self._n_basis,
        )
        self._cancelled = False

    def cancel(self) -> None:
        """Request graceful cancellation."""
        self._cancelled = True

    def reset(self) -> None:
        """Allow the strategy to be used again after cancellation."""
        self._cancelled = False

    def _evaluate(
        self,
        candidate: DesignCandidate,
        override_n: Optional[int] = None,
    ) -> float:
        """Build matrix, compute metrics, return scalar score."""
        self.builder.build(candidate)
        self.efficiency.compute(candidate)
        self.collinearity.analyze(candidate)
        self._compute_isi_stats(candidate)
        return penalized_efficiency(candidate, self.weights)

    def _compute_isi_stats(self, cand: DesignCandidate) -> None:
        m = cand.metrics
        durations = self.proto.durations
        isi = cand.true_isi_array(durations)
        if len(isi) > 0:
            m.isi_array = isi
            m.isi_mean = float(np.mean(isi))
            m.isi_std = float(np.std(isi))
            m.isi_min = float(np.min(isi))
            m.isi_max = float(np.max(isi))

        conds = cand.conditions_array()
        m.n_consecutive_repeats = int(
            sum(1 for i in range(len(conds) - 1) if conds[i] == conds[i + 1])
        )

    @abstractmethod
    def run(
        self,
        progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        """Execute the optimisation and return the best candidates."""


# ════════════════════════════════════════════════════════════════════
#  AUTO-mode wrapper
# ════════════════════════════════════════════════════════════════════

class _AutoModeMixin:
    """Mixin that wraps any strategy with an outer event-count sweep."""

    def _run_auto(
        self: OptimizationStrategy,
        inner_run: Callable[[Optional[int], Optional[ProgressCallback]], List[DesignCandidate]],
        progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        """Sweep event counts and run inner optimiser for each.

        Parameters
        ----------
        inner_run : callable
            ``(override_n, progress) → list[DesignCandidate]``
        """
        lo, hi, step = self.proto.feasible_event_range()
        counts = list(range(lo, hi + 1, step))
        if not counts:
            counts = [lo]

        global_best: List[Tuple[float, DesignCandidate]] = []
        total_steps = len(counts)

        for ci, n_ev in enumerate(counts):
            if self._cancelled:
                break

            def _wrapped_progress(
                it: int, total: int, best: float, nv: int, msg: str = "",
            ) -> None:
                overall_pct = (ci / total_steps) + (it / total) / total_steps
                status = f"[AUTO n={n_ev}] {msg}"
                if progress:
                    progress(
                        int(overall_pct * self.n_iter),
                        self.n_iter,
                        global_best[0][0] if global_best else best,
                        nv,
                        status,
                    )

            candidates = inner_run(n_ev, _wrapped_progress)

            for cand in candidates:
                score = cand.metrics.efficiency_combined
                if len(global_best) < self.n_keep:
                    global_best.append((score, cand))
                    global_best.sort(key=lambda x: -x[0])
                elif score > global_best[-1][0]:
                    global_best[-1] = (score, cand)
                    global_best.sort(key=lambda x: -x[0])

        return [c for _, c in global_best]


# ════════════════════════════════════════════════════════════════════
#  Random search
# ════════════════════════════════════════════════════════════════════

class RandomSearchStrategy(OptimizationStrategy, _AutoModeMixin):
    """Pure random search: generate N candidates, keep the best K."""

    def run(
        self, progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        if self.base_seed is not None:
            np.random.seed(self.base_seed)

        if self.proto.constraints.is_auto:
            return self._run_auto(self._inner_run, progress)

        return self._inner_run(override_n=None, progress=progress)

    def _inner_run(
        self,
        override_n: Optional[int],
        progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        best: List[Tuple[float, DesignCandidate]] = []
        n_valid = 0

        # In AUTO mode, distribute iterations evenly across counts
        iters = self.n_iter
        if self.proto.constraints.is_auto:
            lo, hi, step = self.proto.feasible_event_range()
            n_counts = max(1, len(range(lo, hi + 1, step)))
            iters = max(50, self.n_iter // n_counts)

        for i in range(iters):
            if self._cancelled:
                break
            try:
                cand = self.generator.generate(override_n=override_n)
                score = self._evaluate(cand)
                if score <= 0:
                    continue
                n_valid += 1
                cand.seed = i

                if len(best) < self.n_keep:
                    best.append((score, cand))
                    best.sort(key=lambda x: -x[0])
                elif score > best[-1][0]:
                    best[-1] = (score, cand)
                    best.sort(key=lambda x: -x[0])

            except Exception:
                continue

            if progress and (i + 1) % max(1, iters // 50) == 0:
                top = best[0][0] if best else 0.0
                n_str = f"n={override_n}" if override_n else "manual"
                progress(i + 1, iters, top, n_valid, n_str)

        return [c for _, c in best]


# ════════════════════════════════════════════════════════════════════
#  Genetic algorithm
# ════════════════════════════════════════════════════════════════════

class GeneticStrategy(OptimizationStrategy, _AutoModeMixin):
    """Genetic algorithm with tournament selection, crossover, mutation."""

    def __init__(self, population_size: int = 60, **kwargs) -> None:
        super().__init__(**kwargs)
        self.pop_size = population_size
        self.elite_frac = 0.10
        self.mutation_rate = 0.15
        self.crossover_rate = 0.70
        self.tournament_size = 3

    def run(
        self, progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        if self.base_seed is not None:
            np.random.seed(self.base_seed)

        if self.proto.constraints.is_auto:
            return self._run_auto(self._inner_run, progress)

        return self._inner_run(override_n=None, progress=progress)

    def _inner_run(
        self,
        override_n: Optional[int],
        progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        # ── Initialise population ────────────────────────────────
        pop: List[Tuple[float, DesignCandidate]] = []
        attempts = 0
        while len(pop) < self.pop_size and attempts < self.pop_size * 10:
            if self._cancelled:
                break
            attempts += 1
            try:
                cand = self.generator.generate(override_n=override_n)
                score = self._evaluate(cand)
                if score > 0:
                    pop.append((score, cand))
            except Exception:
                continue
        pop.sort(key=lambda x: -x[0])

        # In AUTO mode, reduce generations per count
        n_gen = self.n_iter
        if self.proto.constraints.is_auto:
            lo, hi, step = self.proto.feasible_event_range()
            n_counts = max(1, len(range(lo, hi + 1, step)))
            n_gen = max(10, self.n_iter // n_counts)

        n_elite = max(1, int(self.pop_size * self.elite_frac))

        for gen in range(n_gen):
            if self._cancelled:
                break

            new_pop: List[Tuple[float, DesignCandidate]] = []
            new_pop.extend(pop[:n_elite])

            while len(new_pop) < self.pop_size:
                if self._cancelled:
                    break
                p1 = self._tournament(pop)
                p2 = self._tournament(pop)

                if np.random.random() < self.crossover_rate:
                    child = self._crossover(p1, p2)
                else:
                    child = copy.deepcopy(p1)

                if np.random.random() < self.mutation_rate:
                    child = self._mutate(child)

                try:
                    score = self._evaluate(child)
                    if score > 0:
                        new_pop.append((score, child))
                except Exception:
                    continue

            new_pop.sort(key=lambda x: -x[0])
            pop = new_pop[:self.pop_size]

            if progress and (gen + 1) % max(1, n_gen // 50) == 0:
                n_str = f"n={override_n}" if override_n else "manual"
                progress(gen + 1, n_gen, pop[0][0], len(pop), n_str)

        return [c for _, c in pop[:self.n_keep]]

    def _tournament(
        self, pop: List[Tuple[float, DesignCandidate]],
    ) -> DesignCandidate:
        indices = np.random.choice(
            len(pop), size=min(self.tournament_size, len(pop)), replace=False
        )
        best_idx = max(indices, key=lambda i: pop[i][0])
        return copy.deepcopy(pop[best_idx][1])

    def _crossover(
        self, p1: DesignCandidate, p2: DesignCandidate,
    ) -> DesignCandidate:
        ev1 = p1.sorted_events
        ev2 = p2.sorted_events
        n = min(len(ev1), len(ev2))
        if n < 3:
            return p1

        pt1, pt2 = sorted(np.random.choice(n, 2, replace=False))
        child_events: List[Event] = []
        for i in range(n):
            src = ev2[i] if pt1 <= i < pt2 else ev1[i]
            ref = ev1[i]
            child_events.append(Event(
                onset=ref.onset,
                condition_index=src.condition_index,
                duration=src.duration,
                parametric_value=src.parametric_value,
            ))
        return DesignCandidate(events=child_events)

    def _mutate(self, cand: DesignCandidate) -> DesignCandidate:
        events = list(cand.events)
        if len(events) < 2:
            return cand

        if np.random.random() < 0.5:
            i, j = np.random.choice(len(events), 2, replace=False)
            ei, ej = events[i], events[j]
            events[i] = Event(ei.onset, ej.condition_index, ej.duration, ei.parametric_value)
            events[j] = Event(ej.onset, ei.condition_index, ei.duration, ej.parametric_value)
        else:
            i = np.random.randint(len(events))
            e = events[i]
            shift = np.random.normal(0, 1.0)
            new_onset = max(0, e.onset + shift)
            events[i] = Event(new_onset, e.condition_index, e.duration, e.parametric_value)

        return DesignCandidate(events=events)


# ════════════════════════════════════════════════════════════════════
#  Simulated annealing
# ════════════════════════════════════════════════════════════════════

class SimulatedAnnealingStrategy(OptimizationStrategy, _AutoModeMixin):
    """Simulated annealing with exponential cooling schedule."""

    def __init__(
        self,
        t_initial: float = 1.0,
        t_final: float = 0.001,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.t_initial = t_initial
        self.t_final = t_final

    def run(
        self, progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        if self.base_seed is not None:
            np.random.seed(self.base_seed)

        if self.proto.constraints.is_auto:
            return self._run_auto(self._inner_run, progress)

        return self._inner_run(override_n=None, progress=progress)

    def _inner_run(
        self,
        override_n: Optional[int],
        progress: Optional[ProgressCallback] = None,
    ) -> List[DesignCandidate]:
        # In AUTO mode, reduce steps per count
        n_steps = self.n_iter
        if self.proto.constraints.is_auto:
            lo, hi, step = self.proto.feasible_event_range()
            n_counts = max(1, len(range(lo, hi + 1, step)))
            n_steps = max(100, self.n_iter // n_counts)

        current = self.generator.generate(override_n=override_n)
        current_score = self._evaluate(current)
        best = copy.deepcopy(current)
        best_score = current_score

        alpha = (self.t_final / self.t_initial) ** (1.0 / max(n_steps, 1))
        temp = self.t_initial

        history: List[Tuple[float, DesignCandidate]] = [
            (best_score, copy.deepcopy(best))
        ]

        for i in range(n_steps):
            if self._cancelled:
                break

            neighbor = self._perturb(current)
            try:
                neighbor_score = self._evaluate(neighbor)
            except Exception:
                temp *= alpha
                continue

            delta = neighbor_score - current_score

            if delta > 0 or np.random.random() < math.exp(
                delta / max(temp, 1e-12)
            ):
                current = neighbor
                current_score = neighbor_score

                if current_score > best_score:
                    best = copy.deepcopy(current)
                    best_score = current_score

                    if len(history) < self.n_keep:
                        history.append((best_score, copy.deepcopy(best)))
                    else:
                        history[-1] = (best_score, copy.deepcopy(best))
                    history.sort(key=lambda x: -x[0])

            temp *= alpha

            if progress and (i + 1) % max(1, n_steps // 50) == 0:
                n_str = f"n={override_n}" if override_n else "manual"
                progress(i + 1, n_steps, best_score, i + 1, n_str)

        while len(history) < self.n_keep:
            try:
                c = self.generator.generate(override_n=override_n)
                s = self._evaluate(c)
                history.append((s, c))
            except Exception:
                break

        history.sort(key=lambda x: -x[0])
        return [c for _, c in history[:self.n_keep]]

    def _perturb(self, cand: DesignCandidate) -> DesignCandidate:
        events = list(cand.events)
        if len(events) < 2:
            return cand

        choice = np.random.random()
        if choice < 0.4:
            i, j = np.random.choice(len(events), 2, replace=False)
            ei, ej = events[i], events[j]
            events[i] = Event(
                ei.onset, ej.condition_index, ej.duration, ei.parametric_value,
            )
            events[j] = Event(
                ej.onset, ei.condition_index, ei.duration, ej.parametric_value,
            )
        elif choice < 0.7:
            i = np.random.randint(len(events))
            e = events[i]
            shift = np.random.normal(0, 0.5)
            new_onset = max(0, e.onset + shift)
            events[i] = Event(new_onset, e.condition_index, e.duration)
        else:
            n = len(events)
            start = np.random.randint(0, max(1, n - 2))
            length = np.random.randint(2, min(6, n - start + 1))
            sub = events[start:start + length]
            onsets = [e.onset for e in sub]
            conds = [e.condition_index for e in sub]
            durs = [e.duration for e in sub]
            np.random.shuffle(conds)
            for k in range(length):
                events[start + k] = Event(onsets[k], conds[k], durs[k])

        return DesignCandidate(events=events)