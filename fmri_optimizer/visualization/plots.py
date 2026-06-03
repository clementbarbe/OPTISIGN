"""
Comprehensive plotting functions for design diagnostics.

All functions return ``matplotlib.figure.Figure`` objects that can
be embedded in the GUI or saved to disk.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure

from fmri_optimizer.core.types import DesignCandidate, DesignMetrics
from fmri_optimizer.core.protocol import Protocol
from fmri_optimizer.metrics.collinearity import compute_transition_matrix


def _condition_colors(n: int) -> list:
    cmap = plt.cm.Set2(np.linspace(0, 1, max(n, 3)))
    return [cmap[i] for i in range(n)]


class DesignPlotter:
    """Plotting facade bound to a protocol.

    Parameters
    ----------
    protocol : Protocol
        Protocol for label / colour info.
    dpi : int
        Default figure resolution.
    """

    def __init__(self, protocol: Protocol, dpi: int = 150) -> None:
        self.proto = protocol
        self.dpi = dpi
        self.colors = _condition_colors(protocol.n_conditions)

    # ── Timeline ─────────────────────────────────────────────────

    def plot_timeline(self, candidate: DesignCandidate) -> Figure:
        """Horizontal timeline of all events."""
        p = self.proto
        fig, ax = plt.subplots(figsize=(18, 3), dpi=self.dpi)
        for ev in candidate.sorted_events:
            c = ev.condition_index
            ax.barh(c, ev.duration, left=ev.onset, height=0.7,
                    color=self.colors[c], edgecolor="k", linewidth=0.3)
        ax.set_yticks(range(p.n_conditions))
        ax.set_yticklabels(p.condition_names)
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, p.total_duration)
        ax.set_title("Event timeline")
        ax.invert_yaxis()
        fig.tight_layout()
        return fig

    # ── Regressors ───────────────────────────────────────────────

    def plot_regressors(self, candidate: DesignCandidate) -> Figure:
        """Stacked convolved regressors."""
        p = self.proto
        X = candidate.condition_matrix
        if X is None:
            return self._empty("No design matrix")
        fig, ax = plt.subplots(figsize=(18, 4), dpi=self.dpi)
        t = np.arange(X.shape[0]) * p.scanner.tr
        offset = 0.0
        n_cond = p.n_conditions
        n_basis = X.shape[1] // n_cond if n_cond else 1
        for c in range(n_cond):
            sig = X[:, c * n_basis]
            ax.plot(t, sig + offset, color=self.colors[c], lw=0.8,
                    label=p.conditions[c].name)
            ax.fill_between(t, offset, sig + offset, alpha=0.15,
                            color=self.colors[c])
            offset += max(sig.max() * 1.3, 0.3)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"Convolved regressors (HRF: {p.hrf_model})")
        ax.legend(loc="upper right", ncol=n_cond, fontsize=8)
        ax.set_xlim(0, p.total_duration)
        fig.tight_layout()
        return fig

    # ── Correlation matrix ───────────────────────────────────────

    def plot_correlation(self, candidate: DesignCandidate) -> Figure:
        """Correlation matrix heatmap."""
        m = candidate.metrics
        if m.correlation_matrix is None:
            return self._empty("No correlation data")
        corr = m.correlation_matrix
        n = corr.shape[0]
        fig, ax = plt.subplots(figsize=(5, 4.5), dpi=self.dpi)
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        names = self.proto.condition_names
        ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45)
        ax.set_yticks(range(n)); ax.set_yticklabels(names)
        for i in range(n):
            for j in range(n):
                col = "white" if abs(corr[i, j]) > 0.3 else "black"
                ax.text(j, i, f"{corr[i, j]:.3f}", ha="center",
                        va="center", fontsize=8, color=col)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"Correlation (max|r|={m.max_abs_correlation:.3f})")
        fig.tight_layout()
        return fig

    # ── Covariance matrix ────────────────────────────────────────

    def plot_covariance(self, candidate: DesignCandidate) -> Figure:
        """(X'X)^-1 condition sub-matrix."""
        m = candidate.metrics
        iv = m.individual_variance
        if iv is None:
            return self._empty("No covariance data")

        X = candidate.design_matrix
        n_cond = self.proto.n_conditions
        try:
            cov = np.linalg.inv(X.T @ X)[:n_cond, :n_cond]
        except Exception:
            return self._empty("Singular matrix")

        fig, ax = plt.subplots(figsize=(5, 4.5), dpi=self.dpi)
        im = ax.imshow(cov, cmap="YlOrRd")
        names = self.proto.condition_names
        ax.set_xticks(range(n_cond)); ax.set_xticklabels(names, rotation=45)
        ax.set_yticks(range(n_cond)); ax.set_yticklabels(names)
        for i in range(n_cond):
            for j in range(n_cond):
                ax.text(j, i, f"{cov[i, j]:.5f}", ha="center",
                        va="center", fontsize=7)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Covariance (X'X)⁻¹")
        fig.tight_layout()
        return fig

    # ── Design matrix image ──────────────────────────────────────

    def plot_design_matrix(self, candidate: DesignCandidate) -> Figure:
        """Full design matrix as an image."""
        X = candidate.design_matrix
        if X is None:
            return self._empty("No design matrix")
        fig, ax = plt.subplots(figsize=(8, 10), dpi=self.dpi)
        ax.imshow(X, aspect="auto", cmap="RdBu_r",
                  interpolation="nearest")
        if candidate.column_names:
            ax.set_xticks(range(X.shape[1]))
            ax.set_xticklabels(candidate.column_names, rotation=90, fontsize=6)
        ax.set_ylabel("Volume")
        ax.set_title("Design Matrix")
        fig.tight_layout()
        return fig

    # ── VIF ──────────────────────────────────────────────────────

    def plot_vif(self, candidate: DesignCandidate) -> Figure:
        m = candidate.metrics
        if not m.vif:
            return self._empty("No VIF data")
        fig, ax = plt.subplots(figsize=(5, 4), dpi=self.dpi)
        names = list(m.vif.keys())
        vals = list(m.vif.values())
        colors = ["green" if v < 2 else "orange" if v < 5 else "red" for v in vals]
        bars = ax.bar(names, vals, color=colors, edgecolor="k")
        ax.axhline(1, color="green", ls="--", alpha=0.4, label="Ideal")
        ax.axhline(2, color="orange", ls="--", alpha=0.4, label="Threshold")
        ax.axhline(5, color="red", ls="--", alpha=0.4, label="Critical")
        ax.legend(fontsize=7)
        ax.set_ylabel("VIF")
        ax.set_title("Variance Inflation Factor")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05,
                    f"{v:.2f}", ha="center", fontsize=9)
        fig.tight_layout()
        return fig

    # ── Efficiency bars ──────────────────────────────────────────

    def plot_efficiency(self, candidate: DesignCandidate) -> Figure:
        m = candidate.metrics
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=self.dpi)

        # Global
        ax = axes[0]
        names = ["Detection", "Estimation", "Combined"]
        vals = [m.efficiency_detection, m.efficiency_estimation,
                m.efficiency_combined]
        ax.bar(names, vals, color=["steelblue", "coral", "mediumpurple"],
               edgecolor="k")
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
        ax.set_ylabel("Efficiency")
        ax.set_title("Global efficiency")

        # Per condition
        ax = axes[1]
        if m.individual_efficiency is not None:
            ie = m.individual_efficiency
            ax.bar(self.proto.condition_names, ie,
                   color=self.colors[:self.proto.n_conditions], edgecolor="k")
            for i, v in enumerate(ie):
                ax.text(i, v * 1.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_ylabel("Efficiency (1/var)")
        ax.set_title("Per-condition")

        # Pairwise
        ax = axes[2]
        if m.pairwise_efficiency:
            pw_names = list(m.pairwise_efficiency.keys())
            pw_vals = list(m.pairwise_efficiency.values())
            ax.barh(range(len(pw_names)), pw_vals, color="lightcoral",
                    edgecolor="k")
            ax.set_yticks(range(len(pw_names)))
            ax.set_yticklabels(pw_names, fontsize=7)
            ax.set_xlabel("Efficiency")
        ax.set_title("Pairwise contrasts")

        fig.tight_layout()
        return fig

    # ── ISI distribution ─────────────────────────────────────────

    def plot_isi(self, candidate: DesignCandidate) -> Figure:
        m = candidate.metrics
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=self.dpi)

        ax = axes[0]
        if m.isi_array is not None and len(m.isi_array) > 0:
            ax.hist(m.isi_array, bins=25, color="steelblue",
                    edgecolor="k", alpha=0.7)
            ax.axvline(m.isi_mean, color="red", ls="--", lw=2,
                       label=f"Mean={m.isi_mean:.1f}s")
            ax.legend(fontsize=8)
        ax.set_xlabel("ISI (s)")
        ax.set_title("ISI distribution")

        ax = axes[1]
        p = self.proto
        conds = candidate.conditions_array()
        onsets = candidate.onsets_array()
        data, labels = [], []
        for c in range(p.n_conditions):
            c_onsets = sorted(onsets[conds == c])
            if len(c_onsets) > 1:
                data.append(np.diff(c_onsets))
                labels.append(p.conditions[c].name)
        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True)
            for patch, col in zip(bp["boxes"], self.colors):
                patch.set_facecolor(col)
        ax.set_ylabel("Intra-condition ISI (s)")
        ax.set_title("ISI by condition")

        fig.tight_layout()
        return fig

    # ── HRF ──────────────────────────────────────────────────────

    def plot_hrf(self) -> Figure:
        from fmri_optimizer.hrf.models import get_hrf
        hrf = get_hrf(self.proto.hrf_model)
        t, h = hrf.kernel(self.proto.scanner.oversampling)
        fig, ax = plt.subplots(figsize=(6, 4), dpi=self.dpi)
        ax.plot(t, h, "b-", lw=2)
        ax.fill_between(t, h, alpha=0.2)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="red", ls="--", alpha=0.5, label="Onset")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude (normalised)")
        ax.set_title(f"HRF: {self.proto.hrf_model}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    # ── Transitions ──────────────────────────────────────────────

    def plot_transitions(self, candidate: DesignCandidate) -> Figure:
        conds = candidate.conditions_array()
        n = self.proto.n_conditions
        trans = compute_transition_matrix(conds, n)

        fig, ax = plt.subplots(figsize=(5, 4.5), dpi=self.dpi)
        im = ax.imshow(trans, cmap="Blues")
        names = self.proto.condition_names
        ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45)
        ax.set_yticks(range(n)); ax.set_yticklabels(names)
        ax.set_xlabel("Next"); ax.set_ylabel("Previous")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, str(int(trans[i, j])),
                        ha="center", va="center", fontsize=9)
        plt.colorbar(im, ax=ax, shrink=0.8)
        diag_sum = int(np.trace(trans))
        ax.set_title(f"Transitions (diagonal={diag_sum})")
        fig.tight_layout()
        return fig

    # ── Temporal balance ─────────────────────────────────────────

    def plot_balance(self, candidate: DesignCandidate) -> Figure:
        p = self.proto
        n_cond = p.n_conditions
        n_q = 4
        total = p.total_duration
        edges = np.linspace(0, total, n_q + 1)
        balance = np.zeros((n_cond, n_q))

        for ev in candidate.events:
            for q in range(n_q):
                if edges[q] <= ev.onset < edges[q + 1]:
                    balance[ev.condition_index, q] += 1
                    break

        fig, ax = plt.subplots(figsize=(8, 4), dpi=self.dpi)
        x = np.arange(n_q)
        w = 0.8 / n_cond
        for ci in range(n_cond):
            ax.bar(x + ci * w - 0.4 + w / 2, balance[ci], width=w,
                   color=self.colors[ci], label=p.conditions[ci].name,
                   edgecolor="k")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{edges[i]:.0f}–{edges[i + 1]:.0f}s" for i in range(n_q)],
            fontsize=8,
        )
        ax.set_ylabel("Events")
        ax.set_title("Temporal balance")
        ax.legend(fontsize=7, ncol=n_cond)
        fig.tight_layout()
        return fig

    # ── Convergence ──────────────────────────────────────────────

    def plot_convergence(self, history: Sequence[float]) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=self.dpi)
        ax.plot(history, "b-", lw=1)
        ax.set_xlabel("Checkpoint")
        ax.set_ylabel("Best efficiency")
        ax.set_title("Optimisation convergence")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    # ── Comparison ───────────────────────────────────────────────

    def plot_comparison(
        self,
        candidates: List[DesignCandidate],
        labels: Optional[List[str]] = None,
    ) -> Figure:
        """Side-by-side efficiency comparison of multiple candidates."""
        n = len(candidates)
        if labels is None:
            labels = [f"#{i + 1}" for i in range(n)]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=self.dpi)

        det = [c.metrics.efficiency_detection for c in candidates]
        est = [c.metrics.efficiency_estimation for c in candidates]
        comb = [c.metrics.efficiency_combined for c in candidates]

        axes[0].bar(labels, det, color="steelblue", edgecolor="k")
        axes[0].set_title("Detection")
        axes[0].set_ylabel("Efficiency")

        axes[1].bar(labels, est, color="coral", edgecolor="k")
        axes[1].set_title("Estimation")

        axes[2].bar(labels, comb, color="mediumpurple", edgecolor="k")
        axes[2].set_title("Combined")

        fig.suptitle("Design comparison", fontweight="bold")
        fig.tight_layout()
        return fig

    # ── Full report ──────────────────────────────────────────────

    def plot_full_report(self, candidate: DesignCandidate) -> Figure:
        """Multi-panel diagnostic report (8 panels)."""
        fig = plt.figure(figsize=(22, 28), dpi=self.dpi)
        gs = gridspec.GridSpec(5, 3, hspace=0.45, wspace=0.35,
                               left=0.05, right=0.97, top=0.97, bottom=0.03)
        p = self.proto
        m = candidate.metrics

        fig.suptitle(
            f"{p.name} — Eff={m.efficiency_combined:.6f}  "
            f"(det={m.efficiency_detection:.6f} est={m.efficiency_estimation:.6f})",
            fontsize=14, fontweight="bold", y=0.995,
        )

        # A. Timeline
        ax = fig.add_subplot(gs[0, :])
        for ev in candidate.sorted_events:
            c = ev.condition_index
            ax.barh(c, ev.duration, left=ev.onset, height=0.7,
                    color=self.colors[c], edgecolor="k", linewidth=0.3)
        ax.set_yticks(range(p.n_conditions))
        ax.set_yticklabels(p.condition_names)
        ax.set_xlim(0, p.total_duration)
        ax.set_title("A. Timeline"); ax.invert_yaxis()

        # B. Regressors
        ax = fig.add_subplot(gs[1, :])
        if candidate.condition_matrix is not None:
            X = candidate.condition_matrix
            t = np.arange(X.shape[0]) * p.scanner.tr
            n_basis = X.shape[1] // p.n_conditions if p.n_conditions else 1
            off = 0.0
            for c in range(p.n_conditions):
                sig = X[:, c * n_basis]
                ax.plot(t, sig + off, color=self.colors[c], lw=0.8,
                        label=p.conditions[c].name)
                off += max(sig.max() * 1.3, 0.3)
            ax.legend(loc="upper right", ncol=p.n_conditions, fontsize=7)
        ax.set_title(f"B. Regressors (HRF: {p.hrf_model})")
        ax.set_xlim(0, p.total_duration)

        # C. Correlation
        ax = fig.add_subplot(gs[2, 0])
        if m.correlation_matrix is not None:
            im = ax.imshow(m.correlation_matrix, cmap="RdBu_r",
                           vmin=-0.5, vmax=0.5)
            ax.set_xticks(range(p.n_conditions))
            ax.set_xticklabels(p.condition_names, rotation=45)
            ax.set_yticks(range(p.n_conditions))
            ax.set_yticklabels(p.condition_names)
            plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"C. Correlation (max|r|={m.max_abs_correlation:.3f})")

        # D. VIF
        ax = fig.add_subplot(gs[2, 1])
        if m.vif:
            names = list(m.vif.keys())
            vals = list(m.vif.values())
            colors_v = ["green" if v < 2 else "orange" if v < 5 else "red"
                        for v in vals]
            ax.bar(names, vals, color=colors_v, edgecolor="k")
            ax.axhline(2, color="orange", ls="--", alpha=0.4)
            ax.axhline(5, color="red", ls="--", alpha=0.4)
        ax.set_title("D. VIF")

        # E. Efficiency
        ax = fig.add_subplot(gs[2, 2])
        ax.bar(["Det", "Est", "Comb"],
               [m.efficiency_detection, m.efficiency_estimation,
                m.efficiency_combined],
               color=["steelblue", "coral", "mediumpurple"], edgecolor="k")
        ax.set_title("E. Global efficiency")

        # F. ISI
        ax = fig.add_subplot(gs[3, 0])
        if m.isi_array is not None and len(m.isi_array) > 0:
            ax.hist(m.isi_array, bins=25, color="steelblue",
                    edgecolor="k", alpha=0.7)
            ax.axvline(m.isi_mean, color="red", ls="--", lw=2)
        ax.set_title(f"F. ISI (mean={m.isi_mean:.1f}s)")

        # G. Balance
        ax = fig.add_subplot(gs[3, 1])
        n_q = 4
        edges = np.linspace(0, p.total_duration, n_q + 1)
        bal = np.zeros((p.n_conditions, n_q))
        for ev in candidate.events:
            for q in range(n_q):
                if edges[q] <= ev.onset < edges[q + 1]:
                    bal[ev.condition_index, q] += 1; break
        x = np.arange(n_q)
        w = 0.8 / p.n_conditions
        for ci in range(p.n_conditions):
            ax.bar(x + ci * w - 0.4 + w / 2, bal[ci], width=w,
                   color=self.colors[ci], edgecolor="k")
        ax.set_title("G. Temporal balance")

        # H. Transitions
        ax = fig.add_subplot(gs[3, 2])
        conds = candidate.conditions_array()
        trans = compute_transition_matrix(conds, p.n_conditions)
        ax.imshow(trans, cmap="Blues")
        for i in range(p.n_conditions):
            for j in range(p.n_conditions):
                ax.text(j, i, str(int(trans[i, j])),
                        ha="center", va="center", fontsize=8)
        ax.set_title("H. Transitions")

        # I. Summary text
        ax = fig.add_subplot(gs[4, :])
        ax.axis("off")
        summary = (
            f"Duration: {p.total_duration:.0f}s | Volumes: {p.scanner.n_volumes} | "
            f"TR: {p.scanner.tr}s | Conditions: {p.n_conditions}\n"
            f"Events: {candidate.n_events} | ISI: {m.isi_mean:.1f}s "
            f"[{m.isi_min:.1f}–{m.isi_max:.1f}] | "
            f"No-repeat violations: {m.n_consecutive_repeats}\n"
            f"Cond#: {m.condition_number:.1f} | MaxVIF: {m.max_vif:.2f} | "
            f"Max|r|: {m.max_abs_correlation:.4f}"
        )
        ax.text(0.02, 0.9, summary, transform=ax.transAxes, fontsize=10,
                va="top", fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

        return fig

    # ── helpers ──────────────────────────────────────────────────

    def _empty(self, msg: str) -> Figure:
        fig, ax = plt.subplots(figsize=(5, 3), dpi=self.dpi)
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig