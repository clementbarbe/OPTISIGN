"""
Export designs to TSV, FSL 3-column, SPM .mat, AFNI timing, and PDF.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from fmri_optimizer.core.types import DesignCandidate
from fmri_optimizer.core.protocol import Protocol


class Exporter:
    """Multi-format design exporter.

    Parameters
    ----------
    protocol : Protocol
        Protocol for metadata and condition labels.
    """

    def __init__(self, protocol: Protocol) -> None:
        self.proto = protocol

    # ── TSV (BIDS-compatible) ────────────────────────────────────

    def to_tsv(self, candidate: DesignCandidate, path: Path) -> Path:
        """Export events as a BIDS-style TSV.

        Columns: onset, duration, condition, parametric_value
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write("onset\tduration\tcondition\tparametric_value\n")
            for ev in candidate.sorted_events:
                name = self.proto.conditions[ev.condition_index].name
                f.write(f"{ev.onset:.3f}\t{ev.duration:.3f}\t"
                        f"{name}\t{ev.parametric_value:.4f}\n")
        return path

    # ── FSL 3-column ─────────────────────────────────────────────

    def to_fsl(self, candidate: DesignCandidate, directory: Path) -> list[Path]:
        """One file per condition: onset  duration  weight."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for ci, cond in enumerate(self.proto.conditions):
            fpath = directory / f"{cond.name}.txt"
            with open(fpath, "w") as f:
                for ev in candidate.sorted_events:
                    if ev.condition_index == ci:
                        f.write(f"{ev.onset:.3f}\t{ev.duration:.1f}\t"
                                f"{ev.parametric_value:.4f}\n")
            paths.append(fpath)
        return paths

    # ── SPM-compatible .mat ──────────────────────────────────────

    def to_spm_mat(self, candidate: DesignCandidate, path: Path) -> Path:
        """Export onsets in SPM-compatible format.

        Creates a JSON file with the same structure as SPM's
        ``names``, ``onsets``, ``durations`` cell arrays.
        (Use ``scipy.io.savemat`` for true .mat if scipy is available.)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data: Dict[str, Any] = {"names": [], "onsets": [], "durations": []}
        for ci, cond in enumerate(self.proto.conditions):
            cond_events = [e for e in candidate.sorted_events
                           if e.condition_index == ci]
            data["names"].append(cond.name)
            data["onsets"].append([e.onset for e in cond_events])
            data["durations"].append([e.duration for e in cond_events])

        # Try scipy .mat first
        try:
            import scipy.io as sio
            mat_path = path.with_suffix(".mat")
            sio.savemat(str(mat_path), {
                "names": np.array(data["names"], dtype=object),
                "onsets": np.array([np.array(o) for o in data["onsets"]], dtype=object),
                "durations": np.array([np.array(d) for d in data["durations"]], dtype=object),
            })
            return mat_path
        except ImportError:
            pass

        # Fallback to JSON
        json_path = path.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        return json_path

    # ── AFNI stimulus timing ─────────────────────────────────────

    def to_afni(self, candidate: DesignCandidate, directory: Path) -> list[Path]:
        """AFNI ``-stim_times`` format: one line per run, onsets space-separated."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for ci, cond in enumerate(self.proto.conditions):
            fpath = directory / f"{cond.name}_times.1D"
            cond_events = [e for e in candidate.sorted_events
                           if e.condition_index == ci]
            with open(fpath, "w") as f:
                line = " ".join(f"{e.onset:.3f}" for e in cond_events)
                f.write(line + "\n")
            paths.append(fpath)
        return paths

    # ── Summary JSON ─────────────────────────────────────────────

    def to_summary_json(self, candidate: DesignCandidate, path: Path) -> Path:
        """Export metrics summary as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        m = candidate.metrics
        summary = {
            "protocol": self.proto.name,
            "n_events": candidate.n_events,
            "efficiency_detection": m.efficiency_detection,
            "efficiency_estimation": m.efficiency_estimation,
            "efficiency_combined": m.efficiency_combined,
            "max_abs_correlation": m.max_abs_correlation,
            "mean_abs_correlation": m.mean_abs_correlation,
            "max_vif": m.max_vif,
            "condition_number": m.condition_number,
            "isi_mean": m.isi_mean,
            "isi_std": m.isi_std,
            "isi_min": m.isi_min,
            "isi_max": m.isi_max,
            "n_consecutive_repeats": m.n_consecutive_repeats,
            "vif": m.vif,
            "pairwise_efficiency": m.pairwise_efficiency,
            "contrast_efficiency": m.contrast_efficiency,
        }
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        return path

    # ── PDF report ───────────────────────────────────────────────

    def to_pdf(self, candidate: DesignCandidate, path: Path) -> Path:
        """Export full diagnostic report as multi-page PDF.

        Uses matplotlib's PdfPages backend.
        """
        from matplotlib.backends.backend_pdf import PdfPages
        from fmri_optimizer.visualization.plots import DesignPlotter

        path = Path(path).with_suffix(".pdf")
        path.parent.mkdir(parents=True, exist_ok=True)

        plotter = DesignPlotter(self.proto)

        with PdfPages(str(path)) as pdf:
            for fig_fn in [
                lambda: plotter.plot_full_report(candidate),
                lambda: plotter.plot_timeline(candidate),
                lambda: plotter.plot_regressors(candidate),
                lambda: plotter.plot_design_matrix(candidate),
                lambda: plotter.plot_correlation(candidate),
                lambda: plotter.plot_vif(candidate),
                lambda: plotter.plot_efficiency(candidate),
                lambda: plotter.plot_isi(candidate),
                lambda: plotter.plot_hrf(),
                lambda: plotter.plot_transitions(candidate),
                lambda: plotter.plot_balance(candidate),
            ]:
                try:
                    fig = fig_fn()
                    pdf.savefig(fig, bbox_inches="tight")
                    import matplotlib.pyplot as plt
                    plt.close(fig)
                except Exception:
                    continue

        return path

    # ── .par (legacy compatibility) ──────────────────────────────

    def to_par(self, candidate: DesignCandidate, path: Path) -> Path:
        """FSL/SPM-compatible .par file."""
        path = Path(path).with_suffix(".par")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write("# onset  condition_num  duration  weight  label\n")
            for ev in candidate.sorted_events:
                name = self.proto.conditions[ev.condition_index].name
                f.write(f"{ev.onset:10.3f}  {ev.condition_index + 1}  "
                        f"{ev.duration:.1f}  {ev.parametric_value:.4f}  {name}\n")
        return path