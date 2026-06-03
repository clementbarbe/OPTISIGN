"""
All GUI panels: protocol, conditions, constraints, HRF,
optimisation control, results, comparison, and export.

Key fix: QThread is properly torn down between runs — a fresh
worker is always created, the previous one is deleted via
``deleteLater()``, and button connections are never accumulated.
"""

from __future__ import annotations

import copy
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGroupBox, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QComboBox,
    QCheckBox, QTextEdit, QFileDialog, QProgressBar,
    QSplitter, QScrollArea, QMessageBox, QTabWidget,
    QDoubleSpinBox, QSpinBox, QColorDialog, QFrame,
    QRadioButton, QButtonGroup,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor

import numpy as np

from fmri_optimizer.core.scanner import ScannerParams
from fmri_optimizer.core.protocol import Condition, Protocol
from fmri_optimizer.core.constraints import DesignConstraints, EventCountMode
from fmri_optimizer.core.contrasts import Contrast
from fmri_optimizer.core.types import DesignCandidate
from fmri_optimizer.optimization.engine import OptimizationEngine, OptimizationResult
from fmri_optimizer.visualization.plots import DesignPlotter
from fmri_optimizer.export.formats import Exporter
from fmri_optimizer.gui.widgets import (
    MplCanvas, LabelledSpin, LabelledIntSpin, LabelledCombo,
)


# ════════════════════════════════════════════════════════════════════
#  Optimisation worker thread (properly disposable)
# ════════════════════════════════════════════════════════════════════

class OptimWorker(QThread):
    """Background worker for optimisation.

    Always create a NEW instance for each run.  After ``finished``
    is emitted, the caller should call ``cleanup()`` to schedule
    deletion.
    """

    progress = pyqtSignal(int, int, float, int, str)
    finished = pyqtSignal(object)   # OptimizationResult
    error = pyqtSignal(str)

    def __init__(self, engine: OptimizationEngine) -> None:
        super().__init__()
        self.engine = engine

    def run(self) -> None:
        try:
            def _cb(
                it: int, total: int, best: float, nv: int, msg: str = "",
            ) -> None:
                self.progress.emit(it, total, best, nv, msg)

            result = self.engine.run(
                verbose=False, progress_callback=_cb,
            )
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))

    def cleanup(self) -> None:
        """Wait for the thread to finish, then schedule deletion."""
        if self.isRunning():
            self.engine.cancel()
            self.wait(5000)
        self.deleteLater()


# ════════════════════════════════════════════════════════════════════
#  1. Protocol / Scanner panel
# ════════════════════════════════════════════════════════════════════

class ProtocolPanel(QWidget):
    """Scanner parameters and global protocol settings."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # Scanner group
        sg = QGroupBox("Scanner Parameters")
        sf = QFormLayout(sg)
        self.field_strength = LabelledCombo(
            "Field strength", ["3.0 T", "7.0 T", "1.5 T", "9.4 T"],
        )
        self.tr = LabelledSpin("TR", 2.0, 0.1, 20.0, 0.1, 2, "s")
        self.n_volumes = LabelledIntSpin("Volumes", 300, 10, 50000)
        self.oversampling = LabelledSpin(
            "Oversampling", 0.1, 0.01, 1.0, 0.01, 3, "s",
        )
        for w in (self.field_strength, self.tr, self.n_volumes, self.oversampling):
            sf.addRow(w)
        layout.addWidget(sg)

        # Protocol group
        pg = QGroupBox("Protocol")
        pf = QFormLayout(pg)
        self.design_type = LabelledCombo(
            "Design type", ["event_related", "block", "mixed"],
        )
        self.polyfit_order = LabelledIntSpin("Drift polynomial", 2, 0, 5)
        self.null_fraction = LabelledSpin(
            "Null fraction", 0.0, 0.0, 0.5, 0.05, 2,
        )
        for w in (self.design_type, self.polyfit_order, self.null_fraction):
            pf.addRow(w)
        layout.addWidget(pg)

        # Info
        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        layout.addStretch()

        self.tr.spin.valueChanged.connect(self._update_info)
        self.n_volumes.spin.valueChanged.connect(self._update_info)
        self._update_info()

    def _update_info(self) -> None:
        dur = self.tr.value * self.n_volumes.value
        self.info_label.setText(
            f"Total duration: {dur:.0f} s ({dur / 60:.1f} min)"
        )

    def get_scanner(self) -> ScannerParams:
        fs_text = self.field_strength.current_text
        fs = float(fs_text.split()[0])
        return ScannerParams(
            field_strength=fs,
            tr=self.tr.value,
            n_volumes=self.n_volumes.value,
            oversampling=self.oversampling.value,
        )


# ════════════════════════════════════════════════════════════════════
#  2. Conditions panel
# ════════════════════════════════════════════════════════════════════

class ConditionsPanel(QWidget):
    """Condition editor with an interactive table."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        tb = QHBoxLayout()
        self.btn_add = QPushButton("+ Add Condition")
        self.btn_remove = QPushButton("− Remove Selected")
        self.btn_add.clicked.connect(self._add_condition)
        self.btn_remove.clicked.connect(self._remove_selected)
        tb.addWidget(self.btn_add)
        tb.addWidget(self.btn_remove)
        tb.addStretch()
        layout.addLayout(tb)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Label", "Duration (s)", "Frequency", "Color"],
        )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch,
        )
        layout.addWidget(self.table)

        for name, label, color in [
            ("C1", "Condition 1", "#e41a1c"),
            ("C2", "Condition 2", "#377eb8"),
        ]:
            self._add_row(name, label, 1.0, 1.0, color)

    def _add_condition(self) -> None:
        n = self.table.rowCount() + 1
        colors = [
            "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
            "#ff7f00", "#a65628", "#f781bf", "#999999",
        ]
        c = colors[(n - 1) % len(colors)]
        self._add_row(f"C{n}", f"Condition {n}", 1.0, 1.0, c)

    def _add_row(
        self, name: str, label: str, dur: float, freq: float, color: str,
    ) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(name))
        self.table.setItem(r, 1, QTableWidgetItem(label))
        self.table.setItem(r, 2, QTableWidgetItem(str(dur)))
        self.table.setItem(r, 3, QTableWidgetItem(str(freq)))
        btn = QPushButton(color)
        btn.setStyleSheet(
            f"background-color: {color}; border: none; color: white;"
        )
        btn.clicked.connect(partial(self._pick_color, r))
        self.table.setCellWidget(r, 4, btn)

    def _pick_color(self, row: int) -> None:
        color = QColorDialog.getColor()
        if color.isValid():
            hex_c = color.name()
            btn = self.table.cellWidget(row, 4)
            if isinstance(btn, QPushButton):
                btn.setText(hex_c)
                btn.setStyleSheet(
                    f"background-color: {hex_c}; border: none; color: white;"
                )

    def _remove_selected(self) -> None:
        rows = sorted(
            set(idx.row() for idx in self.table.selectedIndexes()),
            reverse=True,
        )
        for r in rows:
            self.table.removeRow(r)

    def get_conditions(self) -> List[Condition]:
        conds: List[Condition] = []
        for r in range(self.table.rowCount()):
            name = (
                self.table.item(r, 0).text()
                if self.table.item(r, 0) else f"C{r + 1}"
            )
            label = (
                self.table.item(r, 1).text()
                if self.table.item(r, 1) else name
            )
            try:
                dur = float(self.table.item(r, 2).text())
            except (ValueError, AttributeError):
                dur = 1.0
            try:
                freq = float(self.table.item(r, 3).text())
            except (ValueError, AttributeError):
                freq = 1.0
            btn = self.table.cellWidget(r, 4)
            color = btn.text() if isinstance(btn, QPushButton) else "#377eb8"
            conds.append(Condition(
                name=name, label=label, duration=dur,
                frequency=freq, color=color,
            ))
        return conds


# ════════════════════════════════════════════════════════════════════
#  3. Constraints panel — with MANUAL / AUTO mode switch
# ════════════════════════════════════════════════════════════════════

class ConstraintsPanel(QWidget):
    """ISI, sequence, balance constraints + event-count mode selector."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # ── Event count mode ─────────────────────────────────────
        mode_group = QGroupBox("Event Count Mode")
        mode_layout = QVBoxLayout(mode_group)

        self.radio_manual = QRadioButton(
            "MANUAL — I choose the number of events per condition"
        )
        self.radio_auto = QRadioButton(
            "AUTO — Optimiser finds the best count to maximise power"
        )
        self.radio_manual.setChecked(True)

        self._mode_btn_group = QButtonGroup(self)
        self._mode_btn_group.addButton(self.radio_manual, 0)
        self._mode_btn_group.addButton(self.radio_auto, 1)

        mode_layout.addWidget(self.radio_manual)

        # Manual sub-frame
        self.manual_frame = QFrame()
        mfl = QFormLayout(self.manual_frame)
        mfl.setContentsMargins(20, 4, 0, 4)
        self.n_events = LabelledIntSpin("Events per condition", 25, 1, 1000)
        mfl.addRow(self.n_events)
        mode_layout.addWidget(self.manual_frame)

        mode_layout.addWidget(self.radio_auto)

        # Auto sub-frame
        self.auto_frame = QFrame()
        afl = QFormLayout(self.auto_frame)
        afl.setContentsMargins(20, 4, 0, 4)
        self.auto_min = LabelledIntSpin("Min events/cond", 10, 2, 500)
        self.auto_max = LabelledIntSpin(
            "Max events/cond (0=auto)", 0, 0, 1000,
        )
        self.auto_step = LabelledIntSpin("Step", 5, 1, 50)
        for w in (self.auto_min, self.auto_max, self.auto_step):
            afl.addRow(w)

        self.auto_info = QLabel(
            "The optimiser will test multiple event counts within this\n"
            "range and keep the configuration that yields the highest\n"
            "statistical efficiency for the given scan duration."
        )
        self.auto_info.setWordWrap(True)
        self.auto_info.setStyleSheet("color: #aaa; font-style: italic;")
        afl.addRow(self.auto_info)

        mode_layout.addWidget(self.auto_frame)
        layout.addWidget(mode_group)

        # Connect toggle
        self._mode_btn_group.idToggled.connect(self._on_mode_toggled)
        self._on_mode_toggled(0, True)   # initial state

        # ── ISI ──────────────────────────────────────────────────
        ig = QGroupBox("Inter-Stimulus Interval")
        il = QFormLayout(ig)
        self.min_isi = LabelledSpin("Min ISI", 2.0, 0.0, 60.0, 0.5, 1, "s")
        self.max_isi = LabelledSpin("Max ISI", 20.0, 0.0, 120.0, 1.0, 1, "s")
        self.mean_isi = LabelledSpin("Mean ISI", 6.0, 0.0, 60.0, 0.5, 1, "s")
        self.isi_dist = LabelledCombo(
            "Distribution",
            ["exponential", "uniform", "geometric", "fixed"],
        )
        for w in (self.min_isi, self.max_isi, self.mean_isi, self.isi_dist):
            il.addRow(w)
        layout.addWidget(ig)

        # ── Jitter ───────────────────────────────────────────────
        jg = QGroupBox("Jitter")
        jl = QFormLayout(jg)
        self.jitter_min = LabelledSpin(
            "Jitter min", 0.0, 0.0, 10.0, 0.1, 2, "s",
        )
        self.jitter_max = LabelledSpin(
            "Jitter max", 0.0, 0.0, 10.0, 0.1, 2, "s",
        )
        for w in (self.jitter_min, self.jitter_max):
            jl.addRow(w)
        layout.addWidget(jg)

        # ── Sequence ─────────────────────────────────────────────
        sg = QGroupBox("Sequence Constraints")
        sl = QFormLayout(sg)
        self.no_repeat = QCheckBox("No immediate repeat")
        self.no_repeat.setChecked(True)
        self.counterbalance = LabelledIntSpin("Counterbalance order", 1, 0, 3)
        self.enforce_balance = QCheckBox("Enforce temporal balance")
        for w in (self.no_repeat, self.counterbalance, self.enforce_balance):
            sl.addRow(w)
        layout.addWidget(sg)

        # ── Block-specific ───────────────────────────────────────
        bg = QGroupBox("Block Design (if applicable)")
        bl = QFormLayout(bg)
        self.block_dur = LabelledSpin(
            "Block duration", 20.0, 1.0, 120.0, 1.0, 1, "s",
        )
        self.blocks_per = LabelledIntSpin("Blocks per condition", 5, 1, 50)
        self.rest_between = LabelledSpin(
            "Rest between blocks", 15.0, 0.0, 60.0, 1.0, 1, "s",
        )
        for w in (self.block_dur, self.blocks_per, self.rest_between):
            bl.addRow(w)
        layout.addWidget(bg)

        layout.addStretch()

    def _on_mode_toggled(self, button_id: int, checked: bool) -> None:
        """Show/hide sub-frames based on selected mode."""
        is_manual = self.radio_manual.isChecked()
        self.manual_frame.setVisible(is_manual)
        self.auto_frame.setVisible(not is_manual)

    def get_constraints(self) -> DesignConstraints:
        is_auto = self.radio_auto.isChecked()

        return DesignConstraints(
            event_count_mode=(
                EventCountMode.AUTO if is_auto else EventCountMode.MANUAL
            ),
            n_events_per_condition=self.n_events.value,
            total_events=self.n_events.value * 4,  # rough fallback
            auto_min_events=self.auto_min.value,
            auto_max_events=self.auto_max.value,
            auto_step=self.auto_step.value,
            min_isi=self.min_isi.value,
            max_isi=self.max_isi.value,
            isi_mean=self.mean_isi.value,
            isi_distribution=self.isi_dist.current_text,
            jitter_min=self.jitter_min.value,
            jitter_max=self.jitter_max.value,
            no_immediate_repeat=self.no_repeat.isChecked(),
            counterbalance_order=self.counterbalance.value,
            enforce_balance=self.enforce_balance.isChecked(),
            block_duration=self.block_dur.value,
            blocks_per_condition=self.blocks_per.value,
            rest_between_blocks=self.rest_between.value,
        )


# ════════════════════════════════════════════════════════════════════
#  4. HRF panel
# ════════════════════════════════════════════════════════════════════

class HRFPanel(QWidget):
    """HRF model selection and preview."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        fg = QGroupBox("HRF Configuration")
        fl = QFormLayout(fg)
        self.hrf_model = LabelledCombo(
            "Model", ["canonical", "7T_BOLD", "7T_VASO"],
        )
        self.incl_temp = QCheckBox("Include temporal derivative")
        self.incl_disp = QCheckBox("Include dispersion derivative")
        for w in (self.hrf_model, self.incl_temp, self.incl_disp):
            fl.addRow(w)
        layout.addWidget(fg)

        self.canvas = MplCanvas(self, width=7, height=4, dpi=100)
        layout.addWidget(self.canvas)

        self.btn_preview = QPushButton("Preview HRF")
        self.btn_preview.clicked.connect(self._preview)
        layout.addWidget(self.btn_preview)
        layout.addStretch()

    def _preview(self) -> None:
        from fmri_optimizer.hrf.models import (
            get_hrf, TemporalDerivativeHRF, DispersionDerivativeHRF,
        )

        model_name = self.hrf_model.current_text
        hrf = get_hrf(model_name)
        t, h = hrf.kernel(0.1)

        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(t, h, "b-", lw=2, label=model_name)

        if self.incl_temp.isChecked():
            td = TemporalDerivativeHRF(hrf)
            _, h_td = td.kernel(0.1)
            peak = max(abs(h_td.max()), abs(h_td.min()), 1e-6)
            ax.plot(
                t, h_td / peak, "r--", lw=1.5, label="Temporal deriv.",
            )

        if self.incl_disp.isChecked():
            dd = DispersionDerivativeHRF(
                hrf if hasattr(hrf, "_a1") else None,
            )
            _, h_dd = dd.kernel(0.1)
            peak = max(abs(h_dd.max()), abs(h_dd.min()), 1e-6)
            ax.plot(
                t, h_dd / peak, "g--", lw=1.5, label="Dispersion deriv.",
            )

        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="red", ls="--", alpha=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalised amplitude")
        ax.set_title(f"HRF: {model_name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        self.canvas.draw()


# ════════════════════════════════════════════════════════════════════
#  5. Optimisation panel — FULLY RESETTABLE
# ════════════════════════════════════════════════════════════════════

class OptimizationPanel(QWidget):
    """Optimisation parameters and run controls.

    The QThread lifecycle is handled cleanly:
    - A new ``OptimWorker`` is created for every run.
    - After ``finished`` or ``error``, the worker is cleaned up.
    - All signal connections are scoped per-run and never accumulate.
    - Buttons and progress are fully reset after each run.
    """

    optimisation_done = pyqtSignal(object)  # OptimizationResult

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        og = QGroupBox("Optimisation Parameters")
        ol = QFormLayout(og)
        self.strategy = LabelledCombo(
            "Strategy", ["random", "genetic", "annealing"],
        )
        self.n_iter = LabelledIntSpin("Iterations", 10000, 100, 1_000_000)
        self.pop_size = LabelledIntSpin("Population (GA)", 60, 10, 500)
        self.n_keep = LabelledIntSpin("Keep best N", 5, 1, 50)
        self.w_det = LabelledSpin(
            "Weight: detection", 0.5, 0.0, 1.0, 0.05, 2,
        )
        self.w_est = LabelledSpin(
            "Weight: estimation", 0.5, 0.0, 1.0, 0.05, 2,
        )
        self.seed = LabelledIntSpin("Seed (0 = random)", 42, 0, 999999)
        for w in (
            self.strategy, self.n_iter, self.pop_size,
            self.n_keep, self.w_det, self.w_est, self.seed,
        ):
            ol.addRow(w)
        layout.addWidget(og)

        # Buttons
        bl = QHBoxLayout()
        self.btn_run = QPushButton("▶  Run Optimisation")
        self.btn_run.setStyleSheet(
            "font-size: 15px; padding: 12px;"
        )
        self.btn_cancel = QPushButton("■  Cancel")
        self.btn_cancel.setEnabled(False)
        bl.addWidget(self.btn_run)
        bl.addWidget(self.btn_cancel)
        layout.addLayout(bl)

        # Progress
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(250)
        layout.addWidget(self.log)

        layout.addStretch()

        # ── Internal state ───────────────────────────────────────
        self._worker: Optional[OptimWorker] = None
        self._engine: Optional[OptimizationEngine] = None

    # ── Public API ───────────────────────────────────────────────

    def run_optimisation(self, protocol: Protocol) -> None:
        """Start optimisation in a background thread.

        Safe to call multiple times — the previous worker (if any) is
        cleaned up first.
        """
        # Clean up any lingering previous worker
        self._cleanup_worker()

        # Reset UI
        self.log.clear()
        self.progress.setValue(0)
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)

        mode = protocol.constraints.event_count_mode.value
        self.log.append(f"Mode: {mode.upper()}")
        if protocol.constraints.is_auto:
            lo, hi, step = protocol.feasible_event_range()
            self.log.append(
                f"Auto sweep: n ∈ [{lo}, {hi}] step={step}"
            )
        self.log.append(f"Strategy: {self.strategy.current_text}")
        self.log.append(f"Iterations: {self.n_iter.value}\n")

        seed = self.seed.value if self.seed.value > 0 else None

        self._engine = OptimizationEngine(
            protocol=protocol,
            strategy=self.strategy.current_text,
            n_iterations=self.n_iter.value,
            population_size=self.pop_size.value,
            n_keep=self.n_keep.value,
            weights={
                "detection": self.w_det.value,
                "estimation": self.w_est.value,
            },
            seed=seed,
        )

        self._worker = OptimWorker(self._engine)

        # Connect signals (fresh connections each time)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)

        self._worker.start()

    # ── Slots ────────────────────────────────────────────────────

    def _on_progress(
        self, it: int, total: int, best: float, nv: int, msg: str,
    ) -> None:
        pct = int(it / max(total, 1) * 100)
        self.progress.setValue(min(pct, 99))
        self.log.append(
            f"[{it}/{total}]  best={best:.6f}  valid={nv}  {msg}"
        )
        # Auto-scroll
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum()
        )

    def _on_finished(self, result: OptimizationResult) -> None:
        self._restore_ui()
        self.progress.setValue(100)

        n = len(result.candidates)
        self.log.append(
            f"\n✓ Done in {result.elapsed_seconds:.1f}s — "
            f"{n} candidates."
        )
        if result.auto_mode_used and result.best_event_count:
            self.log.append(
                f"  Best event count per condition: "
                f"{result.best_event_count}"
            )

        self.optimisation_done.emit(result)
        self._cleanup_worker()

    def _on_error(self, msg: str) -> None:
        self._restore_ui()
        self.log.append(f"\n✗ ERROR: {msg}")
        QMessageBox.critical(self, "Optimisation error", msg)
        self._cleanup_worker()

    def _on_cancel_clicked(self) -> None:
        self.log.append("\n⚠ Cancellation requested…")
        if self._engine is not None:
            self._engine.cancel()
        # Don't call _cleanup_worker here — let the thread finish
        # naturally, which will trigger _on_finished or _on_error.

    # ── Helpers ──────────────────────────────────────────────────

    def _restore_ui(self) -> None:
        """Re-enable the Run button and disable Cancel."""
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def _cleanup_worker(self) -> None:
        """Safely dispose of the previous worker thread."""
        if self._worker is not None:
            # Disconnect all signals to avoid stale connections
            try:
                self._worker.progress.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self._worker.finished.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self._worker.error.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.btn_cancel.clicked.disconnect(self._on_cancel_clicked)
            except (TypeError, RuntimeError):
                pass

            self._worker.cleanup()
            self._worker = None

        self._engine = None


# ════════════════════════════════════════════════════════════════════
#  6. Results panel
# ════════════════════════════════════════════════════════════════════

class ResultsPanel(QWidget):
    """Display metrics tables and diagnostic plots for best candidates."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # Candidate selector
        top = QHBoxLayout()
        top.addWidget(QLabel("Candidate:"))
        self.selector = QComboBox()
        self.selector.currentIndexChanged.connect(self._show_candidate)
        top.addWidget(self.selector)
        self.auto_label = QLabel("")
        self.auto_label.setStyleSheet("color: #4caf50; font-weight: bold;")
        top.addWidget(self.auto_label)
        top.addStretch()
        layout.addLayout(top)

        # Splitter: metrics table | plot tabs
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch,
        )
        self.metrics_table.setMinimumWidth(320)
        splitter.addWidget(self.metrics_table)

        self.plot_tabs = QTabWidget()
        self.canvases: Dict[str, MplCanvas] = {}
        for name in [
            "Timeline", "Regressors", "Design Matrix",
            "Correlation", "Covariance", "VIF",
            "Efficiency", "ISI", "HRF", "Transitions",
            "Balance",
        ]:
            canvas = MplCanvas(self, width=8, height=5, dpi=100)
            scroll = QScrollArea()
            scroll.setWidget(canvas)
            scroll.setWidgetResizable(True)
            self.plot_tabs.addTab(scroll, name)
            self.canvases[name] = canvas
        splitter.addWidget(self.plot_tabs)

        splitter.setSizes([350, 900])
        layout.addWidget(splitter)

        self._candidates: List[DesignCandidate] = []
        self._protocol: Optional[Protocol] = None
        self._plotter: Optional[DesignPlotter] = None

    def set_results(
        self,
        candidates: List[DesignCandidate],
        protocol: Protocol,
        auto_mode: bool = False,
        best_n: Optional[int] = None,
    ) -> None:
        self._candidates = candidates
        self._protocol = protocol
        self._plotter = DesignPlotter(protocol)

        if auto_mode and best_n:
            self.auto_label.setText(
                f"AUTO mode — optimal: {best_n} events/condition"
            )
        else:
            self.auto_label.setText("")

        self.selector.blockSignals(True)
        self.selector.clear()
        for i, c in enumerate(candidates):
            n_ev = c.n_events
            n_cond = protocol.n_conditions
            per_cond = n_ev // n_cond if n_cond else n_ev
            self.selector.addItem(
                f"#{i + 1}  Eff={c.metrics.efficiency_combined:.6f}"
                f"  ({per_cond} ev/cond)"
            )
        self.selector.blockSignals(False)
        if candidates:
            self.selector.setCurrentIndex(0)
            self._show_candidate(0)

    def _show_candidate(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._candidates):
            return
        cand = self._candidates[idx]
        pl = self._plotter
        if not pl:
            return

        m = cand.metrics
        n_cond = self._protocol.n_conditions if self._protocol else 0
        per_cond = cand.n_events // n_cond if n_cond else cand.n_events

        rows = [
            ("Events per condition", str(per_cond)),
            ("Total events", str(cand.n_events)),
            ("Efficiency (detection)", f"{m.efficiency_detection:.6f}"),
            ("Efficiency (estimation)", f"{m.efficiency_estimation:.6f}"),
            ("Efficiency (combined)", f"{m.efficiency_combined:.6f}"),
            ("Condition number", f"{m.condition_number:.1f}"),
            ("Max |r|", f"{m.max_abs_correlation:.4f}"),
            ("Mean |r|", f"{m.mean_abs_correlation:.4f}"),
            ("Max VIF", f"{m.max_vif:.3f}"),
            ("ISI mean", f"{m.isi_mean:.2f} s"),
            ("ISI std", f"{m.isi_std:.2f} s"),
            ("ISI range", f"[{m.isi_min:.1f}, {m.isi_max:.1f}] s"),
            ("Consecutive repeats", str(m.n_consecutive_repeats)),
        ]
        if m.vif:
            for name, val in m.vif.items():
                rows.append((f"VIF({name})", f"{val:.3f}"))
        if m.pairwise_efficiency:
            for name, val in m.pairwise_efficiency.items():
                rows.append((f"PW Eff({name})", f"{val:.2f}"))

        self.metrics_table.setRowCount(len(rows))
        for i, (metric, value) in enumerate(rows):
            self.metrics_table.setItem(i, 0, QTableWidgetItem(metric))
            self.metrics_table.setItem(i, 1, QTableWidgetItem(value))

        # Plots
        import matplotlib.pyplot as plt

        plot_map = {
            "Timeline": pl.plot_timeline,
            "Regressors": pl.plot_regressors,
            "Design Matrix": pl.plot_design_matrix,
            "Correlation": pl.plot_correlation,
            "Covariance": pl.plot_covariance,
            "VIF": pl.plot_vif,
            "Efficiency": pl.plot_efficiency,
            "ISI": pl.plot_isi,
            "HRF": lambda _c: pl.plot_hrf(),
            "Transitions": pl.plot_transitions,
            "Balance": pl.plot_balance,
        }
        for name, fn in plot_map.items():
            try:
                fig = fn(cand)
                canvas = self.canvases[name]
                canvas.replace_figure(fig)
            except Exception:
                pass


# ════════════════════════════════════════════════════════════════════
#  7. Comparison panel
# ════════════════════════════════════════════════════════════════════

class ComparisonPanel(QWidget):
    """Side-by-side comparison of multiple candidates."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self.table = QTableWidget()
        layout.addWidget(self.table)

        self.canvas = MplCanvas(self, width=14, height=5, dpi=100)
        layout.addWidget(self.canvas)

        self.convergence_canvas = MplCanvas(self, width=14, height=4, dpi=100)
        layout.addWidget(self.convergence_canvas)

    def set_results(
        self,
        candidates: List[DesignCandidate],
        protocol: Protocol,
        history: List[float],
    ) -> None:
        headers = [
            "#", "Ev/cond", "Eff(det)", "Eff(est)", "Eff(comb)",
            "Max|r|", "MaxVIF", "Cond#", "ISI mean", "Repeats",
        ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(candidates))
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch,
        )

        n_cond = protocol.n_conditions

        for i, c in enumerate(candidates):
            m = c.metrics
            per_cond = c.n_events // n_cond if n_cond else c.n_events
            vals = [
                str(i + 1),
                str(per_cond),
                f"{m.efficiency_detection:.6f}",
                f"{m.efficiency_estimation:.6f}",
                f"{m.efficiency_combined:.6f}",
                f"{m.max_abs_correlation:.4f}",
                f"{m.max_vif:.3f}",
                f"{m.condition_number:.1f}",
                f"{m.isi_mean:.2f}",
                str(m.n_consecutive_repeats),
            ]
            for j, v in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(v))

        plotter = DesignPlotter(protocol)
        try:
            fig = plotter.plot_comparison(candidates)
            self.canvas.replace_figure(fig)
        except Exception:
            pass

        if history:
            try:
                fig_c = plotter.plot_convergence(history)
                self.convergence_canvas.replace_figure(fig_c)
            except Exception:
                pass


# ════════════════════════════════════════════════════════════════════
#  8. Export panel
# ════════════════════════════════════════════════════════════════════

class ExportPanel(QWidget):
    """Export designs in multiple formats."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self.btn_tsv = QPushButton("Export TSV (BIDS)")
        self.btn_fsl = QPushButton("Export FSL 3-column")
        self.btn_spm = QPushButton("Export SPM onsets")
        self.btn_afni = QPushButton("Export AFNI timing")
        self.btn_pdf = QPushButton("Export PDF report")
        self.btn_json = QPushButton("Export summary JSON")
        self.btn_par = QPushButton("Export .par file")
        self.btn_all = QPushButton("Export ALL formats")
        self.btn_all.setStyleSheet(
            "font-size: 14px; padding: 12px; background: #2e7d32;"
        )

        for btn in (
            self.btn_tsv, self.btn_fsl, self.btn_spm,
            self.btn_afni, self.btn_pdf, self.btn_json,
            self.btn_par, self.btn_all,
        ):
            layout.addWidget(btn)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)

        self._candidates: List[DesignCandidate] = []
        self._protocol: Optional[Protocol] = None

        self.btn_tsv.clicked.connect(lambda: self._export("tsv"))
        self.btn_fsl.clicked.connect(lambda: self._export("fsl"))
        self.btn_spm.clicked.connect(lambda: self._export("spm"))
        self.btn_afni.clicked.connect(lambda: self._export("afni"))
        self.btn_pdf.clicked.connect(lambda: self._export("pdf"))
        self.btn_json.clicked.connect(lambda: self._export("json"))
        self.btn_par.clicked.connect(lambda: self._export("par"))
        self.btn_all.clicked.connect(lambda: self._export("all"))

    def set_data(
        self,
        candidates: List[DesignCandidate],
        protocol: Protocol,
    ) -> None:
        self._candidates = candidates
        self._protocol = protocol

    def _export(self, fmt: str) -> None:
        if not self._candidates or not self._protocol:
            QMessageBox.warning(self, "No data", "Run optimisation first.")
            return

        directory = QFileDialog.getExistingDirectory(
            self, "Select output directory",
        )
        if not directory:
            return

        out = Path(directory)
        exporter = Exporter(self._protocol)

        for i, cand in enumerate(self._candidates):
            prefix = f"design_{i + 1:03d}"
            try:
                if fmt in ("tsv", "all"):
                    p = exporter.to_tsv(cand, out / f"{prefix}.tsv")
                    self.log.append(f"✓ {p}")
                if fmt in ("fsl", "all"):
                    ps = exporter.to_fsl(cand, out / f"{prefix}_fsl")
                    for p in ps:
                        self.log.append(f"✓ {p}")
                if fmt in ("spm", "all"):
                    p = exporter.to_spm_mat(cand, out / f"{prefix}_spm")
                    self.log.append(f"✓ {p}")
                if fmt in ("afni", "all"):
                    ps = exporter.to_afni(cand, out / f"{prefix}_afni")
                    for p in ps:
                        self.log.append(f"✓ {p}")
                if fmt in ("pdf", "all"):
                    p = exporter.to_pdf(cand, out / f"{prefix}_report")
                    self.log.append(f"✓ {p}")
                if fmt in ("json", "all"):
                    p = exporter.to_summary_json(
                        cand, out / f"{prefix}_summary.json",
                    )
                    self.log.append(f"✓ {p}")
                if fmt in ("par", "all"):
                    p = exporter.to_par(cand, out / f"{prefix}.par")
                    self.log.append(f"✓ {p}")
            except Exception as exc:
                self.log.append(f"✗ Error exporting #{i + 1}: {exc}")

        self.log.append(f"\nExport complete → {out}")