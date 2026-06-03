"""
Main application window.

Assembles all panels into a tabbed interface and orchestrates
data flow between them.
"""

from __future__ import annotations

import json
import sys
from typing import List, Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget,
    QStatusBar, QMessageBox, QFileDialog,
)
from PyQt6.QtGui import QAction

from fmri_optimizer.core.scanner import ScannerParams
from fmri_optimizer.core.protocol import Protocol
from fmri_optimizer.core.contrasts import Contrast
from fmri_optimizer.core.types import DesignCandidate
from fmri_optimizer.optimization.engine import OptimizationResult
from fmri_optimizer.gui.panels import (
    ProtocolPanel,
    ConditionsPanel,
    ConstraintsPanel,
    HRFPanel,
    OptimizationPanel,
    ResultsPanel,
    ComparisonPanel,
    ExportPanel,
)
from fmri_optimizer.gui.styles import DARK_STYLE, LIGHT_STYLE


class MainWindow(QMainWindow):
    """Central application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("NeuroDesign Optimizer — fMRI Design Suite")
        self.setMinimumSize(1280, 800)
        self.resize(1600, 1000)

        self._build_menu()
        self._build_tabs()
        self._connect_signals()

        self.statusBar().showMessage(
            "Ready — configure protocol and run optimisation."
        )
        self._apply_style(dark=True)

    # ── Menu ─────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        bar = self.menuBar()

        file_menu = bar.addMenu("&File")

        act_import = QAction("Import protocol…", self)
        act_import.triggered.connect(self._import_protocol)
        file_menu.addAction(act_import)

        act_export = QAction("Export protocol…", self)
        act_export.triggered.connect(self._export_protocol)
        file_menu.addAction(act_export)

        file_menu.addSeparator()
        act_quit = QAction("Quit", self)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        view_menu = bar.addMenu("&View")
        act_dark = QAction("Dark theme", self)
        act_dark.triggered.connect(lambda: self._apply_style(dark=True))
        act_light = QAction("Light theme", self)
        act_light.triggered.connect(lambda: self._apply_style(dark=False))
        view_menu.addAction(act_dark)
        view_menu.addAction(act_light)

        help_menu = bar.addMenu("&Help")
        act_about = QAction("About", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    # ── Tabs ─────────────────────────────────────────────────────

    def _build_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.protocol_panel = ProtocolPanel()
        self.conditions_panel = ConditionsPanel()
        self.constraints_panel = ConstraintsPanel()
        self.hrf_panel = HRFPanel()
        self.optim_panel = OptimizationPanel()
        self.results_panel = ResultsPanel()
        self.comparison_panel = ComparisonPanel()
        self.export_panel = ExportPanel()

        self.tabs.addTab(self.protocol_panel, "① Scanner")
        self.tabs.addTab(self.conditions_panel, "② Conditions")
        self.tabs.addTab(self.constraints_panel, "③ Constraints")
        self.tabs.addTab(self.hrf_panel, "④ HRF")
        self.tabs.addTab(self.optim_panel, "⑤ Optimisation")
        self.tabs.addTab(self.results_panel, "⑥ Results")
        self.tabs.addTab(self.comparison_panel, "⑦ Comparison")
        self.tabs.addTab(self.export_panel, "⑧ Export")

    # ── Signals ──────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self.optim_panel.btn_run.clicked.connect(self._start_optimisation)
        self.optim_panel.optimisation_done.connect(self._on_results)

    # ── Actions ──────────────────────────────────────────────────

    def _build_protocol(self) -> Protocol:
        """Assemble the current Protocol from all panels."""
        scanner = self.protocol_panel.get_scanner()
        conditions = self.conditions_panel.get_conditions()
        constraints = self.constraints_panel.get_constraints()

        n_cond = len(conditions)
        contrasts = (
            Contrast.pairwise_all(n_cond)
            + Contrast.each_vs_baseline(n_cond)
        )

        return Protocol(
            name="User Protocol",
            scanner=scanner,
            conditions=conditions,
            contrasts=contrasts,
            constraints=constraints,
            hrf_model=self.hrf_panel.hrf_model.current_text,
            design_type=self.protocol_panel.design_type.current_text,
            null_fraction=self.protocol_panel.null_fraction.value,
            polyfit_order=self.protocol_panel.polyfit_order.value,
            hrf_include_deriv_temp=self.hrf_panel.incl_temp.isChecked(),
            hrf_include_deriv_disp=self.hrf_panel.incl_disp.isChecked(),
        )

    def _start_optimisation(self) -> None:
        try:
            protocol = self._build_protocol()
            warnings = protocol.validate()
            if warnings:
                msg = "\n".join(f"⚠ {w}" for w in warnings)
                reply = QMessageBox.warning(
                    self, "Validation warnings", msg,
                    QMessageBox.StandardButton.Ok
                    | QMessageBox.StandardButton.Cancel,
                )
                if reply == QMessageBox.StandardButton.Cancel:
                    return
            self.statusBar().showMessage("Optimisation running…")
            self.optim_panel.run_optimisation(protocol)
        except Exception as exc:
            QMessageBox.critical(self, "Error", str(exc))

    def _on_results(self, result: OptimizationResult) -> None:
        protocol = self._build_protocol()

        self.results_panel.set_results(
            result.candidates,
            protocol,
            auto_mode=result.auto_mode_used,
            best_n=result.best_event_count,
        )
        self.comparison_panel.set_results(
            result.candidates, protocol, result.convergence_history,
        )
        self.export_panel.set_data(result.candidates, protocol)

        n = len(result.candidates)
        best_eff = (
            result.candidates[0].metrics.efficiency_combined
            if result.candidates else 0
        )
        mode = "AUTO" if result.auto_mode_used else "MANUAL"
        status = (
            f"✓ {mode} complete — {n} candidates, "
            f"best efficiency = {best_eff:.6f}  "
            f"({result.elapsed_seconds:.1f}s)"
        )
        if result.auto_mode_used and result.best_event_count:
            status += f"  |  optimal n = {result.best_event_count}/cond"
        self.statusBar().showMessage(status)

        # Switch to results tab
        self.tabs.setCurrentIndex(5)

    # ── Import / Export ──────────────────────────────────────────

    def _import_protocol(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import protocol", "", "JSON files (*.json)",
        )
        if not path:
            return
        try:
            with open(path) as f:
                data = json.load(f)
            self.statusBar().showMessage(f"Imported: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Import error", str(exc))

    def _export_protocol(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export protocol", "protocol.json",
            "JSON files (*.json)",
        )
        if not path:
            return
        try:
            proto = self._build_protocol()
            data = {
                "name": proto.name,
                "scanner": {
                    "field_strength": proto.scanner.field_strength,
                    "tr": proto.scanner.tr,
                    "n_volumes": proto.scanner.n_volumes,
                    "oversampling": proto.scanner.oversampling,
                },
                "conditions": [
                    {
                        "name": c.name, "label": c.label,
                        "duration": c.duration,
                        "frequency": c.frequency, "color": c.color,
                    }
                    for c in proto.conditions
                ],
                "hrf_model": proto.hrf_model,
                "design_type": proto.design_type,
                "constraints": {
                    "event_count_mode": proto.constraints.event_count_mode.value,
                    "n_events_per_condition": proto.constraints.n_events_per_condition,
                    "min_isi": proto.constraints.min_isi,
                    "max_isi": proto.constraints.max_isi,
                    "isi_mean": proto.constraints.isi_mean,
                },
            }
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            self.statusBar().showMessage(f"Exported: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))

    # ── Theme ────────────────────────────────────────────────────

    def _apply_style(self, dark: bool = True) -> None:
        app = QApplication.instance()
        if app:
            app.setStyleSheet(DARK_STYLE if dark else LIGHT_STYLE)

    # ── About ────────────────────────────────────────────────────

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About NeuroDesign Optimizer",
            "<h2>NeuroDesign Optimizer v1.0</h2>"
            "<p>Professional fMRI experimental design optimisation suite.</p>"
            "<p><b>Modes:</b></p>"
            "<ul>"
            "<li><b>MANUAL</b> — Fixed event count per condition</li>"
            "<li><b>AUTO</b> — Optimiser finds the count that maximises "
            "statistical power for the given scan duration</li>"
            "</ul>"
            "<p>Supports event-related, block, and mixed designs with "
            "canonical, 7T-BOLD, VASO HRFs.</p>"
            "<p>Optimisation: random search, genetic algorithm, "
            "simulated annealing.</p>"
            "<p>Export: TSV, FSL, SPM, AFNI, PDF.</p>",
        )


# ════════════════════════════════════════════════════════════════════
#  Launch
# ════════════════════════════════════════════════════════════════════

def launch(argv: Optional[list] = None) -> None:
    """Create QApplication and show the main window."""
    app = QApplication(argv or sys.argv)
    app.setApplicationName("NeuroDesign Optimizer")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())