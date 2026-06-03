"""Reusable custom widgets: matplotlib canvas, labelled spinners, etc."""

from __future__ import annotations

from typing import Optional

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QDoubleSpinBox, QSpinBox, QComboBox, QGroupBox,
    QFormLayout, QSizePolicy,
)
from PyQt6.QtCore import Qt


class MplCanvas(FigureCanvasQTAgg):
    """Embeddable Matplotlib canvas."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        width: float = 8,
        height: float = 5,
        dpi: int = 100,
    ) -> None:
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)

    def replace_figure(self, fig: Figure) -> None:
        """Replace the entire figure and redraw."""
        self.fig = fig
        self.figure = fig      # matplotlib internal attr
        self.draw()


class LabelledSpin(QWidget):
    """Horizontal label + QDoubleSpinBox."""

    def __init__(
        self,
        label: str,
        value: float = 0.0,
        lo: float = 0.0,
        hi: float = 9999.0,
        step: float = 0.1,
        decimals: int = 2,
        suffix: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setFixedWidth(140)
        layout.addWidget(lbl)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setDecimals(decimals)
        self.spin.setValue(value)
        if suffix:
            self.spin.setSuffix(f" {suffix}")
        layout.addWidget(self.spin)

    @property
    def value(self) -> float:
        return self.spin.value()

    @value.setter
    def value(self, v: float) -> None:
        self.spin.setValue(v)


class LabelledIntSpin(QWidget):
    """Horizontal label + QSpinBox."""

    def __init__(
        self,
        label: str,
        value: int = 0,
        lo: int = 0,
        hi: int = 99999,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setFixedWidth(140)
        layout.addWidget(lbl)
        self.spin = QSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setValue(value)
        layout.addWidget(self.spin)

    @property
    def value(self) -> int:
        return self.spin.value()

    @value.setter
    def value(self, v: int) -> None:
        self.spin.setValue(v)


class LabelledCombo(QWidget):
    """Horizontal label + QComboBox."""

    def __init__(
        self,
        label: str,
        items: list[str],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setFixedWidth(140)
        layout.addWidget(lbl)
        self.combo = QComboBox()
        self.combo.addItems(items)
        layout.addWidget(self.combo)

    @property
    def current_text(self) -> str:
        return self.combo.currentText()