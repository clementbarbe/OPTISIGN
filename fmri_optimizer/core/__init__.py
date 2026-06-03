"""Core data structures for protocols, scanners, constraints, contrasts."""

from fmri_optimizer.core.types import Event, NullEvent, DesignCandidate, DesignMetrics
from fmri_optimizer.core.scanner import ScannerParams
from fmri_optimizer.core.protocol import Condition, Protocol
from fmri_optimizer.core.constraints import DesignConstraints
from fmri_optimizer.core.contrasts import Contrast

__all__ = [
    "Event", "NullEvent", "DesignCandidate", "DesignMetrics",
    "ScannerParams", "Condition", "Protocol",
    "DesignConstraints", "Contrast",
]