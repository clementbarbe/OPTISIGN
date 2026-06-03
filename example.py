#!/usr/bin/env python3
"""
Headless example: optimise a 4-condition somatotopy design at 7 T
and export the best schedule.
"""

from pathlib import Path

from fmri_optimizer.core.scanner import ScannerParams
from fmri_optimizer.core.protocol import Condition, Protocol
from fmri_optimizer.core.constraints import DesignConstraints
from fmri_optimizer.core.contrasts import Contrast
from fmri_optimizer.optimization.engine import OptimizationEngine
from fmri_optimizer.export.formats import Exporter


def main() -> None:
    # ── Scanner ──────────────────────────────────────────────────────
    scanner = ScannerParams(
        field_strength=7.0,
        tr=2.0,
        n_volumes=480,
        oversampling=0.1,
    )

    # ── Conditions ───────────────────────────────────────────────────
    conds = [
        Condition(name="D1", label="Index",       duration=0.5,
                  frequency=1.0, color="#e41a1c"),
        Condition(name="D2", label="Middle",      duration=0.5,
                  frequency=1.0, color="#377eb8"),
        Condition(name="D3", label="Ring",        duration=0.5,
                  frequency=1.0, color="#4daf4a"),
        Condition(name="D4", label="Little",      duration=0.5,
                  frequency=1.0, color="#984ea3"),
    ]

    # ── Contrasts ────────────────────────────────────────────────────
    contrasts = [
        Contrast.pairwise_all(len(conds)),
        Contrast.each_vs_baseline(len(conds)),
    ]
    flat_contrasts = [c for group in contrasts for c in group]

    # ── Constraints ──────────────────────────────────────────────────
    constraints = DesignConstraints(
        min_isi=4.0,
        max_isi=16.0,
        no_immediate_repeat=True,
        n_events_per_condition=27,
    )

    # ── Protocol ─────────────────────────────────────────────────────
    protocol = Protocol(
        name="Somatotopy 7T",
        scanner=scanner,
        conditions=conds,
        contrasts=flat_contrasts,
        constraints=constraints,
        hrf_model="7T_BOLD",
        design_type="event_related",
        null_fraction=0.0,
    )

    # ── Optimise ─────────────────────────────────────────────────────
    engine = OptimizationEngine(
        protocol=protocol,
        strategy="genetic",
        n_iterations=5000,
        population_size=80,
        n_keep=5,
        weights={"detection": 0.5, "estimation": 0.5},
        seed=42,
    )

    results = engine.run(verbose=True)

    # ── Export ───────────────────────────────────────────────────────
    out = Path("example_output")
    out.mkdir(exist_ok=True)

    best = results.best()
    exporter = Exporter(protocol)
    exporter.to_tsv(best, out / "best_design.tsv")
    exporter.to_fsl(best, out / "fsl")
    exporter.to_spm_mat(best, out / "spm_onsets.mat")
    exporter.to_afni(best, out / "afni")

    print(f"\n✓ Best combined efficiency: {best.metrics.efficiency_combined:.6f}")
    print(f"  Detection:  {best.metrics.efficiency_detection:.6f}")
    print(f"  Estimation: {best.metrics.efficiency_estimation:.6f}")
    print(f"  Max |r|:    {best.metrics.max_abs_correlation:.4f}")
    print(f"  Max VIF:    {best.metrics.max_vif:.3f}")
    print(f"  Cond #:     {best.metrics.condition_number:.1f}")
    print(f"\nFiles saved to {out}/")


if __name__ == "__main__":
    main()