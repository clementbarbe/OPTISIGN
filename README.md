# NeuroDesign Optimizer

Professional fMRI experimental design optimization suite with GUI.

## Features

- **Multi-paradigm**: event-related, block, and mixed designs
- **HRF library**: canonical, 7T-BOLD, VASO, temporal/dispersion derivatives, FIR
- **Optimization engines**: random search, genetic algorithm, simulated annealing
- **Rich metrics**: A-optimality, VIF, condition number, contrast efficiency, power
- **Modern GUI**: real-time preview, interactive plots, side-by-side comparison
- **Universal export**: TSV, SPM, FSL, AFNI, PDF reports

## Installation

```bash
pip install -e .
```

# Usage

```bash
# Launch GUI
python run.py

# Scripting example
python example.py
```

# Requirements

    Python ≥ 3.10
    NumPy, SciPy, Matplotlib, PyQt6
