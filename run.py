#!/usr/bin/env python3
"""Entry point — launches the NeuroDesign Optimizer GUI."""

import sys

def main() -> None:
    from fmri_optimizer.gui.app import launch
    launch(sys.argv)

if __name__ == "__main__":
    main()