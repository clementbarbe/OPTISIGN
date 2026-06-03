"""Allow ``python -m fmri_optimizer``."""

import sys
from fmri_optimizer.gui.app import launch


def main() -> None:
    launch(sys.argv)

if __name__ == "__main__":
    main()