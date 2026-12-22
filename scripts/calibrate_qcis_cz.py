#!/usr/bin/env python3
"""Entry point for the offline QCIS CZ coupler calibration helper.

The implementation lives in ``demo/suqu-experiment`` so it shares the Python
front end, engine wrapper and tests.  Run with ``--help`` for the sweep and
verification options; all coupler calibration numbers are user inputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "demo" / "suqu-experiment"
for entry in (DEMO / "scripts", DEMO):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from calibrate_qcis_cz import main  # noqa: E402

if __name__ == "__main__":
    main()
