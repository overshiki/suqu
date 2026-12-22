"""Offline QCIS CZ coupler calibration and verification helper.

Sweeps the coupler flux envelope's ``peak_amp`` and ``duration_ns`` through
the normal QCIS compiler and the existing Suqu engine, measures the diagonal
phases and |2> leakage of the two-qubit pulse in the computational subspace,
and emits a coupler calibration entry (including residual local Z phases in
``qubit_phases_rad``) for the best point.

All coupler numbers are user inputs.  This script does not hard-code hardware
calibration data for any chip and makes no fidelity claim about a real device.
Without ``--peak-amps``/``--durations-ns`` it verifies the coupler flux that is
already in the calibration table instead of sweeping.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _common import cli  # noqa: E402
from suqu_experiment.cz_calibration import (  # noqa: E402
    sweep_cz_calibration,
    verify_cz_calibration,
)


NOTE = (
    "All coupler numbers are user-supplied calibration inputs. This helper "
    "does not hard-code Zuchongzhi calibration data and makes no Zuchongzhi "
    "or other hardware fidelity claim; verify any point against your own "
    "device model or measurement before use."
)


def _parse_floats(text: str) -> list[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("empty comma-separated list")
    return values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--circuit", required=True, type=Path)
    parser.add_argument("--coupler", required=True)
    parser.add_argument(
        "--peak-amps",
        help="comma-separated coupler flux peak amplitudes in GHz",
    )
    parser.add_argument(
        "--durations-ns",
        help="comma-separated coupler flux durations in ns",
    )
    parser.add_argument(
        "--target-phase-deg",
        type=float,
        default=180.0,
        help="desired conditional phase in degrees (default 180)",
    )
    parser.add_argument(
        "--max-leakage",
        type=float,
        default=None,
        help="optional upper bound on |2> leakage when selecting a point",
    )
    parser.add_argument(
        "--frame",
        help="override calibration frame (rotating or lab)",
    )
    parser.add_argument("--compiler")
    parser.add_argument("--engine")
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    return parser


@cli
def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = _build_parser()
    args = parser.parse_args(argv)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    circuit = json.loads(args.circuit.read_text(encoding="utf-8"))
    target_phase = math.radians(args.target_phase_deg)
    if (args.peak_amps is None) != (args.durations_ns is None):
        parser.error("--peak-amps and --durations-ns must be given together")
    if args.peak_amps is None:
        point = verify_cz_calibration(
            args.coupler,
            calibration,
            circuit,
            frame=args.frame,
            compiler=args.compiler,
            engine=args.engine,
        )
        report: dict[str, Any] = {
            "schema": "suqu-qcis-cz-calibration-v1",
            "mode": "verify",
            "coupler": args.coupler,
            "target_phase_rad": target_phase,
            "point": point.to_dict(),
            "note": NOTE,
        }
        print(
            f"verify {args.coupler}: peak_amp={point.peak_amp} "
            f"duration_ns={point.duration_ns} "
            f"conditional_phase_rad={point.conditional_phase_rad} "
            f"leakage={point.leakage} "
            f"qubit_phases_rad={list(point.qubit_phases_rad)}"
        )
    else:
        result = sweep_cz_calibration(
            args.coupler,
            calibration,
            circuit,
            peak_amps=_parse_floats(args.peak_amps),
            durations_ns=_parse_floats(args.durations_ns),
            target_phase_rad=target_phase,
            max_leakage=args.max_leakage,
            frame=args.frame,
            compiler=args.compiler,
            engine=args.engine,
        )
        report = {
            "schema": "suqu-qcis-cz-calibration-v1",
            "mode": "sweep",
            "coupler": args.coupler,
            "target_phase_rad": target_phase,
            "max_leakage": args.max_leakage,
            "points": [point.to_dict() for point in result.points],
            "selected": result.selected.to_dict(),
            "coupler_entry": result.coupler_entry,
            "note": NOTE,
        }
        selected = result.selected
        print(
            f"sweep {args.coupler}: {len(result.points)} points; selected "
            f"peak_amp={selected.peak_amp} duration_ns={selected.duration_ns} "
            f"conditional_phase_rad={selected.conditional_phase_rad} "
            f"leakage={selected.leakage} "
            f"qubit_phases_rad={list(selected.qubit_phases_rad)}"
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    main()
