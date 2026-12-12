#!/usr/bin/env python3
"""Parameterized multi-qubit coupler-flux sweep parity with independent references."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("fixture")
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    p = fixture["provenance"]
    assert not p["imports_pysuqu"] and not p["imports_qutip"]
    assert not p["uses_cache"] and not p["uses_engine_output_as_reference"]

    base_spec = fixture["base_spec"]
    points = fixture["coupler_flux_points"]
    expected = fixture["sweep_expected"]
    tolerance = fixture["tolerance"]

    # Build flux patches preserving the base flux matrix, varying only flux[2,2].
    sweep = []
    for point in points:
        flux = [row[:] for row in base_spec["flux"]]
        flux[2][2] = point
        sweep.append({"flux": flux})

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        spec = directory / "fgf.json"
        sweep_path = directory / "sweep.json"
        programs_path = directory / "programs.json"
        spec.write_text(json.dumps(base_spec), encoding="utf-8")
        sweep_path.write_text(json.dumps(sweep), encoding="utf-8")

        result = subprocess.run(
            [args.compiler, str(spec), "--sweep", str(sweep_path), "--coupling", "-o", str(programs_path)],
            text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        document = json.loads(programs_path.read_text(encoding="utf-8"))
        assert document["version"] == 1
        programs = document["programs"]
        assert len(programs) == len(points), (len(programs), len(points))

        geff_values = []
        for index, (program, expected_point) in enumerate(zip(programs, expected)):
            ir = directory / f"sweep-{index}.ir.json"
            ir.write_text(json.dumps(program), encoding="utf-8")
            run = subprocess.run([args.engine, str(ir)], text=True, capture_output=True, timeout=300)
            assert run.returncode == 0, run.stderr
            metrics = json.loads(run.stdout)["coupling_metrics"]
            assert metrics["state_index"] == expected_point["state_index"], (index, metrics["state_index"], expected_point["state_index"])
            for key in ("qubit1_f01", "qubit2_f01", "coupler_f01", "qc_g", "qq_g", "qq_geff"):
                actual = metrics["values"][key]
                exp = expected_point[key]
                allowed = tolerance["absolute"] + tolerance["relative"] * max(abs(actual), abs(exp))
                assert abs(actual - exp) <= allowed, (index, key, actual, exp)
            geff_values.append(metrics["values"]["qq_geff"])
        print(f"PASS coupler-flux sweep: {len(points)} points, qq_geff tracks reference")

        # Turnoff behavior: coupling is minimized at the largest coupler flux.
        turnoff_index = min(range(len(geff_values)), key=lambda i: geff_values[i])
        assert points[turnoff_index] == max(points), (
            "turnoff should occur at the largest coupler flux", points[turnoff_index])
        print(f"PASS turnoff at flux={points[turnoff_index]} (min qq_geff={geff_values[turnoff_index]:.8f})")


if __name__ == "__main__":
    main()
