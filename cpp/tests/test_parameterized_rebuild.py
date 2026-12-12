#!/usr/bin/env python3
"""Parameterized rebuild and flux-sweep parity without caching."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def scalar(value):
    return complex(value) if isinstance(value, (int, float)) else complex(value["re"], value["im"])


def matrix(values):
    return np.array([[scalar(value) for value in row] for row in values], dtype=complex)


def compare_matrix(expected, actual, tolerance, label):
    expected, actual = matrix(expected), matrix(actual)
    assert expected.shape == actual.shape, (label, expected.shape, actual.shape)
    np.testing.assert_allclose(
        actual, expected, rtol=tolerance["relative"], atol=tolerance["absolute"],
        err_msg=label,
    )


def compare_snapshot(expected, actual, tolerance, label):
    for name in ("ec", "el", "ej0", "ej"):
        compare_matrix(expected[name], actual[f"{name}_2pi_GHz"], tolerance, f"{label}/{name}")
    compare_matrix(expected["hamiltonian"], actual["hamiltonian_2pi_GHz"], tolerance,
                   f"{label}/hamiltonian")
    # Diagonalize Ej with SciPy here, independently of the engine's eigensolver,
    # to compare the benchmark's eigenvalue output with the rebuilt matrix.
    expected_eigenvalues = np.array(expected["ej_eigenvalues"])
    actual_eigenvalues = np.linalg.eigvalsh(matrix(actual["ej_2pi_GHz"]).real)
    np.testing.assert_allclose(actual_eigenvalues, expected_eigenvalues,
                               rtol=tolerance["relative"], atol=tolerance["absolute"])


def compile_and_run(compiler, engine, base, patch_path, output):
    result = subprocess.run(
        [compiler, str(base), "--patch", str(patch_path), "-o", str(output)],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([engine, str(output)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("fixture")
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    provenance = fixture["provenance"]
    assert not provenance["imports_pysuqu"] and not provenance["imports_qutip"]
    assert not provenance["uses_cache"] and not provenance["uses_engine_output_as_reference"]
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        base = directory / "base.json"
        patch = directory / "patch.json"
        ir = directory / "rebuild.ir.json"
        base.write_text(json.dumps(fixture["base_spec"]), encoding="utf-8")
        patch.write_text(json.dumps(fixture["element_patch"]), encoding="utf-8")
        actual = compile_and_run(args.compiler, args.engine, base, patch, ir)
        compare_snapshot(fixture["element_rebuild"], actual, fixture["tolerance"], "element_rebuild")
        unchanged = {f"{name}_2pi_GHz": actual[f"{name}_2pi_GHz"] for name in ("ec", "el", "ej0")}

        sweep_path = directory / "sweep.json"
        sweep_ir = directory / "sweep-programs.json"
        sweep_path.write_text(
            json.dumps([{"flux": [[flux]]} for flux in fixture["flux_sweep"]]),
            encoding="utf-8",
        )
        result = subprocess.run(
            [args.compiler, str(base), "--patch", str(patch), "--sweep", str(sweep_path)],
            text=True, capture_output=True,
        )
        assert result.returncode == 2, "compile modes must be mutually exclusive"
        # Apply the element patch first in the fixture input, then run a fresh
        # sequential flux-only rebuild series from that changed state.
        patched_base = directory / "patched-base.json"
        patched_base.write_text(json.dumps(fixture["element_rebuild"]["spec"]), encoding="utf-8")
        result = subprocess.run(
            [args.compiler, str(patched_base), "--sweep", str(sweep_path), "-o", str(sweep_ir)],
            text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        programs_document = json.loads(sweep_ir.read_text(encoding="utf-8"))
        assert programs_document["version"] == 1
        programs = programs_document["programs"]
        assert len(programs) == len(fixture["flux_sweep"])
        seen_hamiltonians = []
        for index, (program, expected) in enumerate(zip(programs, fixture["flux_sweep_expected"])):
            path = directory / f"sweep-{index}.ir.json"
            path.write_text(json.dumps(program), encoding="utf-8")
            actual = json.loads(subprocess.run(
                [args.engine, str(path)], text=True, capture_output=True, check=True
            ).stdout)
            compare_snapshot(expected, actual, fixture["tolerance"], f"flux_sweep[{index}]")
            for name in ("ec", "el", "ej0"):
                assert actual[f"{name}_2pi_GHz"] == unchanged[f"{name}_2pi_GHz"], (
                    "flux-only rebuild changed", name, index
                )
            seen_hamiltonians.append(actual["hamiltonian_2pi_GHz"])
        assert len({json.dumps(value) for value in seen_hamiltonians}) == len(seen_hamiltonians), (
            "sequential rebuilds returned a stale Hamiltonian"
        )
        # Match the benchmark's scalar and explicit vector flux updates too.
        for name, flux, expected in [
            ("scalar_flux_rebuild", [[0.08]], fixture["scalar_flux_rebuild"]),
            ("vector_flux_rebuild", [[0.06, 0.03]], fixture["vector_flux_rebuild"]),
        ]:
            patch.write_text(json.dumps({"flux": flux}), encoding="utf-8")
            actual = compile_and_run(args.compiler, args.engine, patched_base, patch, ir)
            compare_snapshot(expected, actual, fixture["tolerance"], name)
        # Returning to a previous flux must recompute the original result, not
        # retrieve a stale object or mutate an earlier snapshot.
        repeat_path = directory / "repeat.json"
        repeat_path.write_text(json.dumps([{"flux": [[fixture["flux_sweep"][0]]]}]), encoding="utf-8")
        result = subprocess.run(
            [args.compiler, str(patched_base), "--sweep", str(repeat_path), "-o", str(sweep_ir)],
            text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        repeat_program = json.loads(sweep_ir.read_text())["programs"][0]
        repeat_file = directory / "repeat.ir.json"
        repeat_file.write_text(json.dumps(repeat_program), encoding="utf-8")
        repeated = json.loads(subprocess.run(
            [args.engine, str(repeat_file)], text=True, capture_output=True, check=True
        ).stdout)
        compare_snapshot(fixture["flux_sweep_expected"][0], repeated, fixture["tolerance"],
                         "repeat_rebuild")
        assert seen_hamiltonians[0] == repeated["hamiltonian_2pi_GHz"]
    print("PASS full element rebuild matrices, eigenvalues, and Hamiltonian")
    print("PASS sequential scalar flux rebuilds, unchanged Ec/El/Ej0, and repeat determinism")


if __name__ == "__main__":
    main()
