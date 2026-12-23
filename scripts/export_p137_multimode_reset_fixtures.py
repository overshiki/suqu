#!/usr/bin/env python3
"""Export independent two-qubit/two-resonator LRU/RST product-space fixtures.

Golden matrices are built from first principles with NumPy using the IR v1
left-to-right Kronecker convention (subsystem 0 slowest/leftmost): each reset
qubit contributes a qutrit subsystem followed by its truncated resonator
subsystem, ordered by calibrated mode.  No compiler or engine output is used.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402


FIXTURE = ROOT / "tests" / "fixtures" / "p137_multimode_reset.json"
TWO_PI = 2.0 * np.pi


def sparse_entries(matrix: np.ndarray, tol: float = 1.0e-14) -> list[list[float]]:
    entries: list[list[float]] = []
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = complex(matrix[row, col])
            if abs(value.real) <= tol and abs(value.imag) <= tol:
                continue
            entries.append([row, col, float(value.real), float(value.imag)])
    return entries


def decode(index: int, dims: list[int]) -> list[int]:
    values = [0] * len(dims)
    rest = index
    for position in range(len(dims) - 1, -1, -1):
        values[position] = rest % dims[position]
        rest //= dims[position]
    return values


def encode(values: list[int], dims: list[int]) -> int:
    index = 0
    for value, dim in zip(values, dims):
        index = index * dim + value
    return index


def qubit_energies(qubit: dict) -> list[float]:
    omega01 = TWO_PI * qubit["f01_ghz"]
    anh = TWO_PI * qubit["anharmonicity_ghz"]
    return [0.0, omega01, 2.0 * omega01 + anh]


def product_matrices(calibration: dict, names: list[str]):
    qubits = calibration["qubits"]
    ordered = sorted(names, key=lambda name: qubits[name]["mode"])
    dims: list[int] = []
    for name in ordered:
        levels = qubits[name]["resonator"]["levels"]
        dims.extend([3, levels])
    dim = 1
    for size in dims:
        dim *= size

    free = np.zeros((dim, dim), dtype=complex)
    row_digits = [decode(index, dims) for index in range(dim)]
    for row in range(dim):
        energy = 0.0
        for slot, name in enumerate(ordered):
            qubit = qubits[name]
            resonator_level = row_digits[row][2 * slot + 1]
            energy += qubit_energies(qubit)[row_digits[row][2 * slot]]
            energy += resonator_level * TWO_PI * qubit["resonator"]["frequency_ghz"]
        free[row, row] = energy

    collapse: list[np.ndarray] = []
    for slot, name in enumerate(ordered):
        qubit = qubits[name]
        levels = qubit["resonator"]["levels"]
        kappa = qubit["resonator"]["kappa_per_ns"]
        resonator_position = 2 * slot + 1
        operator = np.zeros((dim, dim), dtype=complex)
        for column in range(dim):
            values = row_digits[column]
            level = values[resonator_position]
            if level > 0:
                upper = list(values)
                upper[resonator_position] = level - 1
                row = encode(upper, dims)
                operator[row, column] = np.sqrt(kappa * level)
        collapse.append(operator)

    def exchange(name: str, kind: str) -> np.ndarray:
        slot = ordered.index(name)
        if kind == "f_lru":
            qubit_a, resonator_a = 2, 0
            qubit_b, resonator_b = 1, 1
        else:
            qubit_a, resonator_a = 1, 0
            qubit_b, resonator_b = 0, 1
        matrix = np.zeros((dim, dim), dtype=complex)
        for column in range(dim):
            values = list(row_digits[column])
            if (
                values[2 * slot] == qubit_b
                and values[2 * slot + 1] == resonator_b
            ):
                values[2 * slot] = qubit_a
                values[2 * slot + 1] = resonator_a
                row = encode(values, dims)
                matrix[row, column] = 1.0
                matrix[column, row] = 1.0
        return matrix

    return ordered, dims, dim, free, collapse, exchange


def copied_qubit(base: dict, *, mode: int, f01: float, anh: float,
                 resonator_freq: float, kappa: float, coupling: float,
                 levels: int, lru_coupling: float, lru_freq: float,
                 rst_f_lru_coupling: float, rst_f_lru_freq: float,
                 rst_e_rst_coupling: float, rst_e_rst_freq: float) -> dict:
    qubit = copy.deepcopy(base)
    qubit["mode"] = mode
    qubit["f01_ghz"] = f01
    qubit["anharmonicity_ghz"] = anh
    qubit["resonator"] = {
        "frequency_ghz": resonator_freq,
        "kappa_per_ns": kappa,
        "coupling_ghz": coupling,
        "levels": levels,
    }
    pulse = {
        "duration_ns": 0.5,
        "padding_ns": 0.05,
        "shape": "table",
        "points": [[0.0, 1.0], [0.4, 1.0]],
    }
    qubit["lru"] = {
        **pulse,
        "frequency_ghz": lru_freq,
        "effective_coupling_ghz": lru_coupling,
    }
    qubit["rst"] = {
        "f_lru": {
            **pulse,
            "frequency_ghz": rst_f_lru_freq,
            "effective_coupling_ghz": rst_f_lru_coupling,
        },
        "e_rst": {
            **pulse,
            "frequency_ghz": rst_e_rst_freq,
            "effective_coupling_ghz": rst_e_rst_coupling,
        },
    }
    return qubit


def build_case(name: str, calibration: dict, program: str,
               drive_specs: list[tuple[str, str]],
               *, include_full_matrices: bool) -> dict:
    ordered, dims, dim, free, collapse, exchange = product_matrices(
        calibration, list(calibration["qubits"].keys())
    )
    qubits = calibration["qubits"]
    drives = []
    for qubit, kind in drive_specs:
        if kind == "f_lru":
            coupling = qubits[qubit]["lru"]["effective_coupling_ghz"]
        else:
            coupling = qubits[qubit]["rst"]["e_rst"]["effective_coupling_ghz"]
        operator = TWO_PI * coupling * exchange(qubit, kind)
        drives.append(
            {
                "qubit": qubit,
                "kind": kind,
                "coupling_ghz": coupling,
                "sparse": sparse_entries(operator),
            }
        )
    case = {
        "name": name,
        "program": program,
        "ordered_qubits": ordered,
        "subsystem_levels": dims,
        "dim": dim,
        "drive_count": len(drives),
        "collapse_count": len(collapse),
        "drive_operators": drives,
        "collapse_operators": [sparse_entries(m) for m in collapse],
        "time_summary": {
            "sample_dt_ns": 0.025,
            "count": 61,
            "final_time_ns": 1.5,
            "pulse_windows_ns": [
                [0.05, 0.45],
                [0.55, 0.95],
                [1.05, 1.45],
            ],
        },
    }
    if include_full_matrices:
        case["free_hamiltonian_sparse"] = sparse_entries(free)
        case["static_hamiltonian_sparse"] = []
    return case


def build() -> dict:
    p136 = json.loads(
        (ROOT / "tests" / "fixtures" / "p136_reset_physics.json").read_text()
    )
    base = p136["calibration"]["qubits"]["Q01"]
    q01 = copied_qubit(
        base,
        mode=0,
        f01=4.2,
        anh=-0.21,
        resonator_freq=6.5,
        kappa=0.05,
        coupling=0.02,
        levels=2,
        lru_coupling=0.03,
        lru_freq=1.82,
        rst_f_lru_coupling=0.03,
        rst_f_lru_freq=1.82,
        rst_e_rst_coupling=0.02,
        rst_e_rst_freq=1.57,
    )
    q02 = copied_qubit(
        base,
        mode=1,
        f01=4.5,
        anh=-0.22,
        resonator_freq=6.8,
        kappa=0.07,
        coupling=0.025,
        levels=2,
        lru_coupling=0.025,
        lru_freq=1.75,
        rst_f_lru_coupling=0.025,
        rst_f_lru_freq=1.75,
        rst_e_rst_coupling=0.02,
        rst_e_rst_freq=1.60,
    )
    calibration = {
        "frame": "rotating",
        "qubits": {"Q01": q01, "Q02": q02},
    }

    q_mixed_02 = copy.deepcopy(q02)
    q_mixed_02["resonator"]["levels"] = 4
    mixed_calibration = {
        "frame": "rotating",
        "qubits": {"Q01": copy.deepcopy(q01), "Q02": q_mixed_02},
    }

    program = "LRU Q01\nB Q01 Q02\nRST Q02\nB Q01 Q02\nM Q01 Q02\n"
    case_sequential = build_case(
        "two_qubit_sequential",
        calibration,
        program,
        [("Q01", "f_lru"), ("Q02", "f_lru"), ("Q02", "e_rst")],
        include_full_matrices=True,
    )
    case_mixed = build_case(
        "explicit_truncation_mixed_levels",
        mixed_calibration,
        program,
        [("Q01", "f_lru"), ("Q02", "f_lru"), ("Q02", "e_rst")],
        include_full_matrices=True,
    )

    # Independent synthetic diagonal density for multi-qubit terminal decoding.
    dim = 36
    dims = [3, 2, 3, 2]
    diagonal = np.zeros(dim, dtype=float)
    weights = np.linspace(1.0, 36.0, dim)
    diagonal[:] = weights / weights.sum()
    expected_measurements: dict[str, float] = {}
    expected_populations = [float(x) for x in diagonal]
    basis = [decode(index, dims) for index in range(dim)]
    ordered = ["Q01", "Q02"]
    for bits in ("00", "01", "10", "11"):
        total = 0.0
        for index, values in enumerate(basis):
            if all(values[2 * slot] == int(bits[slot]) for slot in range(2)):
                total += diagonal[index]
        label = f"measurement_{'_'.join(ordered)}_{bits}"
        expected_measurements[label] = float(total)

    # Rejection calibrations.
    large_qubits = {}
    for index in range(5):
        qubit = copied_qubit(
            base,
            mode=index,
            f01=4.0 + 0.1 * index,
            anh=-0.2,
            resonator_freq=6.0 + 0.1 * index,
            kappa=0.05,
            coupling=0.02,
            levels=2,
            lru_coupling=0.03,
            lru_freq=1.8,
            rst_f_lru_coupling=0.03,
            rst_f_lru_freq=1.8,
            rst_e_rst_coupling=0.02,
            rst_e_rst_freq=1.6,
        )
        large_qubits[f"Q0{index + 1}"] = qubit
    large_calibration = {"frame": "rotating", "qubits": large_qubits}

    dimension_calibration = {
        "frame": "rotating",
        "qubits": {
            "Q01": copy.deepcopy(q01),
            "Q02": copy.deepcopy(q02),
        },
    }
    dimension_calibration["qubits"]["Q01"]["resonator"]["levels"] = 30
    dimension_calibration["qubits"]["Q02"]["resonator"]["levels"] = 3

    duplicate_calibration = {
        "frame": "rotating",
        "qubits": {
            "Q01": copy.deepcopy(q01),
            "Q02": copy.deepcopy(q02),
        },
    }
    duplicate_calibration["qubits"]["Q02"]["mode"] = 0

    missing_resonator_calibration = {
        "frame": "rotating",
        "qubits": {
            "Q01": copy.deepcopy(q01),
            "Q02": copy.deepcopy(q02),
        },
    }
    del missing_resonator_calibration["qubits"]["Q02"]["resonator"]

    five_program = (
        "LRU Q01\nB Q01 Q02\nLRU Q02\nB Q01 Q02\nLRU Q03\n"
        "B Q01 Q02\nLRU Q04\nB Q01 Q02\nLRU Q05\n"
    )

    return {
        "schema": "p137_multimode_reset_v1",
        "provenance": trusted_provenance(
            "NumPy first-principles product-space operators in IR v1 "
            "subsystem ordering (qutrit/resonator per calibrated mode); "
            "synthetic diagonal density for terminal Born probabilities."
        ),
        "tolerance": {"absolute": 1.0e-10, "relative": 1.0e-10},
        "calibration": calibration,
        "mixed_calibration": mixed_calibration,
        "cases": [case_sequential, case_mixed],
        "decode_case": {
            "program": program,
            "ordered_qubits": ordered,
            "diagonal": expected_populations,
            "expected_populations": expected_populations,
            "expected_measurements": expected_measurements,
        },
        "rejections": [
            {
                "name": "uncalibrated_qubit",
                "program": "LRU Q09\n",
                "calibration": "two_qubit",
                "error_contains": ["line 1", "calibrated qubit", "Q09"],
            },
            {
                "name": "uncalibrated_mode_direct",
                "program": "LRU Q02\n",
                "calibration": "two_qubit",
                "model_modes": 1,
                "error_contains": ["line 1", "uncalibrated mode", "Q02"],
            },
            {
                "name": "overlapping_resets",
                "program": "LRU Q01\nLRU Q02\n",
                "calibration": "two_qubit",
                "error_contains": ["line 2", "only one LRU/RST instruction"],
            },
            {
                "name": "idle_outside_reset",
                "program": "LRU Q01\nB Q01 Q02\nI Q02 2.0\n",
                "calibration": "two_qubit",
                "error_contains": ["line 3", "idle/virtual-Z", "Q02"],
            },
            {
                "name": "measure_outside_reset",
                "program": "LRU Q01\nB Q01 Q02\nM Q01 Q02\n",
                "calibration": "two_qubit",
                "error_contains": ["line 3", "terminal measurement", "Q02"],
            },
            {
                "name": "ordinary_gate_with_two_qubit_reset",
                "program": (
                    "LRU Q01\nB Q01 Q02\nRST Q02\nB Q01 Q02\nX Q01\n"
                ),
                "calibration": "two_qubit",
                "error_contains": ["line 5", "ordinary gate"],
            },
            {
                "name": "too_many_qubits",
                "program": five_program,
                "calibration": "large",
                "error_contains": ["line 9", "at most 4 qubits", "got 5"],
            },
            {
                "name": "dimension_limit",
                "program": "LRU Q01\nB Q01 Q02\nLRU Q02\n",
                "calibration": "dimension",
                "error_contains": [
                    "line 3",
                    "dimension for 2 qubits exceeds supported limit 256",
                ],
            },
            {
                "name": "duplicate_mode",
                "program": "LRU Q01\nB Q01 Q02\nLRU Q02\n",
                "calibration": "duplicate_mode",
                "error_contains": ["assigns mode 0", "Q01", "Q02"],
            },
            {
                "name": "missing_resonator",
                "program": "LRU Q01\nB Q01 Q02\nLRU Q02\n",
                "calibration": "missing_resonator",
                "error_contains": [
                    "line 3",
                    "missing calibration field \"resonator\"",
                    "Q02",
                ],
            },
        ],
        "rejection_calibrations": {
            "large": large_calibration,
            "dimension": dimension_calibration,
            "duplicate_mode": duplicate_calibration,
            "missing_resonator": missing_resonator_calibration,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(FIXTURE))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    output = Path(args.output)
    if args.check:
        if not output.exists() or output.read_text() != payload:
            raise SystemExit(f"{output} is not reproducible")
        print(f"{output} is reproducible")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
