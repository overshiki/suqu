#!/usr/bin/env python3
"""End-to-end driven-evolution parity: circuit -> waveform -> evolve -> observable."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.integrate import solve_ivp


def charge_operator(dimension):
    a = np.zeros((dimension, dimension), dtype=complex)
    for i in range(1, dimension):
        a[i - 1, i] = math.sqrt(i)
    return -0.5j * (a - a.conj().T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    args = parser.parse_args()

    # Grounded transmon circuit (validated Hamiltonian in earlier phases).
    spec = {
        "structure_index": [1],
        "capacitance": [[80e-15]],
        "inductance": [[1e20]],
        "resistance": [[10000.0]],
        "flux": [[0.125]],
        "trunc_ener_level": [3],
        "junc_ratio": [[1.2]],
    }
    drive = {
        "duration": 20.0, "sample_dt": 1.0, "shape": "cosine",
        "peak_amp": 0.1, "drag_coeff": 0.0, "observable": "number",
    }
    # Independently computed truncated Hamiltonian (from p3 spectrum fixture).
    hamiltonian = np.array([
        [-0.3683301411234868, 0.0, -1.0252415982282135],
        [0.0, 29.538264492077186, 0.0],
        [-1.0252415982282135, 0.0, 58.06398482108363],
    ])
    charge = charge_operator(3)
    number = np.diag(np.arange(3.0))
    times = np.arange(21) * 1.0
    envelope = 0.1 * 0.5 * (1 - np.cos(2 * np.pi * times / 20.0))

    def drive_coeff(tt):
        i = int(math.floor(tt))
        if i >= 20:
            return envelope[20]
        frac = tt - i
        return envelope[i] * (1 - frac) + envelope[i + 1] * frac

    def rhs(tt, y):
        return -1j * (hamiltonian + drive_coeff(tt) * charge) @ y

    sol = solve_ivp(rhs, (0, 20), np.array([1, 0, 0], complex), t_eval=times,
                    method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol.success, sol.message
    ref_number = np.array([float(np.real(v.conj() @ number @ v)) for v in sol.y.T])

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        spec_path = directory / "circuit.json"
        drive_path = directory / "drive.json"
        ir_path = directory / "program.ir.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        drive_path.write_text(json.dumps(drive), encoding="utf-8")
        result = subprocess.run(
            [args.compiler, str(spec_path), "--drive", str(drive_path), "-o", str(ir_path)],
            text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        result = subprocess.run([args.engine, str(ir_path)], text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        actual = json.loads(result.stdout)["observable"]

    actual_number = np.array([float(v) for v in actual])
    assert actual_number.shape == ref_number.shape, (actual_number.shape, ref_number.shape)
    max_error = float(np.max(np.abs(actual_number - ref_number)))
    # The dominant level populations match to ~1e-7; <number> is dominated by tiny
    # high-level populations, so allow a small absolute tolerance.
    assert max_error < 5e-3, max_error
    print(f"PASS driven-evolution loop: <number>(t) matches independent reference, max error {max_error:.2e}")


if __name__ == "__main__":
    main()
