#!/usr/bin/env python3
"""CUDA-specific numerical parity tests beyond the small P1-P6 fixtures.

Exercises the cuSOLVER diagonalization path (with SUQU_CUDA_EIG_MIN_DIM=128),
the register warp kernels (ket d in {2,3,4,8,16}; Lindblad d in {2,3,4}), the
shared-memory block kernels (other d, K > 2, or C > 3),
batched sweeps with heterogeneous time grids, larger Lindblad systems, and
CPU (--backend=cpu) vs CUDA (--backend=cuda) agreement.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh


def encode_scalar(value: complex):
    value = complex(value)
    if value.imag == 0.0:
        return float(value.real)
    return {"re": float(value.real), "im": float(value.imag)}


def encode_matrix(matrix: np.ndarray):
    return [[encode_scalar(v) for v in row] for row in np.asarray(matrix)]


def decode_scalar(value) -> complex:
    if isinstance(value, (int, float)):
        return complex(value)
    return complex(value["re"], value["im"])


def decode_matrix(rows) -> np.ndarray:
    return np.array([[decode_scalar(v) for v in row] for row in rows], dtype=complex)


def invoke(engine: str, program: dict, backend: str, stats: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "program.ir.json"
        path.write_text(json.dumps(program), encoding="utf-8")
        cmd = [engine, f"--backend={backend}"]
        if stats:
            cmd.append("--stats")
        cmd.append(str(path))
        env = dict(os.environ, SUQU_CUDA_EIG_MIN_DIM="128")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, (backend, proc.stderr)
    if stats and backend == "cuda":
        invoke.last_stats = proc.stderr.strip()
    return json.loads(proc.stdout)


def op(index: int, name: str, **fields) -> dict:
    return {"op": name, "index": index, **fields}


def random_hermitian(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    return 0.5 * (a + a.conj().T)


def test_large_diagonalize(engine: str, rng: np.random.Generator) -> None:
    d = 160
    h = random_hermitian(rng, d)
    program = {
        "version": 1,
        "operations": [
            op(0, "literal_matrix", matrix=encode_matrix(h)),
            op(1, "diagonalize_operand", matrix=0),
            op(2, "store_result", label="spec", operand=1),
        ],
    }
    result = invoke(engine, program, "cuda", stats=True)["spec"]
    assert "gpu_diagonalize=1" in getattr(invoke, "last_stats", ""), invoke.last_stats
    evals = np.array(result["eigenvalues"], dtype=float)
    evecs = decode_matrix(result["eigenvectors"])
    ref_evals, _ = eigh(h)
    np.testing.assert_allclose(evals, ref_evals, atol=1e-10, rtol=1e-12)
    residual = np.linalg.norm(h @ evecs - evecs @ np.diag(evals), ord=2)
    ortho = np.linalg.norm(evecs.conj().T @ evecs - np.eye(d), ord=2)
    assert residual < 1e-9, residual
    assert ortho < 1e-10, ortho

    cpu = invoke(engine, program, "cpu")["spec"]
    np.testing.assert_allclose(evals, cpu["eigenvalues"], atol=1e-11, rtol=1e-13)


def reference_ket(h0: np.ndarray, drives: list[np.ndarray], samples: list[np.ndarray],
                  times: np.ndarray, psi0: np.ndarray) -> np.ndarray:
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        h = h0.copy()
        for k, drive in enumerate(drives):
            c = np.interp(t, times, samples[k].real) + 1j * np.interp(t, times, samples[k].imag)
            h = h + c * drive
        return -1j * (h @ y)

    sol = solve_ivp(rhs, (times[0], times[-1]), psi0, t_eval=times, method="DOP853",
                    rtol=1e-11, atol=1e-13)
    assert sol.success, sol.message
    return sol.y


def test_ket_dimensions_and_batching(engine: str, rng: np.random.Generator) -> None:
    for d, k_drives in [(2, 0), (3, 2), (4, 1), (8, 2), (16, 2), (20, 3), (24, 1)]:
        h0 = random_hermitian(rng, d) * 0.2
        drives = [random_hermitian(rng, d) * 0.05 for _ in range(k_drives)]
        operations = []
        ref_states = []
        for case in range(3):
            n_times = 7 - case  # heterogeneous output lengths across the batch
            t_grid = np.linspace(0.0, 5.0 + case, n_times)
            # Drive matrices are Hermitian, so coefficients must be real for H(t)
            # to remain Hermitian (matching suquc and suqu_experiment quadratures).
            raw_samples = (0.03 * rng.standard_normal((k_drives, n_times))).astype(complex)
            if case == 1 and k_drives > 0:
                raw_samples[0] = 0.0  # exercises the zero-coefficient branch
            psi0 = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            psi0 /= np.linalg.norm(psi0)
            base = len(operations)
            operations.append(op(base, "literal_matrix", matrix=encode_matrix(h0)))
            drive_slots = []
            for k in range(k_drives):
                drive_slots.append(len(operations))
                operations.append(op(len(operations), "literal_matrix", matrix=encode_matrix(drives[k])))
            evo_slot = len(operations)
            operations.append(op(
                evo_slot, "evolve",
                static_hamiltonian=None,
                static_hamiltonian_operand=base,
                drive_operators=[],
                drive_operands=drive_slots,
                drive_samples=[[encode_scalar(v) for v in row] for row in raw_samples],
                time_points=t_grid.tolist(),
                initial_state=[encode_scalar(v) for v in psi0],
                collapse_operators=[],
                collapse_operands=[],
            ))
            operations.append(op(len(operations), "store_result", label=f"case_{case}", operand=evo_slot))
            ref_states.append(reference_ket(h0, drives, raw_samples, t_grid, psi0))

        program = {"version": 1, "operations": operations}
        gpu = invoke(engine, program, "cuda", stats=True)
        cpu = invoke(engine, program, "cpu")
        assert f"gpu_ket_cases=3" in getattr(invoke, "last_stats", ""), invoke.last_stats
        for case, ref in enumerate(ref_states):
            got = decode_matrix(gpu[f"case_{case}"]["states"]).T
            got_cpu = decode_matrix(cpu[f"case_{case}"]["states"]).T
            assert got.shape == ref.shape
            np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(got, got_cpu, atol=1e-11, rtol=1e-11)

    # Null initial_state resolves the static-Hamiltonian ground state on both backends.
    h0 = random_hermitian(rng, 3)
    times = np.linspace(0.0, 2.0, 5)
    program = {
        "version": 1,
        "operations": [
            op(0, "evolve", static_hamiltonian=encode_matrix(h0), static_hamiltonian_operand=None,
               drive_operators=[], drive_operands=[],
               drive_samples=[], time_points=times.tolist(), initial_state=None,
               collapse_operators=[], collapse_operands=[]),
            op(1, "store_result", label="ground_evo", operand=0),
        ],
    }
    gpu = invoke(engine, program, "cuda")["ground_evo"]
    cpu = invoke(engine, program, "cpu")["ground_evo"]
    np.testing.assert_allclose(decode_matrix(gpu["states"]), decode_matrix(cpu["states"]),
                               atol=1e-10, rtol=1e-10)


def test_lindblad_dimensions(engine: str, rng: np.random.Generator) -> None:
    for d, n_col in [(2, 2), (3, 2), (4, 2), (3, 3), (8, 3), (20, 1), (32, 1)]:
        h0 = random_hermitian(rng, d) * 0.2
        n_drives = 2 if (d == 3 and n_col == 2) else 1
        drives = [random_hermitian(rng, d) * 0.02 for _ in range(n_drives)]
        collapse = []
        for k in range(n_col):
            c = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
            collapse.append(0.01 * c)
        times = np.linspace(0.0, 1.5, 4)
        samples = [0.01 * np.sin(times + k) for k in range(n_drives)]
        psi0 = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        psi0 /= np.linalg.norm(psi0)

        def rhs(t: float, vec: np.ndarray) -> np.ndarray:
            rho = vec.reshape(d, d)
            h = h0.copy()
            for k, drive in enumerate(drives):
                h = h + np.interp(t, times, samples[k]) * drive
            drho = -1j * (h @ rho - rho @ h)
            for l in collapse:
                ldl = l.conj().T @ l
                drho = drho + l @ rho @ l.conj().T - 0.5 * (ldl @ rho + rho @ ldl)
            return drho.ravel()

        sol = solve_ivp(rhs, (times[0], times[-1]), np.outer(psi0, psi0.conj()).ravel(),
                        t_eval=times, method="DOP853", rtol=1e-11, atol=1e-13)
        assert sol.success, sol.message

        operations = [op(0, "literal_matrix", matrix=encode_matrix(h0))]
        drive_slots = []
        for k in range(n_drives):
            drive_slots.append(len(operations))
            operations.append(op(len(operations), "literal_matrix", matrix=encode_matrix(drives[k])))
        evo_slot = len(operations)
        operations.append(op(
            evo_slot, "evolve", static_hamiltonian=None, static_hamiltonian_operand=0,
            drive_operators=[], drive_operands=drive_slots,
            drive_samples=[[encode_scalar(v) for v in row] for row in samples],
            time_points=times.tolist(), initial_state=[encode_scalar(v) for v in psi0],
            collapse_operators=[encode_matrix(c) for c in collapse], collapse_operands=[]))
        operations.append(op(len(operations), "store_result", label="rho", operand=evo_slot))
        program = {"version": 1, "operations": operations}
        gpu = invoke(engine, program, "cuda", stats=True)["rho"]
        cpu = invoke(engine, program, "cpu")["rho"]
        assert "gpu_density_cases=1" in getattr(invoke, "last_stats", ""), invoke.last_stats
        got = np.array([decode_matrix(r) for r in gpu["densities"]])
        got_cpu = np.array([decode_matrix(r) for r in cpu["densities"]])
        ref = sol.y.T.reshape(len(times), d, d)
        np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(got, got_cpu, atol=1e-10, rtol=1e-10)
        for rho in got:
            np.testing.assert_allclose(rho, rho.conj().T, atol=1e-13)
            assert abs(np.trace(rho) - 1.0) < 1e-12


def test_validation_errors(engine: str) -> None:
    bad = {"version": 1, "operations": [op(0, "evolve", static_hamiltonian=[[1.0, 2.0], [0.0, 1.0]],
                                            static_hamiltonian_operand=None, drive_operators=[],
                                            drive_operands=[], drive_samples=[],
                                            time_points=[0.0, 1.0], initial_state=None,
                                            collapse_operators=[], collapse_operands=[])]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        gpu = subprocess.run([engine, "--backend=cuda", str(path)], capture_output=True, text=True)
        cpu = subprocess.run([engine, "--backend=cpu", str(path)], capture_output=True, text=True)
    assert gpu.returncode == 1 and cpu.returncode == 1
    assert "Hermitian" in gpu.stderr and gpu.stderr == cpu.stderr


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_cuda_engine.py <suqu_engine_cuda> <p6_lindblad.json>")
    engine = sys.argv[1]
    rng = np.random.default_rng(20261214)
    test_large_diagonalize(engine, rng)
    print("PASS large cuSOLVER diagonalize parity")
    test_ket_dimensions_and_batching(engine, rng)
    print("PASS warp/block ket kernels + heterogeneous batching")
    test_lindblad_dimensions(engine, rng)
    print("PASS Lindblad block kernel (d=2..32, multi-collapse)")
    test_validation_errors(engine)
    print("PASS validation error parity")


if __name__ == "__main__":
    main()
