#!/usr/bin/env python3
"""End-to-end tests for parallel compilation, batched Jacobi spectra, load
balancing, and the persistent --serve worker (docs/parallel-compilation.md).
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cuda_engine as base  # noqa: E402

op = base.op
encode_matrix = base.encode_matrix
encode_scalar = base.encode_scalar
decode_matrix = base.decode_matrix


def run_engine(engine: str, program: dict, backend: str = "cuda") -> tuple[dict, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "p.json"
        path.write_text(json.dumps(program), encoding="utf-8")
        proc = subprocess.run(
            [engine, f"--backend={backend}", "--stats", str(path)],
            capture_output=True, text=True, timeout=180, check=True,
        )
    return json.loads(proc.stdout), proc.stderr.strip()


def test_batched_jacobi(engine: str, rng: np.random.Generator) -> None:
    for d in (2, 3, 8, 16, 32):
        mats = [base.random_hermitian(rng, d) for _ in range(48)]
        mats.append(np.diag(np.linspace(-2.0, 3.0, d)).astype(complex))  # already diagonal
        deg = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        q, _ = np.linalg.qr(deg)
        mats.append(q @ np.diag([1.0] * (d - 1) + [2.0]) @ q.conj().T)  # degenerate

        operations = []
        for i, m in enumerate(mats):
            operations.append(op(len(operations), "literal_matrix", matrix=encode_matrix(m)))
            operations.append(op(len(operations), "diagonalize_operand", matrix=len(operations) - 1))
            operations.append(op(len(operations), "store_result", label=f"spec_{i}", operand=len(operations) - 1))
        # Also exercise deferred ground states (initial_state = null) in evolve.
        for i in range(16):
            times = [0.0, 0.5, 1.0]
            operations.append(op(
                len(operations), "evolve", static_hamiltonian=encode_matrix(mats[i] * 0.1),
                static_hamiltonian_operand=None, drive_operators=[], drive_operands=[],
                drive_samples=[], time_points=times, initial_state=None,
                collapse_operators=[], collapse_operands=[],
            ))
            operations.append(op(len(operations), "store_result", label=f"evo_{i}", operand=len(operations) - 1))

        result, stats = run_engine(engine, {"version": 1, "operations": operations})
        assert "gpu_jacobi_eig=" in stats, stats
        jacobi_count = int(stats.split("gpu_jacobi_eig=")[1].split()[0])
        assert jacobi_count >= len(mats) + 16, stats

        for i, m in enumerate(mats):
            payload = result[f"spec_{i}"]
            evals = np.array(payload["eigenvalues"], dtype=float)
            evecs = decode_matrix(payload["eigenvectors"])
            ref = np.linalg.eigvalsh(m)
            np.testing.assert_allclose(evals, ref, atol=1e-11, rtol=1e-12)
            residual = np.linalg.norm(m @ evecs - evecs @ np.diag(evals), ord=2)
            ortho = np.linalg.norm(evecs.conj().T @ evecs - np.eye(d), ord=2)
            assert residual < 1e-9, (d, i, residual)
            assert ortho < 1e-10, (d, i, ortho)

        for i in range(16):
            kets = decode_matrix(result[f"evo_{i}"]["states"])
            w, v = np.linalg.eigh(mats[i] * 0.1)
            psi0 = v[:, 0]
            t = 1.0
            expected = np.exp(-1j * w[0] * t) * psi0
            # Eigenvector global phase is not part of the IR golden contract.
            got_rho = np.outer(kets[-1], kets[-1].conj())
            ref_rho = np.outer(expected, expected.conj())
            np.testing.assert_allclose(got_rho, ref_rho, atol=1e-10, rtol=1e-10)
    print("PASS batched cyclic-Jacobi eigensolver + deferred ground states (d=2..32)")


def test_load_balanced_heterogeneous_batch(engine: str, rng: np.random.Generator) -> None:
    operations = []
    lengths = [5, 160, 20, 80] * 6
    for case, T in enumerate(lengths):
        d = 3
        h0 = base.random_hermitian(rng, d) * 0.2
        times = np.linspace(0.0, 0.05 * T, T).tolist()
        operations.append(op(len(operations), "literal_matrix", matrix=encode_matrix(h0)))
        operations.append(op(
            len(operations), "evolve", static_hamiltonian=None,
            static_hamiltonian_operand=len(operations) - 1, drive_operators=[], drive_operands=[],
            drive_samples=[], time_points=times, initial_state=[encode_scalar(1.0), 0.0, 0.0],
            collapse_operators=[], collapse_operands=[],
        ))
        operations.append(op(len(operations), "store_result", label=f"case_{case}", operand=len(operations) - 1))

    program = {"version": 1, "operations": operations}
    gpu, stats = run_engine(engine, program, "cuda")
    cpu, _ = run_engine(engine, program, "cpu")
    assert "gpu_ket_cases=24" in stats, stats
    for case in range(len(lengths)):
        g = decode_matrix(gpu[f"case_{case}"]["states"])
        c = decode_matrix(cpu[f"case_{case}"]["states"])
        np.testing.assert_allclose(g, c, atol=1e-13, rtol=1e-13)
    print("PASS load-balanced persistent scheduler with 32x trajectory-length variance")


class ServeClient:
    def __init__(self, engine: str) -> None:
        self.proc = subprocess.Popen(
            [engine, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    def send(self, obj: dict) -> dict:
        payload = json.dumps(obj).encode("utf-8")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()
        header = self.proc.stdout.read(4)
        assert len(header) == 4
        (length,) = struct.unpack("<I", header)
        return json.loads(self.proc.stdout.read(length))

    def close(self) -> None:
        resp = self.send({"op": "shutdown"})
        assert resp["ok"]
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        assert self.proc.wait(timeout=10) == 0


def test_serve_and_compiler_grid(engine: str, suquc: str, rng: np.random.Generator) -> None:
    repo = Path(suquc).resolve().parent
    while not (repo / "examples" / "grounded_transmon.json").is_file():
        if repo.parent == repo:
            raise RuntimeError("could not locate examples/grounded_transmon.json from suquc path")
        repo = repo.parent
    circuit = json.loads((repo / "examples" / "grounded_transmon.json").read_text())
    devices = []
    for idx, scale in enumerate([1.0, 1.05, 1.10, 1.15]):
        c = json.loads(json.dumps(circuit))
        c["resistance"] = [[r / scale for r in row] for row in c["resistance"]]
        devices.append({
            "name": f"q{idx}",
            "circuit": c,
            "experiment": {
                "kind": "drive",
                "base": {"duration": 12.0, "sample_dt": 0.1, "shape": "cosine", "peak_amp": 0.05},
                "axes": {"peak_amp": [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]},
                "shots": 2,
            },
        })
    grid = {"devices": devices}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        grid_path = tmp_path / "grid.json"
        ir_path = tmp_path / "grid.ir.json"
        manifest_path = tmp_path / "grid.manifest.json"
        grid_path.write_text(json.dumps(grid), encoding="utf-8")
        subprocess.run(
            [suquc, "--grid", str(grid_path), "--target=cuda",
             "--manifest", str(manifest_path), "-o", str(ir_path)],
            check=True, capture_output=True, text=True,
        )
        ir = json.loads(ir_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        # 4 devices x 8 points x 2 shots = 64 branches; CSE shares workspace/drive
        # operators across all devices (5 build_operator ops instead of 64*5=320).
        build_count = sum(1 for o in ir["operations"] if o["op"] == "build_operator")
        assert build_count == 5, build_count
        assert manifest["branch_count"] == 64

        client = ServeClient(engine)
        resp = client.send({"id": "grid", "program": ir})
        assert resp["ok"], resp
        result = resp["result"]
        assert len(result) == 128
        manifest_labels = {r["label"] for c in manifest["chunks"] for r in c["results"]}
        assert manifest_labels == set(result.keys())

        bad = client.send({"id": "bad", "program": {"version": 1, "operations": [{"op": "bad", "index": 0}]}})
        assert not bad["ok"]
        good = client.send({"id": "ok", "program": ir})
        assert good["ok"] and good["result"] == result
        client.close()

        # Compare against independent single-point suquc --drive compilations.
        for dev_idx, amp in [(0, 0.02), (2, 0.10), (3, 0.16)]:
            c = devices[dev_idx]["circuit"]
            c_path = tmp_path / "c.json"
            d_path = tmp_path / "d.json"
            single_ir = tmp_path / "single.ir.json"
            c_path.write_text(json.dumps(c))
            d_path.write_text(json.dumps({
                "duration": 12.0, "sample_dt": 0.1, "shape": "cosine", "peak_amp": amp,
            }))
            subprocess.run([suquc, str(c_path), "--drive", str(d_path), "-o", str(single_ir)], check=True)
            single_res, _ = run_engine(engine, json.loads(single_ir.read_text()))
            label = f"q{dev_idx}/p0/x{[0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16].index(amp)}/s0/observable"
            np.testing.assert_allclose(
                [base.decode_scalar(v) for v in result[label]],
                [base.decode_scalar(v) for v in single_res["observable"]],
                atol=1e-12, rtol=1e-12,
            )
    # Spectrum grids must defer analyze_spectrum so diagonalize_operand batches on GPU.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        spec_devices = []
        for i in range(12):
            c = json.loads(json.dumps(circuit))
            c["resistance"] = [[r / (1.0 + 0.02 * i) for r in row] for row in c["resistance"]]
            spec_devices.append({"name": f"s{i}", "circuit": c,
                                 "experiment": {"kind": "spectrum"}})
        spec_grid = {"devices": spec_devices}
        spec_path = tmp_path / "spec_grid.json"
        spec_ir = tmp_path / "spec.ir.json"
        spec_path.write_text(json.dumps(spec_grid))
        subprocess.run([suquc, "--grid", str(spec_path), "-o", str(spec_ir)], check=True)
        spec_res, spec_stats = run_engine(engine, json.loads(spec_ir.read_text()))
        jacobi = int(spec_stats.split("gpu_jacobi_eig=")[1].split()[0])
        assert jacobi == 12, spec_stats
        assert len(spec_res) == 12 * 6
    print("PASS suquc --grid CSE + manifest + --serve recovery + sequential parity + spectrum Jacobi batching")


def test_structured_lindblad(engine: str, rng: np.random.Generator) -> None:
    from scipy.integrate import solve_ivp

    def transmon_ops(d: int):
        w01 = 2.0 * np.pi * 4.9
        alpha = -2.0 * np.pi * 0.25
        n = np.arange(d, dtype=float)
        h0 = np.diag(w01 * n + 0.5 * alpha * n * (n - 1)).astype(complex)
        q = np.zeros((d, d), dtype=complex)
        for k in range(d - 1):
            q[k, k + 1] = 0.5 * np.sqrt(k + 1)
            q[k + 1, k] = 0.5 * np.sqrt(k + 1)
        l_t1 = np.zeros((d, d), dtype=complex)
        l_t1[0, 1] = np.sqrt(1.0 / 2000.0)
        cols = [l_t1]
        if d >= 3:
            l_f = np.zeros((d, d), dtype=complex)
            l_f[1, 2] = np.sqrt(2.0 / 2000.0)
            cols.append(l_f)
        cols.append(np.sqrt(2.0 / 1500.0) * np.diag(n).astype(complex))
        return h0, q, cols

    for d in (3, 8, 16):
        h0, q, base_cols = transmon_ops(d)
        dense_col = 0.002 * (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
        variants = [
            ("undriven", [], [], base_cols, True),
            ("diag_drive", [np.diag(np.linspace(0.1, 0.5, d)).astype(complex)],
             [0.05 * np.cos(np.linspace(0, 3, 6))], base_cols, True),
            ("dense_drive", [q, -0.5 * q],
             [0.05 * np.sin(np.linspace(0, 4, 6)), 0.03 * np.cos(np.linspace(0, 4, 6))],
             base_cols, True),
            ("mixed_dense_L", [], [], base_cols + [dense_col], False),
        ]
        for name, drives, samples, cols, expect_all_structured in variants:
            operations = []
            ref_rhos = []
            for case in range(4):
                times = np.linspace(0.0, 2.0 + 0.5 * case, 6)
                samples_case = [s[:len(times)] for s in samples]
                psi0 = np.zeros(d, dtype=complex)
                psi0[1 % d] = 1.0

                def rhs(t, vec, h0=h0, drives=drives, samples_case=samples_case, cols=cols, times=times):
                    rho = vec.reshape(d, d)
                    h = h0.copy()
                    for dk, sk in zip(drives, samples_case):
                        h = h + np.interp(t, times, sk) * dk
                    drho = -1j * (h @ rho - rho @ h)
                    for l in cols:
                        ldl = l.conj().T @ l
                        drho = drho + l @ rho @ l.conj().T - 0.5 * (ldl @ rho + rho @ ldl)
                    return drho.ravel()

                sol = solve_ivp(rhs, (times[0], times[-1]), np.outer(psi0, psi0.conj()).ravel(),
                                t_eval=times, method="DOP853", rtol=1e-11, atol=1e-13)
                assert sol.success, sol.message
                ref_rhos.append(sol.y.T.reshape(len(times), d, d))

                h0_slot = len(operations)
                operations.append(op(h0_slot, "literal_matrix", matrix=encode_matrix(h0)))
                drv_slots = []
                for dk in drives:
                    drv_slots.append(len(operations))
                    operations.append(op(len(operations), "literal_matrix", matrix=encode_matrix(dk)))
                operations.append(op(
                    len(operations), "evolve", static_hamiltonian=None,
                    static_hamiltonian_operand=h0_slot,
                    drive_operators=[], drive_operands=drv_slots,
                    drive_samples=[[encode_scalar(v) for v in s] for s in samples_case],
                    time_points=times.tolist(), initial_state=[encode_scalar(v) for v in psi0],
                    collapse_operators=[encode_matrix(c) for c in cols], collapse_operands=[],
                ))
                operations.append(op(len(operations), "store_result", label=f"case_{case}",
                                     operand=len(operations) - 1))

            program = {"version": 1, "operations": operations}
            gpu, stats = run_engine(engine, program, "cuda")
            cpu, _ = run_engine(engine, program, "cpu")
            structured = int(stats.split("lindblad_structured_cases=")[1].split()[0])
            if expect_all_structured:
                assert structured == 4, (d, name, stats)
            else:
                assert structured == 0, (d, name, stats)
            for case, ref in enumerate(ref_rhos):
                got = np.array([decode_matrix(r) for r in gpu[f"case_{case}"]["densities"]])
                got_cpu = np.array([decode_matrix(r) for r in cpu[f"case_{case}"]["densities"]])
                np.testing.assert_allclose(got, got_cpu, atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(got, ref, atol=2e-6, rtol=1e-6)
    print("PASS structured Lindblad fast path (warp d=3 + block d=8,16; undriven/diag/dense-drive/mixed-L)")


def test_carrier_frame_dataflow(engine: str, suquc: str) -> None:
    repo = Path(suquc).resolve().parent
    while not (repo / "examples" / "grounded_transmon.json").is_file():
        if repo.parent == repo:
            raise RuntimeError("could not locate examples/grounded_transmon.json from suquc path")
        repo = repo.parent
    circuit_path = repo / "examples" / "grounded_transmon.json"
    circuit = json.loads(circuit_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        spec_path = tmp_path / "spec.json"
        ir_path = tmp_path / "prog.ir.json"

        def compile_with(flag: str, spec: dict) -> dict:
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            subprocess.run(
                [suquc, str(circuit_path), flag, str(spec_path), "-o", str(ir_path)],
                check=True, capture_output=True, text=True,
            )
            return json.loads(ir_path.read_text(encoding="utf-8"))

        drive_ir = compile_with("--drive", {
            "duration": 20.0, "sample_dt": 0.05, "shape": "cosine", "peak_amp": 0.4,
            "drag_coeff": 0.2, "carrier_ghz": 4.762644, "phase": 0.6, "frame": "rotating",
        })
        gpu_drive, stats = run_engine(engine, drive_ir, "cuda")
        cpu_drive, _ = run_engine(engine, drive_ir, "cpu")
        assert "gpu_ket_cases=1" in stats, stats
        np.testing.assert_allclose(
            [base.decode_scalar(v) for v in gpu_drive["observable"]],
            [base.decode_scalar(v) for v in cpu_drive["observable"]],
            atol=1e-13, rtol=1e-13,
        )

        rotating_gate = {
            "duration": 20.0, "sample_dt": 0.05, "shape": "cosine", "peak_amp": 0.8,
            "f01_ghz": 4.762644, "carrier_ghz": 4.762644, "phase": 0.6, "frame": "rotating",
            "target_unitary": [[0, 1], [1, 0]], "basis": [[1, 0, 0], [0, 1, 0]],
        }
        gate_ir = compile_with("--gate", rotating_gate)
        assert any(o["op"] == "apply_matrix" for o in gate_ir["operations"])
        gpu_gate, stats = run_engine(engine, gate_ir, "cuda")
        cpu_gate, _ = run_engine(engine, gate_ir, "cpu")
        assert "gpu_gate_fidelity=1" in stats, stats
        for key in ("process_fidelity", "average_gate_fidelity", "unitarity_error", "average_leakage"):
            np.testing.assert_allclose(gpu_gate["gate"][key], cpu_gate["gate"][key], atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(
            decode_matrix(gpu_gate["gate"]["unitary"]),
            decode_matrix(cpu_gate["gate"]["unitary"]),
            atol=1e-13, rtol=1e-13,
        )

        legacy_ir = compile_with("--gate", dict(rotating_gate, carrier_ghz=0.0, phase=0.0))
        gpu_legacy, stats = run_engine(engine, legacy_ir, "cuda")
        cpu_legacy, _ = run_engine(engine, legacy_ir, "cpu")
        assert "gpu_gate_fidelity=1" in stats, stats
        np.testing.assert_allclose(
            decode_matrix(gpu_legacy["gate"]["unitary"]),
            decode_matrix(cpu_legacy["gate"]["unitary"]),
            atol=1e-13, rtol=1e-13,
        )
        lab_legacy, _ = run_engine(
            engine, compile_with("--gate", dict(rotating_gate, carrier_ghz=0.0, phase=0.0, frame="lab")), "cpu"
        )
        assert not np.allclose(
            decode_matrix(gpu_legacy["gate"]["raw_unitary"]),
            decode_matrix(lab_legacy["gate"]["raw_unitary"]),
            atol=1e-3,
        )

        operations = [
            op(0, "literal_matrix", matrix=encode_matrix(np.diag([0.0, 2.0, 5.0]))),
            op(1, "identity", nlevel=[3], qubit_index=0),
            op(2, "scale", operand=1, factor=encode_scalar(0.5)),
            op(3, "apply_matrix", operator=2, vector=[1, 0, 0]),
            op(4, "evolve", static_hamiltonian=None, static_hamiltonian_operand=0,
               drive_operators=[], drive_operands=[], drive_samples=[],
               time_points=[0.0, 1.0, 2.0], initial_state=None, initial_state_operand=3,
               collapse_operators=[], collapse_operands=[]),
            op(5, "store_result", label="evo", operand=4),
        ]
        init_program = {"version": 1, "operations": operations}
        gpu_init, stats = run_engine(engine, init_program, "cuda")
        cpu_init, _ = run_engine(engine, init_program, "cpu")
        assert "gpu_ket_cases=1" in stats, stats
        got = decode_matrix(gpu_init["evo"]["states"])
        np.testing.assert_allclose(got, decode_matrix(cpu_init["evo"]["states"]), atol=1e-13, rtol=1e-13)
        expected = np.zeros((3, 3), dtype=complex)
        expected[0, 0] = 0.5
        expected[1:, 0] = 1.0
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)

        amps = [0.05 + 0.03 * i for i in range(12)]
        grid = {
            "devices": [{"name": "q0", "circuit_path": str(circuit_path)}],
            "experiment": {
                "kind": "drive",
                "axes": {"peak_amp": amps},
                "base": {
                    "duration": 20.0, "sample_dt": 0.1, "carrier_ghz": 4.762644,
                    "phase": 0.3, "frame": "rotating",
                },
            },
        }
        grid_path = tmp_path / "grid.json"
        grid_path.write_text(json.dumps(grid), encoding="utf-8")
        subprocess.run(
            [suquc, "--target=cuda", "--grid", str(grid_path), "-o", str(ir_path)],
            check=True, capture_output=True, text=True,
        )
        grid_ir = json.loads(ir_path.read_text(encoding="utf-8"))
        assert sum(1 for o in grid_ir["operations"] if o["op"] == "diagonalize_operand") == 1
        assert sum(1 for o in grid_ir["operations"] if o["op"] == "eigenvectors") == 1
        gpu_grid, stats = run_engine(engine, grid_ir, "cuda")
        cpu_grid, _ = run_engine(engine, grid_ir, "cpu")
        assert f"gpu_ket_cases={len(amps)}" in stats, stats
        for i in range(len(amps)):
            label = f"q0/p0/x{i}/s0/observable"
            np.testing.assert_allclose(
                [base.decode_scalar(v) for v in gpu_grid[label]],
                [base.decode_scalar(v) for v in cpu_grid[label]],
                atol=1e-13, rtol=1e-13,
            )

    print("PASS carrier/frame dataflow (rotating --drive/--gate, basis_operands, phase_shift_rad, initial_state_operand, batched RWA grid)")


def test_density_oversize_fallback(engine: str, rng: np.random.Generator) -> None:
    # d = 81 exceeds kMaxDensityDim (64): the CUDA engine must fall back to
    # the CPU Lindblad path instead of failing with an empty error.
    d = 81
    h0 = np.diag(np.linspace(-1.0, 1.0, d)).astype(complex)
    drive = np.zeros((d, d), dtype=complex)
    drive[0, 1] = drive[1, 0] = 0.5
    collapse = np.zeros((d, d), dtype=complex)
    collapse[0, 1] = np.sqrt(0.001)
    times = [0.0, 0.5, 1.0]
    operations = [
        op(0, "literal_matrix", matrix=encode_matrix(h0)),
        op(1, "literal_matrix", matrix=encode_matrix(drive)),
        op(2, "evolve", static_hamiltonian=None, static_hamiltonian_operand=0,
           drive_operators=[], drive_operands=[1],
           drive_samples=[[encode_scalar(v) for v in (0.0, 0.05, 0.0)]],
           time_points=times, initial_state=[encode_scalar(1.0)] + [0.0] * (d - 1),
           collapse_operators=[encode_matrix(collapse)], collapse_operands=[]),
        op(3, "store_result", label="rho", operand=2),
    ]
    program = {"version": 1, "operations": operations}
    gpu, stats = run_engine(engine, program, "cuda")
    assert "gpu_density_cases=0" in stats, stats
    assert "cpu_density_cases=1" in stats, stats
    cpu, _ = run_engine(engine, program, "cpu")
    got = np.array([decode_matrix(r) for r in gpu["rho"]["densities"]])
    ref = np.array([decode_matrix(r) for r in cpu["rho"]["densities"]])
    np.testing.assert_allclose(got, ref, atol=1e-11, rtol=1e-11)
    print("PASS density d>64 CPU fallback (empty-error regression)")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_cuda_batch.py <suqu_engine_cuda> <suquc>")
    engine, suquc = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(20261215)
    test_batched_jacobi(engine, rng)
    test_load_balanced_heterogeneous_batch(engine, rng)
    test_structured_lindblad(engine, rng)
    test_density_oversize_fallback(engine, rng)
    test_serve_and_compiler_grid(engine, suquc, rng)
    test_carrier_frame_dataflow(engine, suquc)


if __name__ == "__main__":
    main()
