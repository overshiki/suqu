#!/usr/bin/env python3
"""Multi-GPU determinism check for suqu_engine_cuda (docs/parallel-execution-design.md).

Builds one ket batch and one Lindblad batch with heterogeneous trajectory
lengths, then runs the engine with SUQU_CUDA_DEVICES selecting one device and
two devices. Case results must be identical: the LPT shard across devices must
not change any number. Skips (exit 0) when fewer than two GPUs are visible.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cuda_engine as base  # noqa: E402

import numpy as np  # noqa: E402

op = base.op
encode_matrix = base.encode_matrix
encode_scalar = base.encode_scalar
decode_matrix = base.decode_matrix


def capabilities(engine: str) -> dict:
    proc = subprocess.run([engine, "--capabilities"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def run(engine: str, program: dict, extra_env: dict[str, str]) -> tuple[dict, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "p.json"
        path.write_text(json.dumps(program), encoding="utf-8")
        env = dict(os.environ, **extra_env)
        proc = subprocess.run(
            [engine, f"--backend=cuda", "--stats", str(path)],
            capture_output=True, text=True, timeout=300, env=env, check=True,
        )
    return json.loads(proc.stdout), proc.stderr.strip()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_cuda_multi_device.py <suqu_engine_cuda>")
    engine = sys.argv[1]

    caps = capabilities(engine)
    if int(caps.get("visible_device_count", caps.get("device_count", 1))) < 2:
        print(f"SKIP multi-GPU determinism: {caps.get('visible_device_count', 1)} device(s) visible")
        return

    rng = np.random.default_rng(20261225)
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
        operations.append(op(len(operations), "store_result", label=f"k{case}", operand=len(operations) - 1))
    for case in range(8):
        d = 3
        h0 = np.diag(np.linspace(-1.0, 1.0, d)).astype(complex)
        l1 = np.zeros((d, d), dtype=complex)
        l1[0, 1] = np.sqrt(0.001)
        T = 6 + case
        times = np.linspace(0.0, 1.0, T).tolist()
        operations.append(op(len(operations), "literal_matrix", matrix=encode_matrix(h0)))
        operations.append(op(
            len(operations), "evolve", static_hamiltonian=None,
            static_hamiltonian_operand=len(operations) - 1, drive_operators=[], drive_operands=[],
            drive_samples=[], time_points=times, initial_state=[encode_scalar(1.0), 0.0, 0.0],
            collapse_operators=[encode_matrix(l1)], collapse_operands=[],
        ))
        operations.append(op(len(operations), "store_result", label=f"d{case}", operand=len(operations) - 1))
    program = {"version": 1, "operations": operations}

    single, stats1 = run(engine, program, {"SUQU_CUDA_DEVICES": "0"})
    multi, stats2 = run(engine, program, {"SUQU_CUDA_DEVICES": "0,1"})
    assert "gpu_devices=1" in stats1, stats1
    assert "gpu_devices=2" in stats2, stats2

    for case, T in enumerate(lengths):
        np.testing.assert_allclose(
            decode_matrix(single[f"k{case}"]["states"]),
            decode_matrix(multi[f"k{case}"]["states"]),
            atol=1e-13, rtol=1e-13,
        )
    for case in range(8):
        np.testing.assert_allclose(
            np.array([decode_matrix(r) for r in single[f"d{case}"]["densities"]]),
            np.array([decode_matrix(r) for r in multi[f"d{case}"]["densities"]]),
            atol=1e-11, rtol=1e-11,
        )
    print("PASS multi-GPU determinism: 24 ket + 8 Lindblad cases, 1 vs 2 devices identical")


if __name__ == "__main__":
    main()
