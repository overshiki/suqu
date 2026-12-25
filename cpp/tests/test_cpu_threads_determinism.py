#!/usr/bin/env python3
"""Determinism check for the multithreaded CPU engine (docs/parallel-execution-design.md).

Compiles one fused sweep program with ``suquc --grid`` (many independent
evolve cases), then runs ``suqu_engine`` with SUQU_CPU_THREADS=1 and =8 and
requires the outputs to be byte-identical: parallel case-group flushes must
not change any numeric result.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GRID = {
    "devices": [{"name": "q0", "circuit_path": "examples/grounded_transmon.json"}],
    "experiment": {
        "kind": "drive",
        "axes": {"peak_amp": [0.05 + 0.03 * i for i in range(12)]},
        "base": {
            "duration": 20.0,
            "sample_dt": 0.1,
            "carrier_ghz": 4.7626,
            "phase": 0.3,
            "frame": "rotating",
        },
    },
}


def run_engine(engine, ir_path, threads, env_base):
    env = dict(env_base, SUQU_CPU_THREADS=str(threads))
    result = subprocess.run(
        [engine, str(ir_path)], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, f"engine failed: {result.stderr}"
    return result.stdout


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_cpu_threads_determinism.py <suquc> <suqu_engine>")
    compiler, engine = sys.argv[1], sys.argv[2]
    repo = Path(compiler).resolve().parent
    while not (repo / "examples" / "grounded_transmon.json").is_file():
        if repo.parent == repo:
            raise RuntimeError("could not locate examples/ from compiler path")
        repo = repo.parent

    env_base = dict(os.environ)
    env_base.pop("SUQU_CPU_THREADS", None)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        grid_path = tmp_path / "grid.json"
        ir_path = tmp_path / "prog.ir.json"
        grid_path.write_text(json.dumps(GRID), encoding="utf-8")
        compiled = subprocess.run(
            [compiler, "--grid", str(grid_path), "-o", str(ir_path)],
            capture_output=True,
            text=True,
            cwd=repo,
        )
        assert compiled.returncode == 0, compiled.stderr
        n_cases = sum(
            1 for op in json.loads(ir_path.read_text())["operations"] if op["op"] == "evolve"
        )
        assert n_cases >= 8, n_cases

        single = run_engine(engine, ir_path, 1, env_base)
        multi = run_engine(engine, ir_path, 8, env_base)
        assert single == multi, "SUQU_CPU_THREADS=8 output differs from =1"
        # A threaded run must also stand alone (not just match a cached string).
        assert json.loads(single) == json.loads(multi)
    print(f"PASS cpu thread determinism: {n_cases} cases, 1 vs 8 threads byte-identical")


if __name__ == "__main__":
    main()
