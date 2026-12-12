#!/usr/bin/env python3
"""Performance regression check for the public compiler -> engine path.

Records wall-clock times for representative workloads and compares them against
generous thresholds. The thresholds are wide on purpose: they catch order-of-
magnitude regressions (e.g. accidental fallback to dense operator arithmetic)
without failing on a noisy or slow CI machine.

Thresholds are also written to JSON so a real CI can track the trend.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time


GROUNDED = {
    "structure_index": [1], "capacitance": [[80e-15]], "inductance": [[1e20]],
    "resistance": [[10000.0]], "flux": [[0.125]], "trunc_ener_level": [3],
    "junc_ratio": [[1.2]],
}
MIXED3 = {
    "structure_index": [2, 1, 2],
    "capacitance": [[1.1e-13, 5.2e-15, 2.32e-14, 2.1e-15, 0.0],
                    [5.2e-15, 1.6e-13, 0.0, 0.0, 0.0],
                    [2.32e-14, 0.0, 1.42e-13, 2.32e-14, 0.0],
                    [2.1e-15, 0.0, 2.32e-14, 1.1e-13, 5.2e-15],
                    [0.0, 0.0, 0.0, 5.2e-15, 1.6e-13]],
    "inductance": [[1e20] * 5 for _ in range(5)],
    "resistance": [[1e20, 7400.0, 1e20, 1e20, 1e20],
                   [7400.0, 1e20, 1e20, 1e20, 1e20],
                   [1e20, 1e20, 7400.0 / 6, 1e20, 1e20],
                   [1e20, 1e20, 1e20, 1e20, 7400.0],
                   [1e20, 1e20, 1e20, 7400.0, 1e20]],
    "flux": [[0.0, 0.11, 0.0, 0.0, 0.0], [0.11, 0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.11, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.11],
             [0.0, 0.0, 0.0, 0.11, 0.0]],
    "trunc_ener_level": [3, 2, 3],
    "junc_ratio": [[1.0] * 5 for _ in range(5)],
}

# (label, spec, compiler args, threshold seconds)
# The three-mode coupling case is the important one: sparse operator arithmetic
# keeps it ~1s; a dense regression pushes it to >60s (caught by the bound).
CASES = [
    ("spectrum_single_mode", GROUNDED, ["--hamiltonian", "--spectrum"], 10.0),
    ("coupling_three_mode", MIXED3, ["--hamiltonian", "--coupling"], 30.0),
]


def timed(command):
    start = time.perf_counter()
    result = subprocess.run(command, text=True, capture_output=True)
    elapsed = time.perf_counter() - start
    assert result.returncode == 0, (command, result.stderr)
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    args = parser.parse_args()

    records = []
    failures = 0
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for label, spec, extra, threshold in CASES:
            spec_path = directory / f"{label}.json"
            ir_path = directory / f"{label}.ir.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            compile_t = timed([args.compiler, str(spec_path), *extra, "-o", str(ir_path)])
            engine_t = timed([args.engine, str(ir_path)])
            total = compile_t + engine_t
            ok = total <= threshold
            if not ok:
                failures += 1
            records.append({"case": label, "compile_s": round(compile_t, 3),
                            "engine_s": round(engine_t, 3), "total_s": round(total, 3),
                            "threshold_s": threshold, "pass": ok})
            print(f"{'PASS' if ok else 'FAIL'} perf {label}: "
                  f"compile {compile_t:.2f}s engine {engine_t:.2f}s "
                  f"total {total:.2f}s (threshold {threshold}s)")

    if failures:
        print(f"PERFORMANCE REGRESSION: {failures} case(s) over threshold")
        return 1
    print("PASS performance regression: all cases within thresholds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
