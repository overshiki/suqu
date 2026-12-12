"""Run every benchmark in ``benches/`` and write a timestamped report.

Usage::

    python benchmark/run_benchmarks.py                 # all benches, medians of 3
    python benchmark/run_benchmarks.py --quick         # 1 repetition, small budget
    python benchmark/run_benchmarks.py --only 01 06    # selected benches by prefix
    python benchmark/run_benchmarks.py --repeats 5

Results land in ``benchmark/results/<UTC timestamp>/`` as ``report.md`` (for
humans) and ``results.json`` (for plotting or regression tracking).  One
directory per run keeps the history, so a slowdown is visible by diffing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

BENCHMARK_DIR = Path(__file__).resolve().parent
DEMO_DIR = BENCHMARK_DIR.parent
BENCH_DIR = BENCHMARK_DIR / "benches"

# Make ``_harness`` / ``_bench`` importable no matter where we are invoked from.
for extra in (str(BENCHMARK_DIR), str(DEMO_DIR), str(BENCH_DIR)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from _harness import Measurement, bench_info, run_bench  # noqa: E402


def discover(only: Iterable[str] = ()) -> list[Any]:
    """Import every ``benches/NN_*.py`` (skipping ``_`` files) and return BENCHes."""
    prefixes = tuple(only)
    benches: list[Any] = []
    for path in sorted(BENCH_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        if prefixes and not path.name.startswith(prefixes):
            continue
        spec = importlib.util.spec_from_file_location(f"bench_{path.stem}", path)
        if spec is None or spec.loader is None:  # pragma: no cover - defensive
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        bench = getattr(module, "BENCH", None)
        if bench is not None:
            benches.append(bench)
    return benches


def _format_ms(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"


def _derived_rows(measurements: list[Measurement]) -> list[tuple[str, str, str, str, str]]:
    """(label, wall, engine, ms/case, ms/1000 output points)."""
    rows = []
    for m in measurements:
        per_case = m.per("n_cases")
        per_points = m.per("total_points", unit=1000.0)
        rows.append(
            (
                m.label,
                _format_ms(m.wall_s),
                _format_ms(m.engine_s),
                "n/a" if per_case is None else f"{per_case * 1e3:.1f} ms",
                "n/a" if per_points is None else f"{per_points * 1e3:.1f} ms",
            )
        )
    return rows


def write_report(
    out_dir: Path,
    results: dict[str, list[Measurement]],
    info: dict[str, Any],
    *,
    repeats: int,
    budget_s: float | None,
    elapsed_s: float,
    quick: bool,
) -> Path:
    """Write results.json and report.md; return the markdown path."""
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repeats": repeats,
        "budget_s": budget_s,
        "total_elapsed_s": elapsed_s,
        "quick": quick,
        "machine": info,
        "benches": {
            name: [
                {
                    "label": m.label,
                    "context": m.context,
                    "wall_s": m.wall_s,
                    "engine_s": m.engine_s,
                    "stdev_s": m.stdev_s,
                    "repeats": m.repeats,
                    "per_case_s": m.per("n_cases"),
                    "per_1000_points_s": m.per("total_points", unit=1000.0),
                }
                for m in measurements
            ]
            for name, measurements in results.items()
        },
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    lines.append("# Suqu demo - single-qubit performance report\n")
    lines.append(f"Generated: {payload['generated_utc']}  ")
    lines.append(f"Mode: {'quick' if quick else 'full'}  |  repeats: {repeats}  |  "
                 f"budget: {budget_s if budget_s is not None else 'per-bench default'} s  ")
    lines.append(f"Total benchmark wall time: {elapsed_s:.1f} s\n")
    lines.append("## Machine\n")
    lines.append("| | |")
    lines.append("|---|---|")
    for key, value in info.items():
        lines.append(f"| {key} | `{value}` |")
    lines.append("")
    lines.append("Numbers are **medians** of repeated runs; `wall` includes process\n"
                 "startup (~1.5 ms per engine call), `engine` is the solver time the\n"
                 "engine reports for itself.\n")

    for name, measurements in results.items():
        lines.append(f"## {name}\n")
        lines.append("| case | wall | engine | per case | per 1000 output points |")
        lines.append("|---|---|---|---|---|")
        for row in _derived_rows(measurements):
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        contexts = {k for m in measurements for k in m.context}
        if contexts:
            lines.append(f"Context keys: {', '.join(sorted(contexts))}.\n")

    lines.append("## Reading these numbers\n")
    lines.append("- `wall` is what a user waits for; `engine` is the numerical work.")
    lines.append("- A batch sweep costs **one** engine call, so per-case cost falls "
                 "as the sweep grows.\n")
    lines.append("- None of these numbers compare against QuTiP: this report says how "
                 "fast Suqu is, not how fast it is *relative* to an alternative.\n")
    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    # Matplotlib must never pick a GUI backend while benchmarking: an
    # interactive backend makes the notebook bench tens of times slower.
    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="1 repetition and a 10 s budget per bench")
    parser.add_argument("--repeats", type=int, default=3, help="medians over N runs")
    parser.add_argument("--only", nargs="*", default=(), metavar="PREFIX",
                        help="only benches whose filename starts with PREFIX")
    parser.add_argument("--budget", type=float, default=None,
                        help="wall-clock budget (s) per bench, overriding each bench")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default benchmark/results/<timestamp>)")
    parser.add_argument("--list", action="store_true", help="list benches and exit")
    args = parser.parse_args(argv)

    benches = discover(args.only)
    if not benches:
        parser.error("no benches found")
    if args.list:
        for bench in benches:
            print(f"{bench.name()}  (budget {bench.budget_s():g}s)")
        return 0

    repeats = 1 if args.quick else args.repeats
    if repeats < 1:
        parser.error("--repeats must be at least 1")
    budget = args.budget if args.budget is not None else (10.0 if args.quick else None)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    out_dir = args.out or (BENCHMARK_DIR / "results" / stamp)

    try:
        import suqu_experiment.run as demo_run
        engine_binary = demo_run.find_engine()
    except Exception:
        engine_binary = None
    info = bench_info(engine_binary)

    print(f"Suqu demo benchmarks: {len(benches)} bench(es), repeats={repeats}")
    print(f"  engine: {engine_binary}")
    print(f"  output: {out_dir}\n")

    started = time.perf_counter()
    results: dict[str, list[Measurement]] = {}
    for bench in benches:
        print(f"{bench.name()}:")
        results[bench.name()] = run_bench(bench, repeats=repeats, budget_s=budget)
        print("")
    elapsed = time.perf_counter() - started

    report = write_report(out_dir, results, info, repeats=repeats, budget_s=budget,
                          elapsed_s=elapsed, quick=args.quick)
    total_cases = sum(len(v) for v in results.values())
    print(f"Ran {total_cases} case(s) in {elapsed:.1f}s")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
