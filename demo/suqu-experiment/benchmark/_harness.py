"""Timing harness for the single-qubit performance benchmarks.

A *bench* is any object with three methods:

    name()  -> str                 human-readable bench name
    cases() -> iterable of Case    what to measure
    budget_s() -> float            stop adding cases after this much time

The runner in ``run_benchmarks.py`` does the rest: it warms the engine up,
measures each case ``repeats`` times, reports the **median** (a mean over
10 ms measurements is mostly jitter), and records peak RSS for the child
processes so memory is not silently ignored.

Why not simply time the whole run: a single-qubit experiment completes in
tens of milliseconds, so process startup (~1.5 ms) and Python bookkeeping are
a visible fraction of the number.  Each measurement therefore reports both
``wall_s`` (what a user feels) and ``engine_s`` (what the solver spent, as
reported by the engine itself), so overhead is never hidden.
"""

from __future__ import annotations

import json
import os
import platform
import hashlib
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

__all__ = [
    "Case",
    "Measurement",
    "bench_info",
    "engine_binary_hash",
    "measure",
    "peak_rss_kb",
]


@dataclass(frozen=True)
class Case:
    """One thing to measure: a label, a callable, and free-form context."""

    label: str
    run: Callable[[], Any]
    #: Extra numbers for the report, e.g. {"n_cases": 9, "n_times": 201, "levels": 3}.
    context: dict[str, Any] = field(default_factory=dict)

    def __call__(self) -> Any:
        return self.run()


@dataclass(frozen=True)
class Measurement:
    label: str
    context: dict[str, Any]
    wall_s: float
    engine_s: float
    repeats: int
    #: Spread of the wall times, so a reader can judge the noise.
    stdev_s: float = 0.0

    @property
    def median_wall_s(self) -> float:
        return self.wall_s

    def per(self, key: str, unit: float = 1.0) -> float | None:
        """``wall_s`` divided by ``context[key]``; None when absent or zero."""
        value = self.context.get(key)
        if not value:
            return None
        return self.wall_s / (float(value) / unit)


def _engine_elapsed(result: Any) -> float:
    """Engine-reported solve time, when the callable returned a result.

    Two shapes occur: a raw ``SuquResult`` (``.elapsed_s``) and the demo's
    ``ExperimentResult``, which carries the same figure in ``meta["elapsed_s"]``.
    """
    # A shot-averaged experiment returns a single ExperimentResult whose meta
    # carries the *summed* engine time, so prefer that.
    elapsed = getattr(result, "elapsed_s", None)
    if elapsed is None:
        meta = getattr(result, "meta", None)
        if isinstance(meta, dict):
            elapsed = meta.get("elapsed_s")
    if elapsed is None:
        return 0.0
    return float(elapsed)


def measure(
    case: Case,
    *,
    repeats: int = 3,
    warmup: bool = True,
) -> Measurement:
    """Run ``case`` ``repeats`` times and report the median wall time.

    ``warmup`` runs once untimed first: the first call pays for page cache and
    process spawn costs that would otherwise be charged to the measurement.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if warmup:
        case()
    walls: list[float] = []
    engines: list[float] = []
    context = dict(case.context)
    for _ in range(repeats):
        started = time.perf_counter()
        result = case()
        walls.append(time.perf_counter() - started)
        engines.append(_engine_elapsed(result))
    # A per-1000-point cost needs an output-point count. That is only
    # meaningful when the bench declares it: cases in a sweep can have
    # different grid lengths (T1's duration equals its delay), so inferring
    # from the last case would silently produce a wrong denominator.
    if "n_times" in context and "n_cases" in context:
        context["total_points"] = int(context["n_cases"]) * int(context["n_times"])
    return Measurement(
        label=case.label,
        context=context,
        wall_s=statistics.median(walls),
        engine_s=statistics.median(engines),
        repeats=repeats,
        stdev_s=statistics.stdev(walls) if len(walls) > 1 else 0.0,
    )


def peak_rss_kb() -> int | None:
    """Peak resident set size of this process tree, in kB (Linux only)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int(usage.ru_maxrss)


def engine_binary_hash(engine_binary: str | os.PathLike[str] | None = None) -> str:
    """Short hash of the engine binary: a number without its binary is useless."""
    if engine_binary is None:
        from suqu_experiment.run import find_engine

        engine_binary = find_engine()
    path = Path(engine_binary)
    if not path.is_file():
        return "unavailable"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def bench_info(engine_binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Everything a reader needs to judge the numbers, gathered once per run."""
    try:
        nproc = os.cpu_count()
    except Exception:  # pragma: no cover - defensive
        nproc = None
    try:
        import numpy
        numpy_version = numpy.__version__
    except Exception:  # pragma: no cover
        numpy_version = "unavailable"
    return {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "nproc": nproc,
        "python": sys.version.split()[0],
        "numpy": numpy_version,
        "engine_sha256_16": engine_binary_hash(engine_binary),
        "peak_rss_kb": peak_rss_kb(),
    }


def run_bench(
    bench: Any,
    *,
    repeats: int = 3,
    budget_s: float | None = None,
    print_result: bool = True,
) -> list[Measurement]:
    """Run every case of ``bench`` within ``budget_s``, returning measurements.

    The budget is a wall-clock guard rather than a hard stop: a bench stops
    *adding* cases once it is exceeded, so a slow machine produces a shorter
    report instead of a hung CI job.
    """
    limit = budget_s if budget_s is not None else bench.budget_s()
    started = time.perf_counter()
    measurements: list[Measurement] = []
    for case in bench.cases():
        measurement = measure(case, repeats=repeats)
        measurements.append(measurement)
        if print_result:
            print(
                f"  {measurement.label:<34s} wall {measurement.wall_s * 1e3:8.2f} ms"
                f"   engine {measurement.engine_s * 1e3:8.2f} ms"
                f"   (+/- {measurement.stdev_s * 1e3:5.2f})"
            )
        if time.perf_counter() - started > limit:
            if print_result:
                print(f"  (stopped: {limit:g}s budget exhausted)")
            break
    return measurements
