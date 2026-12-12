"""Tests for the benchmark harness: does it measure what it claims?"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))

from _harness import (  # noqa: E402  (path juggling above is deliberate)
    Case,
    Measurement,
    bench_info,
    engine_binary_hash,
    measure,
    peak_rss_kb,
    run_bench,
)


def test_measure_recovers_a_known_sleep() -> None:
    """The timer must recover a known duration, not merely increase."""
    measurement = measure(Case("sleep", lambda: time.sleep(0.02)), repeats=5)
    # Generous bounds: a loaded CI machine may be slower, never much faster.
    assert measurement.wall_s == pytest.approx(0.020, abs=0.015)
    assert measurement.wall_s >= 0.018
    assert measurement.stdev_s >= 0.0
    assert measurement.repeats == 5


def test_measure_reports_the_median_not_the_mean() -> None:
    """A single slow repeat must not drag the reported value."""

    class Timed:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self) -> None:
            self.calls += 1
            # warmup is call 1; then fast, fast, slow
            time.sleep(0.03 if self.calls == 4 else 0.005)

    measurement = measure(Case("median", Timed()), repeats=3)
    assert measurement.wall_s < 0.02, "a median must ignore the slow outlier"
    assert measurement.stdev_s > 0.0


def test_measure_requires_positive_repeats() -> None:
    with pytest.raises(ValueError):
        measure(Case("x", lambda: None), repeats=0)


def test_measure_warmup_is_not_counted() -> None:
    """The untimed warmup call must not appear in the repetitions."""
    calls = []

    def run() -> None:
        calls.append(1)

    measure(Case("warmup", run), repeats=3, warmup=True)
    assert len(calls) == 4  # 1 warmup + 3 measured

    calls.clear()
    measure(Case("nowarm", run), repeats=3, warmup=False)
    assert len(calls) == 3


def test_measure_captures_engine_time_from_the_result() -> None:
    class FakeResult:
        elapsed_s = 0.25

    measurement = measure(Case("engine", lambda: FakeResult()), repeats=3)
    assert measurement.engine_s == pytest.approx(0.25)


def test_measure_of_a_plain_callable_has_no_engine_time() -> None:
    measurement = measure(Case("plain", lambda: 42), repeats=2)
    assert measurement.engine_s == 0.0


def test_measurement_per_derives_unit_costs() -> None:
    measurement = Measurement(
        label="x", context={"n_cases": 50, "n_times": 0}, wall_s=1.0, engine_s=0.0, repeats=1
    )
    assert measurement.per("n_cases") == pytest.approx(1.0 / 50.0)
    # 1000 output points at 2 s -> 2000 s per point is nonsense; the helper
    # returns a plain ratio so callers scale it explicitly.
    assert measurement.per("n_cases", unit=1000.0) == pytest.approx(20.0)
    assert measurement.per("n_times") is None  # zero -> unavailable, not a crash
    assert measurement.per("absent") is None


class _FakeBench:
    def __init__(self, n_cases: int, budget_s: float) -> None:
        self._n = n_cases
        self._budget = budget_s
        self.ran: list[str] = []

    def name(self) -> str:
        return "fake"

    def budget_s(self) -> float:
        return self._budget

    def cases(self):
        for index in range(self._n):
            label = f"case{index}"
            yield Case(label, lambda label=label: self.ran.append(label))


def test_run_bench_stops_when_the_budget_is_exhausted() -> None:
    """A tight budget must shorten the report instead of hanging."""
    bench = _FakeBench(n_cases=50, budget_s=0.0)
    measurements = run_bench(bench, repeats=1, print_result=False)
    assert len(measurements) == 1, "a zero-second budget allows exactly one case"
    # case0 runs twice: once as the untimed warmup, once as the measurement.
    assert bench.ran == ["case0", "case0"]


def test_run_bench_runs_everything_with_a_generous_budget() -> None:
    bench = _FakeBench(n_cases=4, budget_s=60.0)
    measurements = run_bench(bench, repeats=2, print_result=False)
    assert [m.label for m in measurements] == ["case0", "case1", "case2", "case3"]
    assert all(m.repeats == 2 for m in measurements)


def test_engine_hash_is_stable_and_short() -> None:
    digest = engine_binary_hash()
    assert digest == "unavailable" or len(digest) == 16


def test_engine_hash_is_unavailable_for_a_missing_binary(tmp_path: Path) -> None:
    assert engine_binary_hash(tmp_path / "nope") == "unavailable"


def test_bench_info_records_the_machine() -> None:
    """A number without its machine is meaningless, so these keys are required."""
    info = bench_info()
    for key in ("machine", "platform", "nproc", "python", "numpy", "engine_sha256_16"):
        assert key in info, key
    assert info["nproc"] is None or info["nproc"] >= 1


def test_peak_rss_is_positive() -> None:
    rss = peak_rss_kb()
    assert rss is None or rss > 0

def test_total_points_is_derived_only_when_declared() -> None:
    """A per-point cost needs a declared grid size; inferring it would lie."""
    declared = measure(
        Case("declared", lambda: None, {"n_cases": 4, "n_times": 10}),
        repeats=1, warmup=False,
    )
    assert declared.context["total_points"] == 40

    undeclared = measure(
        Case("undeclared", lambda: None, {"n_cases": 4}), repeats=1, warmup=False
    )
    assert "total_points" not in undeclared.context
    assert undeclared.per("total_points", unit=1000.0) is None


def test_engine_time_is_read_from_an_experiment_result() -> None:
    """Experiment results carry the solver time inside ``meta``."""

    class _FakeExperimentResult:
        meta = {"elapsed_s": 0.25}

    measurement = measure(
        Case("experiment", lambda: _FakeExperimentResult()), repeats=1, warmup=False
    )
    assert measurement.engine_s == pytest.approx(0.25)

