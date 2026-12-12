"""Tests for the benchmark runner: report and JSON generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmark"
sys.path.insert(0, str(BENCH_DIR))

import run_benchmarks  # noqa: E402


def test_list_benches_finds_every_script() -> None:
    sys.path.insert(0, str(BENCH_DIR / "benches"))
    benches = run_benchmarks.discover()
    assert len(benches) >= 8, benches
    files = sorted(p.name for p in (BENCH_DIR / "benches").glob("[0-9]*.py"))
    assert len(files) == len(benches), (files, [b.name() for b in benches])
    names = [bench.name() for bench in benches]
    assert len(set(names)) == len(names), "bench names must be unique"
    for expected in ("experiment", "frame", "notebook"):
        assert any(expected in name for name in names), expected


def test_report_and_json_are_written(tmp_path: Path) -> None:
    code = run_benchmarks.main(
        ["--only", "06", "--repeats", "1", "--budget", "30", "--out", str(tmp_path)]
    )
    assert code == 0
    report = tmp_path / "report.md"
    payload = tmp_path / "results.json"
    assert report.is_file() and payload.is_file()

    text = report.read_text()
    assert "# Suqu demo" in text
    assert "Machine" in text
    # The report must say that wall time includes process startup, otherwise a
    # reader attributes subprocess cost to the solver.
    assert "startup" in text.lower() or "overhead" in text.lower()

    data = json.loads(payload.read_text())
    assert data["machine"]["nproc"] >= 1
    assert data["machine"]["engine_sha256_16"]
    assert data["benches"], "no bench results recorded"
    for measurements in data["benches"].values():
        for entry in measurements:
            assert entry["wall_s"] >= 0.0
            assert entry["engine_s"] >= 0.0
            assert entry["repeats"] >= 1


def test_frame_bench_measures_both_frames(tmp_path: Path) -> None:
    run_benchmarks.main(
        ["--only", "06", "--repeats", "1", "--budget", "30", "--out", str(tmp_path)]
    )
    data = json.loads((tmp_path / "results.json").read_text())
    (name, measurements), = data["benches"].items()
    assert "frame" in name
    labels = [entry["label"] for entry in measurements]
    assert any("rotating" in label for label in labels)
    assert any("lab" in label for label in labels)
    # The whole point of this bench: the lab frame needs far more points, so it
    # must be measurably slower (allowing generous slack for a noisy machine).
    rotating = next(e for e in measurements if "rotating" in e["label"])
    lab = next(e for e in measurements if "lab" in e["label"])
    assert lab["wall_s"] > 2.0 * rotating["wall_s"], (rotating, lab)


def test_unknown_bench_prefix_is_reported_not_silently_ignored(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_benchmarks.main(["--only", "99_nope", "--out", str(tmp_path)])


def test_quick_mode_is_reported_in_the_header(tmp_path: Path) -> None:
    run_benchmarks.main(["--only", "06", "--quick", "--out", str(tmp_path)])
    text = (tmp_path / "report.md").read_text()
    assert "repeats: 1" in text
    assert "quick" in text.lower()


def test_repeats_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_benchmarks.main(["--repeats", "0", "--out", str(tmp_path)])
