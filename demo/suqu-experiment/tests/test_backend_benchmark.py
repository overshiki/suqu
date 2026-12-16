"""Smoke tests for scripts/benchmark_backends.py and scripts/benchmark_report.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_backends  # noqa: E402
import benchmark_report  # noqa: E402


def _cuda_available() -> bool:
    try:
        benchmark_backends._resolve_binary(
            None, "SUQU_ENGINE", [ROOT / "_build_cuda" / "suqu_engine_cuda"], "suqu_engine_cuda"
        )
        return True
    except SystemExit:
        return False


def test_compare_results_parity_and_drift() -> None:
    ref = {
        "x": [{"re": 1.0, "im": -0.5}, 2.0],
        "spec": {"kind": "spectrum", "eigenvalues": [0.0, 1.0],
                 "eigenvectors": [[1.0, 0.0], [0.0, 1.0]]},
    }
    same_up_to_phase = {
        "x": [{"re": 1.0, "im": -0.5}, {"re": 2.0 + 1e-12, "im": 0.0}],
        "spec": {"kind": "spectrum", "eigenvalues": [0.0, 1.0 + 1e-12],
                 "eigenvectors": [[-1.0, 0.0], [0.0, -1.0]]},
    }
    ok = benchmark_backends.compare_results(ref, same_up_to_phase)
    assert ok["pass"], ok
    assert ok["max_abs_error"] < 1e-10

    drifted = json.loads(json.dumps(same_up_to_phase))
    drifted["x"][1] = 2.01
    bad = benchmark_backends.compare_results(ref, drifted)
    assert not bad["pass"]
    assert bad["max_abs_error"] == pytest.approx(0.01)

    mismatched = benchmark_backends.compare_results(ref, {"x": [1.0]})
    assert not mismatched["pass"]

    # Time-evolved kets differing only by a global phase must pass.
    # states is [time][amplitude]: -i * [1, 0] = [-i, 0].
    evo_ref = {"kind": "evolution", "states": [[1.0, 0.0]]}
    evo_phase = {"kind": "evolution", "states": [[{"re": 0.0, "im": -1.0}, 0.0]]}
    assert benchmark_backends.compare_results(evo_ref, evo_phase)["pass"]


def _synthetic_results() -> dict:
    def runs(cpu_s: float, sg_s: float, bg_s: float) -> dict:
        return {
            "cpu": {"wall_samples_s": [cpu_s, cpu_s * 1.05], "peak_rss_kb": 1000},
            "single_gpu": {"wall_samples_s": [sg_s, sg_s * 1.05], "cold_wall_s": sg_s + 0.4,
                           "kernel_samples_s": [sg_s * 0.9], "peak_rss_kb": 1000},
            "batch_gpu": {"wall_samples_s": [bg_s, bg_s * 1.05], "cold_wall_s": bg_s + 0.4,
                          "kernel_samples_s": [bg_s * 0.9], "peak_rss_kb": 1000},
        }

    return {
        "schema_version": 1,
        "generated_utc": "2026-12-15T00:00:00+00:00",
        "quick": False,
        "partial": False,
        "repeats": 2,
        "total_elapsed_s": 12.0,
        "accuracy_pass": True,
        "git_commit": "abc123",
        "git_dirty": False,
        "machine": {"processor": "Test CPU", "nproc": 8, "python": "3.13", "numpy": "2.2",
                    "scipy": "1.17", "omp_num_threads": "1", "openblas_num_threads": "1"},
        "binaries": {"suquc": {"path": "/bin/suquc", "sha256_16": "deadbeef"}},
        "gpu": {"name": "Test GPU", "sm_count": 170},
        "cases": [
            {
                "id": "rabi_l3_b8", "workload": "rabi_scaling", "label": "levels=3, B=8",
                "levels": 3, "n_cases": 8, "compile_s": 0.01,
                "ir": {"branch_count": 8, "chunk_count": 1, "operation_count": 57,
                       "build_operator_count": 5, "evolve_count": 8, "ir_bytes": 70000},
                "accuracy": {"abs_tol": 1e-9, "pass": True,
                             "single_gpu": {"pass": True, "max_abs_error": 1e-15, "rel_l2_error": 1e-15},
                             "batch_gpu": {"pass": True, "max_abs_error": 2e-15, "rel_l2_error": 1e-15}},
                "runs": runs(0.20, 0.70, 0.10),
            },
            {
                "id": "rabi_l3_b32", "workload": "rabi_scaling", "label": "levels=3, B=32",
                "levels": 3, "n_cases": 32, "compile_s": 0.02,
                "ir": {"branch_count": 32, "chunk_count": 1, "operation_count": 105,
                       "build_operator_count": 5, "evolve_count": 32, "ir_bytes": 250000},
                "accuracy": {"abs_tol": 1e-9, "pass": True,
                             "single_gpu": {"pass": True, "max_abs_error": 1e-15, "rel_l2_error": 1e-15},
                             "batch_gpu": {"pass": True, "max_abs_error": 2e-15, "rel_l2_error": 1e-15}},
                "runs": runs(0.80, 2.80, 0.12),
            },
            {
                "id": "rabi_l3_b512", "workload": "rabi_scaling", "label": "levels=3, B=512",
                "levels": 3, "n_cases": 512, "compile_s": 0.05,
                "ir": {"branch_count": 512, "chunk_count": 1, "operation_count": 1569,
                       "build_operator_count": 5, "evolve_count": 512, "ir_bytes": 4000000},
                "accuracy": {"abs_tol": 1e-9, "pass": True,
                             "batch_gpu": {"pass": True, "max_abs_error": 2e-15, "rel_l2_error": 1e-15}},
                "runs": {
                    "cpu": {"wall_samples_s": [13.0], "repeats_used": 1},
                    "single_gpu": {"wall_samples_s": [],
                                   "skipped_reason": "B=512 > --single-gpu-max-cases 128"},
                    "batch_gpu": {"wall_samples_s": [1.0], "cold_wall_s": 1.4,
                                  "kernel_samples_s": [0.9], "repeats_used": 1},
                },
            },
            {
                "id": "het_1x_4x", "workload": "heterogeneous_lengths", "label": "1x, 4x",
                "levels": 3, "n_cases": 2, "compile_s": 0.01, "ir": None,
                "accuracy": {"abs_tol": 1e-9, "pass": True,
                             "single_gpu": {"pass": True, "max_abs_error": 0.0, "rel_l2_error": 0.0},
                             "batch_gpu": {"pass": True, "max_abs_error": 0.0, "rel_l2_error": 0.0}},
                "runs": runs(0.07, 0.24, 0.19),
            },
        ],
    }


def test_offline_report_generates_markdown_csv_and_figures(tmp_path: Path) -> None:
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps(_synthetic_results()), encoding="utf-8")
    out_dir = tmp_path / "rendered"
    report = benchmark_report.generate_report(results_path, out_dir)
    assert report.is_file()
    text = report.read_text(encoding="utf-8")
    assert "CPU vs single GPU vs batch GPU" in text
    assert "rabi_scaling" in text
    assert "7.00x" in text or "6.67x" in text  # speedup vs single GPU (0.70 / 0.10)
    # Cold vs warm table must show warm medians, never n/a when runs exist.
    cold_section = text.split("## Cold vs. warm GPU startup")[1].split("## ")[1]
    assert "rabi_l3_b8" in cold_section and "rabi_l3_b512" in cold_section
    assert "skipped" in text

    csv_text = (out_dir / "summary.csv").read_text(encoding="utf-8")
    assert "batch_gpu" in csv_text and "speedup_vs_cpu" in csv_text

    expected_figures = {
        "throughput_vs_batch.png",
        "speedup_vs_batch.png",
        "time_breakdown.png",
        "cse_and_ir_size.png",
        "heterogeneous_lengths.png",
        "accuracy.png",
    }
    for name in expected_figures:
        fig = out_dir / "figures" / name
        assert fig.is_file() and fig.stat().st_size > 1000, name


def test_quick_backend_benchmark_end_to_end(tmp_path: Path) -> None:
    args = ["run", "--quick", "--only", "rabi_scaling", "--repeats", "1", "--out", str(tmp_path)]
    if not _cuda_available():
        args.append("--cpu-only")
    code = benchmark_backends.main(args)
    assert code == 0
    payload = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["accuracy_pass"] is True
    assert len(payload["cases"]) == 2
    for case in payload["cases"]:
        assert case["ir"]["build_operator_count"] == 5
        assert len(case["runs"]["cpu"]["wall_samples_s"]) == 1
        if not payload["cpu_only"]:
            assert case["accuracy"]["batch_gpu"]["pass"] is True
            assert "cold_wall_s" in case["runs"]["batch_gpu"]
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "figures" / "throughput_vs_batch.png").is_file()


def test_custom_grid_and_keep_ir(tmp_path: Path) -> None:
    circuit = json.loads((ROOT / "examples" / "grounded_transmon.json").read_text(encoding="utf-8"))
    grid = {
        "devices": [{
            "name": "q0",
            "circuit": circuit,
            "experiment": {
                "kind": "drive",
                "base": {"duration": 5.0, "sample_dt": 0.1, "peak_amp": 0.05},
                "axes": {"peak_amp": [0.03, 0.06]},
            },
        }]
    }
    grid_path = tmp_path / "custom.json"
    grid_path.write_text(json.dumps(grid), encoding="utf-8")
    out_dir = tmp_path / "out"
    args = ["run", "--quick", "--config", str(grid_path), "--keep-ir", "--out", str(out_dir)]
    if not _cuda_available():
        args.append("--cpu-only")
    assert benchmark_backends.main(args) == 0
    payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert payload["cases"][0]["n_cases"] == 2
    assert (out_dir / "ir" / "custom_custom.ir.json").is_file()
    assert (out_dir / "ir" / "custom_custom.manifest.json").is_file()
