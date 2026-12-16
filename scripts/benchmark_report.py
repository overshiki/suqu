#!/usr/bin/env python3
"""Postprocess backend benchmark results into Markdown, CSV, and figures.

Usage:
    python3 scripts/benchmark_report.py <results.json> [--out DIR]

Reads a schema-v1 ``results.json`` produced by ``benchmark_backends.py run``
and writes ``report.md``, ``summary.csv``, and ``figures/*.png`` without
rerunning any benchmarks. Requires numpy and matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import zlib
from pathlib import Path
from typing import Any

import numpy as np

MODES = ("cpu", "single_gpu", "batch_gpu")
MODE_LABELS = {
    "cpu": "CPU (Eigen, 1 thread)",
    "single_gpu": "Single GPU (batch=1)",
    "batch_gpu": "Batch GPU",
}


def bootstrap_ci95(samples: list[float], seed: int = 0) -> tuple[float, float]:
    if len(samples) < 2:
        value = samples[0] if samples else 0.0
        return value, value
    rng = random.Random(seed)
    n = len(samples)
    means = sorted(statistics.fmean(rng.choices(samples, k=n)) for _ in range(500))
    return means[int(0.025 * 500)], means[min(499, int(0.975 * 500))]


def summarize(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    def _median_or_nan(samples: list[float]) -> float:
        return statistics.median(samples) if samples else math.nan

    for case in results.get("cases", []):
        runs = case.get("runs", {})
        cpu_wall = _median_or_nan(runs.get("cpu", {}).get("wall_samples_s", []))
        single_wall = _median_or_nan(runs.get("single_gpu", {}).get("wall_samples_s", []))
        for mode in MODES:
            record = runs.get(mode)
            if not record or not record.get("wall_samples_s"):
                continue
            samples = record["wall_samples_s"]
            kernel_samples = record.get("kernel_samples_s", [])
            median_wall = statistics.median(samples)
            p25, p75 = (statistics.quantiles(samples, n=4)[0], statistics.quantiles(samples, n=4)[2]) \
                if len(samples) >= 2 else (median_wall, median_wall)
            ci_lo, ci_hi = bootstrap_ci95(samples, seed=zlib.crc32(f"{case['id']}:{mode}".encode()))
            n_cases = case.get("n_cases", 1)
            kernel_s = statistics.median(kernel_samples) if kernel_samples else None
            rows.append({
                "workload": case["workload"],
                "case_id": case["id"],
                "label": case["label"],
                "levels": case.get("levels"),
                "n_cases": n_cases,
                "mode": mode,
                "mode_label": MODE_LABELS[mode],
                "wall_median_s": median_wall,
                "wall_p25_s": p25,
                "wall_p75_s": p75,
                "wall_stdev_s": statistics.stdev(samples) if len(samples) > 1 else 0.0,
                "wall_ci95_lo_s": ci_lo,
                "wall_ci95_hi_s": ci_hi,
                "kernel_median_s": kernel_s,
                "compile_s": case.get("compile_s"),
                "cold_wall_s": record.get("cold_wall_s"),
                "per_case_ms": median_wall / max(1, n_cases) * 1e3,
                "cases_per_s": n_cases / median_wall if median_wall > 0 else math.inf,
                "speedup_vs_cpu": cpu_wall / median_wall if median_wall > 0 else math.nan,
                "speedup_vs_single_gpu": single_wall / median_wall if median_wall > 0 else math.nan,
                "max_abs_error": (case.get("accuracy", {}).get(mode, {}) or {}).get("max_abs_error"),
                "accuracy_pass": (case.get("accuracy", {}).get(mode, {}) or {}).get("pass"),
                "peak_rss_kb": record.get("peak_rss_kb"),
            })
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_s(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    value = float(value)
    if value < 1.0:
        return f"{value * 1e3:.2f} ms"
    return f"{value:.2f} s"


def _fmt_x(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value):.2f}x"


def _fmt_err(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2e}"


def _group_cases(results: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in results.get("cases", []):
        grouped.setdefault(case["workload"], []).append(case)
    return grouped


def write_figures(results: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    colors = {"cpu": "#4c72b0", "single_gpu": "#dd8452", "batch_gpu": "#55a868"}
    markers = {"cpu": "o", "single_gpu": "s", "batch_gpu": "^"}
    grouped = _group_cases(results)

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=160)
        plt.close(fig)
        written.append(f"figures/{name}")

    def row_for(case_id: str, mode: str) -> dict[str, Any] | None:
        return next((r for r in rows if r["case_id"] == case_id and r["mode"] == mode), None)

    # 1. Throughput vs batch size for uniform-grid workloads.
    uniform = [(w, cs) for w, cs in grouped.items() if w != "heterogeneous_lengths" and len(cs) >= 2]
    if uniform:
        ncols = min(3, len(uniform))
        nrows = math.ceil(len(uniform) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), squeeze=False)
        for idx, (workload, cases) in enumerate(uniform):
            ax = axes[idx // ncols][idx % ncols]
            for mode in MODES:
                xs, ys, lo, hi = [], [], [], []
                for case in cases:
                    r = row_for(case["id"], mode)
                    if r is None:
                        continue
                    xs.append(case["n_cases"])
                    ys.append(r["cases_per_s"])
                    lo.append(max(0.0, r["cases_per_s"] - r["n_cases"] / r["wall_p75_s"]))
                    hi.append(max(0.0, r["n_cases"] / r["wall_p25_s"] - r["cases_per_s"]))
                if xs:
                    ax.errorbar(xs, ys, yerr=[lo, hi], label=MODE_LABELS[mode],
                                color=colors[mode], marker=markers[mode], capsize=3)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("Independent trajectories (B)")
            ax.set_ylabel("Throughput (trajectories / s)")
            ax.set_title(workload)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=8)
        for idx in range(len(uniform), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        save(fig, "throughput_vs_batch.png")

    # 2. Speedup vs batch size.
    if uniform:
        ncols = min(3, len(uniform))
        nrows = math.ceil(len(uniform) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), squeeze=False)
        for idx, (workload, cases) in enumerate(uniform):
            ax = axes[idx // ncols][idx % ncols]
            xs = [c["n_cases"] for c in cases]
            for key, label, color, marker in [
                ("speedup_vs_cpu", "Batch GPU vs CPU", colors["batch_gpu"], "^"),
                ("speedup_vs_single_gpu", "Batch GPU vs single GPU", "#8172b3", "d"),
            ]:
                ys = [(row_for(c["id"], "batch_gpu") or {}).get(key) for c in cases]
                pairs = [(x, y) for x, y in zip(xs, ys) if y is not None and not math.isnan(y)]
                if pairs:
                    px, py = zip(*pairs)
                    ax.plot(px, py, label=label, color=color, marker=marker)
            if any(r["mode"] == "single_gpu" for r in rows):
                ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1, label="Parity (1x)")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Independent trajectories (B)")
            ax.set_ylabel("Speedup")
            ax.set_title(workload)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
        for idx in range(len(uniform), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        save(fig, "speedup_vs_batch.png")

    # 3. Time breakdown on the largest case of each workload.
    if results.get("cases"):
        biggest = {}
        for case in results["cases"]:
            w = case["workload"]
            if w not in biggest or case["n_cases"] > biggest[w]["n_cases"]:
                biggest[w] = case
        labels = list(biggest.keys())
        fig, ax = plt.subplots(figsize=(max(6.5, 2.4 * len(labels)), 4.2))
        x = np.arange(len(labels))
        width = 0.25
        for m_idx, mode in enumerate(MODES):
            compile_part, startup_part, kernel_part, overhead_part = [], [], [], []
            for case in biggest.values():
                r = row_for(case["id"], mode)
                if r is None:
                    compile_part.append(0.0); startup_part.append(0.0)
                    kernel_part.append(0.0); overhead_part.append(0.0)
                    continue
                compile_s = float(case.get("compile_s") or 0.0)
                cold = r.get("cold_wall_s")
                warm = r["wall_median_s"]
                startup_s = max(0.0, (cold - warm)) if cold is not None else 0.0
                kernel_s = r["kernel_median_s"]
                if kernel_s is None:
                    kernel_s = warm
                overhead_s = max(0.0, warm - kernel_s)
                compile_part.append(compile_s)
                startup_part.append(startup_s)
                kernel_part.append(kernel_s)
                overhead_part.append(overhead_s)
            offset = (m_idx - 1) * width
            b1 = np.array(compile_part)
            b2 = np.array(startup_part)
            b3 = np.array(kernel_part)
            ax.bar(x + offset, b1, width, label="compile (suquc)" if m_idx == 0 else None, color="#999999")
            ax.bar(x + offset, b2, width, bottom=b1, label="startup (cold-warm)" if m_idx == 0 else None, color="#ccb247")
            ax.bar(x + offset, b3, width, bottom=b1 + b2, label="kernel / engine" if m_idx == 0 else None, color="#4c72b0")
            ax.bar(x + offset, overhead_part, width, bottom=b1 + b2 + b3,
                   label="I/O + overhead" if m_idx == 0 else None, color="#c3c3c3")
            for xi, total in zip(x + offset, b1 + b2 + b3 + np.array(overhead_part)):
                ax.text(xi, total, MODE_LABELS[mode].split(" ")[0], ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{w}\n(B={c['n_cases']})" for w, c in biggest.items()], fontsize=8)
        ax.set_ylabel("Seconds (stacked; bar label = mode)")
        ax.set_title("Time breakdown at largest batch per workload")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        save(fig, "time_breakdown.png")

    # 4. CSE / IR scaling per workload (dynamic evolve ops vs shared operators).
    compiled = [c for c in results["cases"] if c.get("ir")]
    if compiled:
        fig, ax1 = plt.subplots(figsize=(7.4, 4.0))
        palette = ["#4c72b0", "#dd8452", "#8172b3", "#937860"]
        for w_idx, (workload, cases) in enumerate(_group_cases(results).items()):
            cases = [c for c in cases if c.get("ir")]
            if not cases:
                continue
            cases = sorted(cases, key=lambda c: c["ir"]["branch_count"])
            xs = [c["ir"]["branch_count"] for c in cases]
            color = palette[w_idx % len(palette)]
            ax1.plot(xs, [c["ir"]["evolve_count"] for c in cases], marker="o", color=color,
                     label=f"{workload}: evolve")
            ax1.plot(xs, [c["ir"]["build_operator_count"] for c in cases], marker="s",
                     linestyle="--", color=color, alpha=0.8,
                     label=f"{workload}: build_operator (CSE)")
        ax1.set_xlabel("Expanded branches")
        ax1.set_ylabel("IR operation count")
        ax1.set_title("Compiler CSE: shared ladder operators stay flat as branches grow")
        ax1.legend(fontsize=7, ncol=2)
        ax1.grid(True, alpha=0.25)
        save(fig, "cse_and_ir_size.png")

    # 5. Heterogeneous trajectory lengths.
    if "heterogeneous_lengths" in grouped:
        cases = grouped["heterogeneous_lengths"]
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        x = np.arange(len(cases))
        width = 0.25
        for m_idx, mode in enumerate(MODES):
            ys = [(row_for(c["id"], mode) or {}).get("wall_median_s", 0.0) for c in cases]
            ax.bar(x + (m_idx - 1) * width, ys, width, label=MODE_LABELS[mode], color=colors[mode])
        ax.set_xticks(x)
        ax.set_xticklabels([c["label"] for c in cases], fontsize=8)
        ax.set_ylabel("Wall time (s)")
        ax.set_title("Heterogeneous trajectory lengths (persistent SM work queue)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        save(fig, "heterogeneous_lengths.png")

    # 6. Accuracy vs tolerance.
    acc_points = []
    for case in results.get("cases", []):
        for mode in ("single_gpu", "batch_gpu"):
            acc = (case.get("accuracy", {}) or {}).get(mode)
            if acc and acc.get("max_abs_error") is not None:
                acc_points.append((f"{case['id']}\n{mode}", acc["max_abs_error"],
                                   case.get("accuracy", {}).get("abs_tol", 1e-9)))
    if acc_points:
        fig, ax = plt.subplots(figsize=(max(7.0, 0.45 * len(acc_points)), 3.8))
        xs = np.arange(len(acc_points))
        errs = [max(p[1], 1e-18) for p in acc_points]
        tols = [p[2] for p in acc_points]
        ax.bar(xs, errs, color=["#55a868" if e <= t else "#c44e52" for e, t in zip(errs, tols)])
        ax.step(np.append(xs - 0.4, xs[-1] + 0.4), np.append(tols, tols[0]),
                where="post", color="#c44e52", linestyle="--", label="abs tolerance")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([p[0] for p in acc_points], rotation=90, fontsize=6)
        ax.set_ylabel("Max |GPU - CPU|")
        ax.set_title("Numerical parity against CPU reference")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        save(fig, "accuracy.png")

    return written


def write_markdown(
    results: dict[str, Any],
    rows: list[dict[str, Any]],
    figures: list[str],
    path: Path,
) -> None:
    machine = results.get("machine", {})
    binaries = results.get("binaries", {})
    accuracy_all = results.get("accuracy_pass", True)

    lines: list[str] = []
    lines.append("# Suqu backend performance report: CPU vs single GPU vs batch GPU\n")
    lines.append(f"Generated: {results.get('generated_utc', 'unknown')}  ")
    lines.append(f"Git commit: `{results.get('git_commit', 'unknown')}`"
                 f"{' (dirty)' if results.get('git_dirty') else ''}  ")
    lines.append(f"Mode: {'quick' if results.get('quick') else 'full'}"
                 f"{' (PARTIAL: budget exhausted)' if results.get('partial') else ''}  ")
    lines.append(f"Repeats per case: {results.get('repeats', 1)} (1 untimed warmup)  ")
    lines.append(f"Total run wall time: {results.get('total_elapsed_s', 0.0):.1f} s  ")
    lines.append(f"Overall accuracy gate: **{'PASS' if accuracy_all else 'FAIL'}**\n")

    lines.append("## Machine and GPU\n")
    lines.append("| Property | Value |")
    lines.append("|---|---|")
    for key in ("processor", "machine", "platform", "nproc", "total_ram_gb", "python", "numpy", "scipy"):
        if key in machine:
            lines.append(f"| {key} | `{machine[key]}` |")
    gpu = results.get("gpu") or {}
    for key in ("name", "driver_version", "compute_cap", "sm_count", "memory_total_mib",
                "memory_used_mib_before", "memory_used_mib_after", "utilization_gpu_before",
                "clocks_sm_before_mhz", "clocks_sm_after_mhz", "temperature_gpu_after_c"):
        if key in gpu and gpu[key] is not None:
            lines.append(f"| GPU {key} | `{gpu[key]}` |")
    if gpu.get("busy_warning"):
        lines.append(f"| GPU load warning | `{gpu['busy_warning']}` |")
    lines.append(f"| Pinned threads | `OMP={machine.get('omp_num_threads')}, "
                 f"OPENBLAS={machine.get('openblas_num_threads')}` |")
    lines.append("")

    lines.append("## Binary provenance\n")
    lines.append("| Binary | Path | SHA-256 (16) |")
    lines.append("|---|---|---|")
    for name, info in binaries.items():
        lines.append(f"| {name} | `{info.get('path')}` | `{info.get('sha256_16')}` |")
    lines.append("")

    lines.append("## Main results\n")
    lines.append("Warm times are medians over repeated `--serve` calls (one shared CUDA context). "
                 "`kernel` is the engine-reported GPU solve time (`--stats`). Speedups compare "
                 "each mode's median wall time against the 1-thread CPU wall time and against "
                 "single-GPU (`--max-batch=1`) execution of the **same IR program**.\n")
    lines.append("| Workload | Case | Levels | B | CPU wall | Single-GPU wall | Batch-GPU wall | "
                 "Batch kernel | Speedup vs CPU | Speedup vs 1-GPU | Max \\|Δ\\| | Accuracy |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for case in results.get("cases", []):
        cpu_r = next((r for r in rows if r["case_id"] == case["id"] and r["mode"] == "cpu"), None)
        sg_r = next((r for r in rows if r["case_id"] == case["id"] and r["mode"] == "single_gpu"), None)
        bg_r = next((r for r in rows if r["case_id"] == case["id"] and r["mode"] == "batch_gpu"), None)
        acc = case.get("accuracy", {})
        max_err = max(
            [v["max_abs_error"] for v in acc.values() if isinstance(v, dict) and v.get("max_abs_error") is not None]
            or [None]
        )
        ok = acc.get("pass")
        lines.append(
            f"| {case['workload']} | {case['label']} | {case.get('levels', 'n/a')} | {case['n_cases']} "
            f"| {_fmt_s(cpu_r and cpu_r['wall_median_s'])} "
            f"| {_fmt_s(sg_r and sg_r['wall_median_s'])} "
            f"| {_fmt_s(bg_r and bg_r['wall_median_s'])} "
            f"| {_fmt_s(bg_r and bg_r['kernel_median_s'])} "
            f"| {_fmt_x(bg_r and bg_r['speedup_vs_cpu'])} "
            f"| {_fmt_x(bg_r and bg_r['speedup_vs_single_gpu'])} "
            f"| {_fmt_err(max_err)} | {'PASS' if ok else 'FAIL'} |"
        )
    lines.append("")

    lines.append("## Spread across repeats (median [p25, p75], 95% bootstrap CI)\n")
    lines.append("| Case | Mode | n | Median wall | [p25, p75] | 95% CI | Per-case | Throughput | Peak child RSS |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        rss = f"{r['peak_rss_kb'] / 1024:.1f} MB" if r.get("peak_rss_kb") else "n/a"
        case_rec = next((c for c in results.get("cases", []) if c["id"] == r["case_id"]), None)
        run_rec = (case_rec or {}).get("runs", {}).get(r["mode"], {})
        n_samples = len(run_rec.get("wall_samples_s", []))
        n_text = f"{n_samples} (capped)" if run_rec.get("repeat_capped") else str(n_samples)
        lines.append(
            f"| {r['case_id']} | {r['mode_label']} | {n_text} | {_fmt_s(r['wall_median_s'])} "
            f"| [{_fmt_s(r['wall_p25_s'])}, {_fmt_s(r['wall_p75_s'])}] "
            f"| [{_fmt_s(r['wall_ci95_lo_s'])}, {_fmt_s(r['wall_ci95_hi_s'])}] "
            f"| {r['per_case_ms']:.2f} ms | {r['cases_per_s']:.1f}/s | {rss} |"
        )
    skipped = [
        (c["id"], c["runs"]["single_gpu"]["skipped_reason"])
        for c in results.get("cases", [])
        if c.get("runs", {}).get("single_gpu", {}).get("skipped_reason")
    ]
    if skipped:
        lines.append("Single-GPU (`--max-batch=1`) skipped for large batches (per-case cost is flat):")
        lines.append("")
        for cid, reason in skipped:
            lines.append(f"- `{cid}`: {reason}")
    lines.append("")

    lines.append("## Cold vs. warm GPU startup\n")
    lines.append("| Case | Single-GPU cold | Single-GPU warm | Batch-GPU cold | Batch-GPU warm |")
    lines.append("|---|---:|---:|---:|---:|")
    for case in results.get("cases", []):
        sg = (case.get("runs", {}).get("single_gpu") or {})
        bg = (case.get("runs", {}).get("batch_gpu") or {})
        sg_row = next((r for r in rows if r["case_id"] == case["id"] and r["mode"] == "single_gpu"), None)
        bg_row = next((r for r in rows if r["case_id"] == case["id"] and r["mode"] == "batch_gpu"), None)
        lines.append(
            f"| {case['id']} | {_fmt_s(sg.get('cold_wall_s'))} | {_fmt_s(sg_row and sg_row['wall_median_s'])} "
            f"| {_fmt_s(bg.get('cold_wall_s'))} | {_fmt_s(bg_row and bg_row['wall_median_s'])} |"
        )
    lines.append("")

    compiled = [c for c in results.get("cases", []) if c.get("ir")]
    if compiled:
        lines.append("## Compiler and CSE statistics\n")
        lines.append("| Case | Branches | Chunks | IR ops | `build_operator` | `evolve` | IR size | Compile time |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for case in compiled:
            ir = case["ir"]
            lines.append(
                f"| {case['id']} | {ir['branch_count']} | {ir['chunk_count']} | {ir['operation_count']} "
                f"| {ir['build_operator_count']} | {ir['evolve_count']} "
                f"| {ir['ir_bytes'] / 1e6:.2f} MB | {_fmt_s(case.get('compile_s'))} |"
            )
        lines.append("")

    if figures:
        lines.append("## Figures\n")
        for fig in figures:
            title = Path(fig).stem.replace("_", " ").capitalize()
            lines.append(f"### {title}\n")
            lines.append(f"![{title}]({fig})\n")

    lines.append("## Accuracy gate\n")
    lines.append("| Case | Mode | Max abs error | Rel L2 error | Abs tolerance | Pass |")
    lines.append("|---|---|---:|---:|---:|---|")
    for case in results.get("cases", []):
        tol = case.get("accuracy", {}).get("abs_tol", 1e-9)
        for mode in ("single_gpu", "batch_gpu"):
            acc = (case.get("accuracy", {}) or {}).get(mode) or {}
            lines.append(
                f"| {case['id']} | {MODE_LABELS[mode]} | {_fmt_err(acc.get('max_abs_error'))} "
                f"| {_fmt_err(acc.get('rel_l2_error'))} | {tol:.1e} | {'PASS' if acc.get('pass') else 'FAIL'} |"
            )
    lines.append("")

    lines.append("## Methodology and reproduction\n")
    lines.append("- Every mode executes the **same compiled IR v1 program** per case; "
                 "`suquc` compile time is measured once per case and reported separately.")
    lines.append("- `single_gpu` uses `--max-batch=1` on `suqu_engine_cuda` to execute one "
                 "trajectory/eigensolve per GPU batch; `batch_gpu` uses the default persistent "
                 "SM work queue and batched cyclic-Jacobi ground-state solver.")
    lines.append("- BLAS/OpenMP threads are pinned to 1, modes are interleaved round-robin "
                 "across repeats, and the first call per mode is an untimed warmup.")
    lines.append(f"- Single-GPU (`--max-batch=1`) repeats are skipped above "
                 f"`B = {results.get('single_gpu_max_cases', 128)}` (sequential GPU execution "
                 "has flat per-case cost and takes minutes per repeat at B = 512), and any mode "
                 f"whose single call exceeds `{results.get('max_mode_time_s', 8.0):g} s` drops "
                 "to 1 timed repeat (marked `capped`).")
    lines.append("- Eigenvector global phases are not compared directly; spectral checks "
                 "compare eigenvalues and `f01`/`anharmonicity` metrics.")
    lines.append("- Re-render this report offline with:\n")
    lines.append("  ```sh")
    lines.append("  python3 scripts/benchmark_report.py results.json --out <report_dir>")
    lines.append("  ```")
    if results.get("command"):
        lines.append("- Original run command:\n")
        lines.append("  ```sh")
        lines.append(f"  {results['command']}")
        lines.append("  ```")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_report(results_json: Path, out_dir: Path | None = None) -> Path:
    results = json.loads(results_json.read_text(encoding="utf-8"))
    if results.get("schema_version") != 1:
        raise ValueError(f"unsupported results schema_version: {results.get('schema_version')}")
    out = out_dir or results_json.parent
    out.mkdir(parents=True, exist_ok=True)
    rows = summarize(results)
    write_csv(rows, out / "summary.csv")
    figures = write_figures(results, rows, out / "figures")
    report_path = out / "report.md"
    write_markdown(results, rows, figures, report_path)
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = generate_report(args.results_json, args.out)
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
