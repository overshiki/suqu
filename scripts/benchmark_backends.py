#!/usr/bin/env python3
"""Reproducible CPU / single-GPU / batch-GPU backend benchmarks for Suqu.

Usage:
    # Full built-in suite on physical GPU 5 (5 timed repeats per case):
    python3 scripts/benchmark_backends.py run --gpu 5 --repeats 5

    # Fast smoke run (1 repeat, reduced sizes):
    python3 scripts/benchmark_backends.py run --gpu 5 --quick --out /tmp/suqu_bench

    # Custom suquc --grid file:
    python3 scripts/benchmark_backends.py run --gpu 5 --config my_grid.json

    # Re-render Markdown tables + matplotlib figures offline:
    python3 scripts/benchmark_backends.py report <results.json> [--out DIR]

Each case compiles its IR once (``suquc --grid`` unless prebuilt), verifies GPU
accuracy against the 1-thread CPU engine, and then times all three modes on the
exact same IR program with interleaved repeats and pinned BLAS threads.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import queue
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH_HARNESS_DIR = ROOT / "demo" / "suqu-experiment" / "benchmark"
DEMO_DIR = ROOT / "demo" / "suqu-experiment"
for _extra in (str(BENCH_HARNESS_DIR), str(DEMO_DIR), str(ROOT / "scripts")):
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

os.environ.setdefault("MPLBACKEND", "Agg")

from _harness import bench_info, engine_binary_hash, peak_rss_kb  # noqa: E402
from benchmark_report import generate_report  # noqa: E402

MODES = ("cpu", "single_gpu", "batch_gpu")
STATS_RE = re.compile(r"(\w+)=([0-9.eE+-]+)")


@dataclass
class CaseSpec:
    workload: str
    case_id: str
    label: str
    levels: int | None
    n_cases: int
    n_times: int
    grid: dict[str, Any] | None = None
    program: dict[str, Any] | None = None


def _load_example_transmon(levels: int = 3) -> dict[str, Any]:
    spec = json.loads((ROOT / "examples" / "grounded_transmon.json").read_text(encoding="utf-8"))
    spec["trunc_ener_level"] = [levels]
    return spec


def _scaled_transmon(index: int, count: int, levels: int = 3) -> dict[str, Any]:
    spec = _load_example_transmon(levels)
    scale = 0.85 + 0.30 * (index / max(1, count - 1))
    spec["resistance"] = [[r / scale for r in row] for row in spec["resistance"]]
    spec["flux"] = [[0.08 + 0.01 * (index % 10)]]
    return spec


def _drive_grid(devices: list[dict[str, Any]]) -> dict[str, Any]:
    return {"devices": devices}


def _amplitudes(n: int) -> list[float]:
    if n == 1:
        return [0.05]
    return [round(0.02 + 0.06 * i / (n - 1), 6) for i in range(n)]


def builtin_cases(quick: bool) -> list[CaseSpec]:
    cases: list[CaseSpec] = []

    # 1a. Closed-system Rabi batch-size scaling at levels=3, uniform T = 201.
    batch_list = [1, 8] if quick else [1, 8, 32, 128, 512]
    for b in batch_list:
        grid = _drive_grid([{
            "name": "q0",
            "circuit": _load_example_transmon(3),
            "experiment": {
                "kind": "drive",
                "base": {
                    "duration": 20.0, "sample_dt": 0.1, "shape": "gaussian",
                    "peak_amp": 0.05, "sigma": 3.0,
                },
                "axes": {"peak_amp": _amplitudes(b)},
                "shots": 1,
            },
        }])
        cases.append(CaseSpec(
            workload="rabi_scaling",
            case_id=f"rabi_l3_b{b}",
            label=f"levels=3, B={b}",
            levels=3,
            n_cases=b,
            n_times=201,
            grid=grid,
        ))

    # 1b. Hilbert-space level scaling at fixed B = 32 (avoids a slow O(B * d^2)
    # cross-product under single-GPU batch=1 execution).
    for levels in ([8] if quick else [8, 16]):
        grid = _drive_grid([{
            "name": "q0",
            "circuit": _load_example_transmon(levels),
            "experiment": {
                "kind": "drive",
                "base": {
                    "duration": 20.0, "sample_dt": 0.1, "shape": "gaussian",
                    "peak_amp": 0.05, "sigma": 3.0,
                },
                "axes": {"peak_amp": _amplitudes(32)},
                "shots": 1,
            },
        }])
        cases.append(CaseSpec(
            workload="rabi_levels",
            case_id=f"rabi_l{levels}_b32",
            label=f"levels={levels}, B=32",
            levels=levels,
            n_cases=32,
            n_times=201,
            grid=grid,
        ))

    # 2. Device ensemble (Scenario 1): D distinct qubit settings x M drive points.
    dm_pairs = [(4, 8)] if quick else [(4, 8), (8, 16), (16, 32)]
    for d_count, m_count in dm_pairs:
        devices = []
        for i in range(d_count):
            devices.append({
                "name": f"q{i:02d}",
                "circuit": _scaled_transmon(i, d_count),
                "experiment": {
                    "kind": "drive",
                    "base": {
                        "duration": 20.0, "sample_dt": 0.1, "shape": "gaussian",
                        "peak_amp": 0.05, "sigma": 3.0,
                    },
                    "axes": {"peak_amp": _amplitudes(m_count)},
                    "shots": 1,
                },
            })
        cases.append(CaseSpec(
            workload="device_ensemble",
            case_id=f"ensemble_d{d_count}_m{m_count}",
            label=f"D={d_count} devices x M={m_count} (B={d_count * m_count})",
            levels=3,
            n_cases=d_count * m_count,
            n_times=201,
            grid=_drive_grid(devices),
        ))

    # 3. Open-system Lindblad T1 (built via suqu_experiment's collapse operators).
    dm_lindblad = [8] if quick else [16, 64]
    import suqu_experiment as sx

    for m_count in dm_lindblad:
        device = sx.Transmon(
            ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=2000.0, t2_ns=1500.0
        )
        delays = sx.linspace(10.0, 2000.0, m_count)
        exp = sx.T1(device, delays=delays, dt=4.0, engine=sx.Engine(binary=ROOT / "_build_cuda" / "suqu_engine_cuda")
                    if (ROOT / "_build_cuda" / "suqu_engine_cuda").is_file() else None)
        program, _, grids = exp._build_program(exp._cases())
        cases.append(CaseSpec(
            workload="lindblad_t1",
            case_id=f"lindblad_b{m_count}",
            label=f"Lindblad T1, B={m_count}",
            levels=3,
            n_cases=m_count,
            n_times=len(grids[0]),
            program=program.to_json(),
        ))

    # 4. Heterogeneous trajectory lengths (1x, 4x, 16x, 32x RK4 work).
    durations = [10.0, 40.0] if quick else [10.0, 40.0, 160.0, 320.0]
    points = [{"duration": dur, "peak_amp": 0.04 + 0.01 * i} for i, dur in enumerate(durations)]
    het_grid = _drive_grid([{
        "name": "q0",
        "circuit": _load_example_transmon(3),
        "experiment": {
            "kind": "drive",
            "base": {"duration": 20.0, "sample_dt": 0.1, "shape": "gaussian", "sigma": 3.0},
            "points": points,
            "shots": 1,
        },
    }])
    cases.append(CaseSpec(
        workload="heterogeneous_lengths",
        case_id="het_1x_4x_16x_32x" if not quick else "het_1x_4x",
        label="T ratio " + ", ".join(f"{int(d / 10)}x" for d in durations),
        levels=3,
        n_cases=len(durations),
        n_times=int(round(max(durations) / 0.1)) + 1,
        grid=het_grid,
    ))

    # 5. Batched small-matrix eigensolver grid (spectrum kind).
    eig_levels = [3, 8] if quick else [3, 8, 16, 32]
    d_count = 16 if quick else 64
    for levels in eig_levels:
        devices = [
            {
                "name": f"q{i:02d}",
                "circuit": _scaled_transmon(i, d_count, levels),
                "experiment": {"kind": "spectrum"},
            }
            for i in range(d_count)
        ]
        cases.append(CaseSpec(
            workload="eigensolver_grid",
            case_id=f"eig_l{levels}_n{d_count}",
            label=f"spectrum d={levels}, D={d_count}",
            levels=levels,
            n_cases=d_count,
            n_times=1,
            grid=_drive_grid(devices),
        ))

    return cases


class ServeClient:
    """Persistent ``suqu_engine_cuda --serve`` client with per-request stats."""

    def __init__(self, binary: Path, extra_args: list[str] | None = None) -> None:
        self.binary = binary
        self._next_id = 0
        self._stats_queue: queue.Queue[dict[str, float]] = queue.Queue()
        self._proc = subprocess.Popen(
            [str(binary), "--serve", "--stats", *(extra_args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        for raw in self._proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("suqu_engine_cuda:"):
                continue
            stats = {k: float(v) for k, v in STATS_RE.findall(line)}
            self._stats_queue.put(stats)

    def send_program(self, ir_text: str, max_batch: int | None = None,
                     timeout_s: float = 600.0) -> tuple[dict[str, Any], float, dict[str, float]]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._next_id += 1
        req_id = f"bench-{self._next_id}"
        prefix = f'{{"id":{json.dumps(req_id)}'
        if max_batch is not None:
            prefix += f',"max_batch":{max_batch}'
        frame = (prefix + ',"program":' + ir_text + "}").encode("utf-8")

        started = time.perf_counter()
        self._proc.stdin.write(struct.pack("<I", len(frame)) + frame)
        self._proc.stdin.flush()
        header = self._proc.stdout.read(4)
        if len(header) != 4:
            raise RuntimeError("serve worker closed stdout unexpectedly")
        (length,) = struct.unpack("<I", header)
        payload = self._proc.stdout.read(length)
        if len(payload) != length:
            raise RuntimeError("serve worker returned a truncated frame")
        response = json.loads(payload)
        elapsed = time.perf_counter() - started
        if not response.get("ok"):
            raise RuntimeError(f"engine rejected program: {response.get('error')}")
        try:
            stats = self._stats_queue.get(timeout=5.0)
        except queue.Empty:
            stats = {}
        return response["result"], elapsed, stats

    def close(self) -> None:
        if self._proc.poll() is not None:
            return
        try:
            assert self._proc.stdin is not None
            payload = b'{"op":"shutdown"}'
            self._proc.stdin.write(struct.pack("<I", len(payload)) + payload)
            self._proc.stdin.flush()
            self._proc.stdin.close()
            self._proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            if self._proc.poll() is None:
                self._proc.kill()
            try:
                self._proc.wait(timeout=5)
            except subprocess.SubprocessError:
                pass


def _as_complex(value: Any) -> complex | None:
    if isinstance(value, dict) and "re" in value and "im" in value:
        return complex(float(value["re"]), float(value["im"]))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return complex(float(value), 0.0)
    return None


def _collect_pairs(ref: Any, cand: Any, path: str = "$") -> tuple[list[tuple[str, complex, complex]], str | None]:
    """Collect (path, ref, cand) complex pairs, aligning global ket phases.

    Eigenvector bases/phases are excluded (not part of the IR golden contract).
    Time-evolved kets under ``evolution.states`` are compared up to a per-slice
    global phase so ground states from Jacobi and Eigen compare on physical
    amplitudes rather than arbitrary eigensolver phase conventions.
    """
    r_scalar = _as_complex(ref)
    if r_scalar is not None:
        c_scalar = _as_complex(cand)
        if c_scalar is None:
            return [], f"scalar type mismatch at {path}"
        return [(path, r_scalar, c_scalar)], None

    if isinstance(ref, dict):
        if not isinstance(cand, dict):
            return [], f"object mismatch at {path}"
        if ref.get("kind") == "evolution" and "states" in ref:
            r_states = ref["states"]
            c_states = cand.get("states")
            if not isinstance(r_states, list) or not isinstance(c_states, list) or len(r_states) != len(c_states):
                return [], f"states length mismatch at {path}"
            pairs: list[tuple[str, complex, complex]] = []
            for t, (rk, ck) in enumerate(zip(r_states, c_states)):
                sub, err = _collect_pairs(rk, ck, f"{path}.states[{t}]")
                if err is not None:
                    return [], err
                ip = sum(r.conjugate() * c for _, r, c in sub)
                phase = ip / abs(ip) if abs(ip) > 0.0 else 1.0
                for p, r, c in sub:
                    pairs.append((p, phase * r, c))
            return pairs, None
        r_keys = sorted(k for k in ref if k not in ("kind", "eigenvectors"))
        c_keys = sorted(k for k in cand if k not in ("kind", "eigenvectors"))
        if r_keys != c_keys:
            return [], f"keys mismatch at {path}"
        pairs = []
        for k in r_keys:
            sub, err = _collect_pairs(ref[k], cand[k], f"{path}.{k}")
            if err is not None:
                return [], err
            pairs.extend(sub)
        return pairs, None

    if isinstance(ref, list):
        if not isinstance(cand, list) or len(ref) != len(cand):
            return [], f"array mismatch at {path}"
        pairs = []
        for idx, (r_item, c_item) in enumerate(zip(ref, cand)):
            sub, err = _collect_pairs(r_item, c_item, f"{path}[{idx}]")
            if err is not None:
                return [], err
            pairs.extend(sub)
        return pairs, None

    return [], f"unsupported value at {path}"


def compare_results(reference: Any, candidate: Any, abs_tol: float = 1e-9,
                    rel_tol: float = 1e-8) -> dict[str, Any]:
    pairs, error = _collect_pairs(reference, candidate)
    if error is not None:
        return {
            "pass": False,
            "max_abs_error": None,
            "rel_l2_error": None,
            "error": error,
        }
    max_abs = 0.0
    max_ref = 0.0
    sum_sq_diff = 0.0
    sum_sq_ref = 0.0
    for _, r, c in pairs:
        diff = abs(r - c)
        mag = abs(r)
        max_abs = max(max_abs, diff)
        max_ref = max(max_ref, mag)
        sum_sq_diff += diff * diff
        sum_sq_ref += mag * mag
    rel_l2 = math.sqrt(sum_sq_diff / max(sum_sq_ref, 1e-300))
    allowed = abs_tol + rel_tol * max_ref
    return {
        "pass": bool(max_abs <= allowed and rel_l2 <= rel_tol),
        "max_abs_error": max_abs,
        "max_ref_magnitude": max_ref,
        "rel_l2_error": rel_l2,
    }


def _gpu_snapshot(gpu_index: int | None) -> dict[str, Any]:
    if gpu_index is None or shutil.which("nvidia-smi") is None:
        return {}
    fields = "name,driver_version,memory.total,memory.used,utilization.gpu,clocks.sm,power.draw,temperature.gpu,compute_cap"
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--id={gpu_index}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10.0, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    keys = ["name", "driver_version", "memory_total_mib", "memory_used_mib", "utilization_gpu",
            "clocks_sm_mhz", "power_draw_w", "temperature_gpu_c", "compute_cap"]
    snap: dict[str, Any] = dict(zip(keys, parts))
    for k in ("memory_total_mib", "memory_used_mib", "utilization_gpu", "clocks_sm_mhz",
              "power_draw_w", "temperature_gpu_c"):
        try:
            snap[k] = int(float(snap[k]))
        except (KeyError, ValueError):
            pass
    return snap


def _git_info() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=5.0, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                    text=True, timeout=5.0, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def _resolve_binary(explicit: str | None, env_var: str, candidates: list[Path], name: str) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"{name} not found at {path}")
        return path
    env = os.environ.get(env_var)
    if env and Path(env).is_file():
        return Path(env)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path)
    raise SystemExit(f"could not locate {name}; pass --{name.replace('_', '-')}")


def _compile_case(case: CaseSpec, suquc: Path, work_dir: Path,
                  keep_dir: Path | None = None) -> tuple[str, float, dict[str, Any] | None]:
    target_dir = keep_dir or work_dir
    if keep_dir is not None:
        keep_dir.mkdir(parents=True, exist_ok=True)
    if case.program is not None:
        started = time.perf_counter()
        ir_text = json.dumps(case.program, allow_nan=False)
        if keep_dir is not None:
            (keep_dir / f"{case.case_id}.ir.json").write_text(ir_text, encoding="utf-8")
        return ir_text, time.perf_counter() - started, None

    assert case.grid is not None
    grid_path = target_dir / f"{case.case_id}.grid.json"
    ir_path = target_dir / f"{case.case_id}.ir.json"
    manifest_path = target_dir / f"{case.case_id}.manifest.json"
    grid_path.write_text(json.dumps(case.grid), encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.run(
        [str(suquc), "--grid", str(grid_path), "--target=cuda",
         "--manifest", str(manifest_path), "-o", str(ir_path)],
        capture_output=True, text=True, check=False,
    )
    compile_s = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"suquc --grid failed for {case.case_id}: {proc.stderr}")
    ir_text = ir_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ir_doc = json.loads(ir_text)
    ops = ir_doc.get("operations", [])
    op_count = len(ops)
    if "programs" in ir_doc:
        op_count = sum(len(p["operations"]) for p in ir_doc["programs"])
        all_ops = [o for p in ir_doc["programs"] for o in p["operations"]]
    else:
        all_ops = ops
    ir_stats = {
        "branch_count": manifest["branch_count"],
        "chunk_count": manifest["chunk_count"],
        "operation_count": op_count,
        "build_operator_count": sum(1 for o in all_ops if o.get("op") == "build_operator"),
        "evolve_count": sum(1 for o in all_ops if o.get("op") == "evolve"),
        "ir_bytes": len(ir_text.encode("utf-8")),
    }
    return ir_text, compile_s, ir_stats


def _run_cold(cuda_engine: Path, ir_path: Path, max_batch: int | None) -> float:
    cmd = [str(cuda_engine)]
    if max_batch is not None:
        cmd.append(f"--max-batch={max_batch}")
    cmd.append(str(ir_path))
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"cold engine run failed: {proc.stderr}")
    return elapsed


def run_benchmarks(args: argparse.Namespace) -> Path:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    if args.gpu is not None and not args.cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.environ["SUQU_CUDA_DEVICE"] = "0"

    suquc = _resolve_binary(args.suquc, "SUQU_COMPILER",
                            [ROOT / "_build/default/suqu/bin/suquc.exe"], "suquc")
    cpu_engine = _resolve_binary(
        args.cpu_engine, "SUQU_CPU_ENGINE",
        [ROOT / "_build_cpp/suqu_engine", ROOT / "_build_cuda/suqu_engine"], "suqu_engine")
    cuda_engine: Path | None = None
    if not args.cpu_only:
        cuda_engine = _resolve_binary(
            args.cuda_engine, "SUQU_ENGINE",
            [ROOT / "_build_cuda/suqu_engine_cuda"], "suqu_engine_cuda")

    repeats = 1 if args.quick else args.repeats
    if repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    specs = [] if args.config else builtin_cases(args.quick)
    if args.only:
        specs = [s for s in specs if any(s.workload.startswith(p) for p in args.only)]
    if args.config:
        custom_grid = json.loads(args.config.read_text(encoding="utf-8"))
        specs.append(CaseSpec(
            workload=args.config.stem,
            case_id=f"{args.config.stem}_custom",
            label=f"custom grid {args.config.name}",
            levels=None,
            n_cases=0,
            n_times=0,
            grid=custom_grid,
        ))
    if not specs:
        raise SystemExit("no benchmark cases selected")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    default_root = BENCH_HARNESS_DIR / "results"
    out_dir = args.out or (default_root / f"backends-{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    machine = bench_info(cpu_engine)
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                machine["processor"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    machine["scipy"] = "unavailable"
    try:
        import scipy
        machine["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        machine["total_ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError):
        machine["total_ram_gb"] = None
    machine["omp_num_threads"] = os.environ["OMP_NUM_THREADS"]
    machine["openblas_num_threads"] = os.environ["OPENBLAS_NUM_THREADS"]
    machine["cpu_engine_sha256_16"] = engine_binary_hash(cpu_engine)

    commit, dirty = _git_info()
    binaries: dict[str, Any] = {
        "suquc": {"path": str(suquc.resolve()), "sha256_16": engine_binary_hash(suquc)},
        "cpu_engine": {"path": str(cpu_engine.resolve()), "sha256_16": engine_binary_hash(cpu_engine)},
    }
    if cuda_engine is not None:
        binaries["cuda_engine"] = {
            "path": str(cuda_engine.resolve()),
            "sha256_16": engine_binary_hash(cuda_engine),
        }

    gpu_before = _gpu_snapshot(args.gpu)
    gpu_info: dict[str, Any] = {}
    if cuda_engine is not None:
        caps_proc = subprocess.run([str(cuda_engine), "--capabilities"], capture_output=True,
                                   text=True, timeout=15.0, check=True)
        caps = json.loads(caps_proc.stdout)
        gpu_info = {
            "name": caps.get("target_name"),
            "sm_count": caps.get("sm_count"),
            "compute_cap": gpu_before.get("compute_cap"),
            "driver_version": gpu_before.get("driver_version"),
            "memory_total_mib": gpu_before.get("memory_total_mib"),
            "memory_used_mib_before": gpu_before.get("memory_used_mib"),
            "utilization_gpu_before": gpu_before.get("utilization_gpu"),
            "clocks_sm_before_mhz": gpu_before.get("clocks_sm_mhz"),
        }
        if isinstance(gpu_before.get("utilization_gpu"), int) and gpu_before["utilization_gpu"] > 20:
            gpu_info["busy_warning"] = (
                f"GPU utilization was {gpu_before['utilization_gpu']}% before the run; "
                "timings may be contended"
            )

    print(f"Suqu backend benchmarks: {len(specs)} case(s), repeats={repeats}, quick={args.quick}")
    print(f"  suquc:       {suquc}")
    print(f"  cpu_engine:  {cpu_engine}")
    print(f"  cuda_engine: {cuda_engine or 'disabled (--cpu-only)'}")
    print(f"  output:      {out_dir}\n")

    abs_tol = 1e-9
    rel_tol = 1e-8
    started_all = time.perf_counter()
    cases_out: list[dict[str, Any]] = []
    partial = False
    accuracy_all = True

    results_path = out_dir / "results.json"

    def save_report(is_partial: bool) -> None:
        gpu_now = _gpu_snapshot(args.gpu)
        gpu_payload = dict(gpu_info) if gpu_info else {}
        if gpu_payload:
            gpu_payload["memory_used_mib_after"] = gpu_now.get("memory_used_mib")
            gpu_payload["clocks_sm_after_mhz"] = gpu_now.get("clocks_sm_mhz")
            gpu_payload["temperature_gpu_after_c"] = gpu_now.get("temperature_gpu_c")
        payload = {
            "schema_version": 1,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "command": "python3 " + " ".join(shlex.quote(a) for a in sys.argv),
            "quick": args.quick,
            "partial": is_partial,
            "repeats": repeats,
            "single_gpu_max_cases": args.single_gpu_max_cases,
            "max_mode_time_s": args.max_mode_time,
            "cpu_only": args.cpu_only,
            "total_elapsed_s": time.perf_counter() - started_all,
            "accuracy_pass": accuracy_all,
            "git_commit": commit,
            "git_dirty": dirty,
            "machine": machine,
            "binaries": binaries,
            "gpu": gpu_payload or None,
            "cases": cases_out,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_out = results_path.with_suffix(".json.tmp")
        tmp_out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp_out.replace(results_path)
        generate_report(results_path, out_dir)

    with tempfile.TemporaryDirectory(prefix="suqu-bench-") as tmp:
        work_dir = Path(tmp)
        sg_client = ServeClient(cuda_engine, ["--max-batch=1"]) if cuda_engine else None
        bg_client = ServeClient(cuda_engine) if cuda_engine else None
        try:
            for spec in specs:
                if cases_out and args.budget is not None and (time.perf_counter() - started_all) > args.budget:
                    partial = True
                    print(f"  (stopped: budget {args.budget:g}s exhausted)")
                    break
                print(f"[{spec.case_id}] {spec.label}", flush=True)
                ir_text, compile_s, ir_stats = _compile_case(
                    spec, suquc, work_dir,
                    keep_dir=(out_dir / "ir") if args.keep_ir else None,
                )
                ir_path = work_dir / f"{spec.case_id}.ir.json"
                ir_path.write_text(ir_text, encoding="utf-8")
                if ir_stats is not None:
                    spec.n_cases = ir_stats["branch_count"]
                    spec.n_times = 0

                # Untimed baseline + accuracy gate.
                cpu_base = json.loads(subprocess.run(
                    [str(cpu_engine), str(ir_path)], capture_output=True, text=True, check=True
                ).stdout)
                accuracy: dict[str, Any] = {"abs_tol": abs_tol, "rel_tol": rel_tol, "pass": True}
                run_sg = sg_client is not None and spec.n_cases <= args.single_gpu_max_cases
                if bg_client is not None:
                    if run_sg and sg_client is not None:
                        sg_res, _, _ = sg_client.send_program(ir_text, max_batch=1)
                        cmp = compare_results(cpu_base, sg_res, abs_tol=abs_tol, rel_tol=rel_tol)
                        accuracy["single_gpu"] = cmp
                        accuracy["pass"] = accuracy["pass"] and cmp["pass"]
                    bg_res, _, _ = bg_client.send_program(ir_text)
                    cmp = compare_results(cpu_base, bg_res, abs_tol=abs_tol, rel_tol=rel_tol)
                    accuracy["batch_gpu"] = cmp
                    accuracy["pass"] = accuracy["pass"] and cmp["pass"]
                    accuracy_all = accuracy_all and accuracy["pass"]
                if not accuracy["pass"]:
                    print(f"  ACCURACY FAILED: {accuracy}", flush=True)

                runs: dict[str, Any] = {"cpu": {"wall_samples_s": []}}
                mode_repeats: dict[str, int] = {"cpu": repeats}
                if cuda_engine is not None:
                    bg_cold = _run_cold(cuda_engine, ir_path, None)
                    runs["batch_gpu"] = {"wall_samples_s": [], "cold_wall_s": bg_cold}
                    mode_repeats["batch_gpu"] = repeats
                    if run_sg:
                        sg_cold = _run_cold(cuda_engine, ir_path, 1)
                        runs["single_gpu"] = {"wall_samples_s": [], "cold_wall_s": sg_cold}
                        mode_repeats["single_gpu"] = repeats
                    else:
                        runs["single_gpu"] = {
                            "wall_samples_s": [],
                            "skipped_reason": f"B={spec.n_cases} > --single-gpu-max-cases {args.single_gpu_max_cases}",
                        }

                done_counts = {m: 0 for m in mode_repeats}
                for r in range(repeats):
                    order = [MODES[(r + offset) % len(MODES)] for offset in range(len(MODES))]
                    for mode in order:
                        if mode not in mode_repeats or done_counts[mode] >= mode_repeats[mode]:
                            continue
                        if mode == "cpu":
                            t0 = time.perf_counter()
                            proc = subprocess.run([str(cpu_engine), str(ir_path)],
                                                  capture_output=True, text=True, check=True)
                            wall = time.perf_counter() - t0
                            json.loads(proc.stdout)
                            runs["cpu"]["wall_samples_s"].append(wall)
                        elif mode == "single_gpu" and sg_client is not None:
                            _, wall, stats = sg_client.send_program(ir_text, max_batch=1)
                            runs["single_gpu"]["wall_samples_s"].append(wall)
                            if "gpu_kernel_time_s" in stats:
                                runs["single_gpu"].setdefault("kernel_samples_s", []).append(
                                    stats["gpu_kernel_time_s"])
                        elif mode == "batch_gpu" and bg_client is not None:
                            _, wall, stats = bg_client.send_program(ir_text)
                            runs["batch_gpu"]["wall_samples_s"].append(wall)
                            if "gpu_kernel_time_s" in stats:
                                runs["batch_gpu"].setdefault("kernel_samples_s", []).append(
                                    stats["gpu_kernel_time_s"])
                        done_counts[mode] += 1
                        if wall > args.max_mode_time and mode_repeats[mode] > 1:
                            mode_repeats[mode] = 1
                            runs[mode]["repeat_capped"] = True

                for mode, record in runs.items():
                    record["peak_rss_kb"] = peak_rss_kb()
                    record["repeats_used"] = len(record["wall_samples_s"])
                cpu_med = sorted(runs["cpu"]["wall_samples_s"])[len(runs["cpu"]["wall_samples_s"]) // 2]
                msg = f"  CPU {cpu_med * 1e3:8.2f} ms (n={len(runs['cpu']['wall_samples_s'])})"
                if runs.get("single_gpu", {}).get("wall_samples_s"):
                    sg_s = runs["single_gpu"]["wall_samples_s"]
                    sg_med = sorted(sg_s)[len(sg_s) // 2]
                    msg += f" | 1-GPU {sg_med * 1e3:8.2f} ms ({cpu_med / sg_med:5.2f}x, n={len(sg_s)})"
                else:
                    msg += " | 1-GPU    skipped (batch cap)"
                if runs.get("batch_gpu", {}).get("wall_samples_s"):
                    bg_s = runs["batch_gpu"]["wall_samples_s"]
                    bg_med = sorted(bg_s)[len(bg_s) // 2]
                    msg += f" | batch-GPU {bg_med * 1e3:8.2f} ms ({cpu_med / bg_med:5.2f}x, n={len(bg_s)})"
                msg += f" | acc={'PASS' if accuracy['pass'] else 'FAIL'}"
                print(msg, flush=True)

                cases_out.append({
                    "id": spec.case_id,
                    "workload": spec.workload,
                    "label": spec.label,
                    "levels": spec.levels,
                    "n_cases": spec.n_cases,
                    "n_times": spec.n_times,
                    "compile_s": compile_s,
                    "ir": ir_stats,
                    "accuracy": accuracy,
                    "runs": runs,
                })
                save_report(partial)
        except KeyboardInterrupt:
            partial = True
            print("  (interrupted: saving partial report)", flush=True)
        finally:
            if sg_client is not None:
                sg_client.close()
            if bg_client is not None:
                bg_client.close()

    elapsed_all = time.perf_counter() - started_all
    save_report(partial)
    if args.keep_ir:
        print(f"  IR files:  {out_dir / 'ir'}")
    report_path = out_dir / "report.md"
    print(f"\nCompleted in {elapsed_all:.1f}s (accuracy={'PASS' if accuracy_all else 'FAIL'})")
    print(f"Results: {results_path}")
    print(f"Report:  {report_path}")
    return results_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run backend benchmarks and generate report")
    run_p.add_argument("--gpu", type=int, default=None,
                       help="physical GPU index for CUDA_VISIBLE_DEVICES (e.g. 5)")
    run_p.add_argument("--repeats", type=int, default=3)
    run_p.add_argument("--quick", action="store_true", help="1 repeat and reduced sweep sizes")
    run_p.add_argument("--only", nargs="*", default=(), metavar="WORKLOAD",
                       help="only run built-in workloads matching these prefixes")
    run_p.add_argument("--config", type=Path, default=None, help="custom suquc --grid JSON file")
    run_p.add_argument("--budget", type=float, default=None, help="wall-clock budget in seconds")
    run_p.add_argument("--single-gpu-max-cases", type=int, default=128,
                       help="skip single-GPU (batch=1) repeats above this batch size (default 128)")
    run_p.add_argument("--max-mode-time", type=float, default=8.0,
                       help="drop a mode to 1 timed repeat on a case if one call exceeds this (s)")
    run_p.add_argument("--out", type=Path, default=None, help="output directory")
    run_p.add_argument("--suquc", default=None)
    run_p.add_argument("--cpu-engine", default=None)
    run_p.add_argument("--cuda-engine", default=None)
    run_p.add_argument("--cpu-only", action="store_true", help="skip CUDA modes (for CPU-only CI)")
    run_p.add_argument("--keep-ir", action="store_true", help="retain generated IR files")

    rep_p = sub.add_parser("report", help="regenerate Markdown/CSV/figures from results.json")
    rep_p.add_argument("results_json", type=Path)
    rep_p.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "report":
        report = generate_report(args.results_json, args.out)
        print(f"Report: {report}")
        return 0

    results_path = run_benchmarks(args)
    return 0 if json.loads(results_path.read_text())["accuracy_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
