# Performance benchmarks

## Backend comparison: CPU vs single GPU vs batch GPU

`scripts/benchmark_backends.py` measures the **same compiled IR v1 program**
across three execution modes and writes `results.json`, `report.md`,
`summary.csv`, and matplotlib figures under `figures/`:

- **`cpu`:** original C++20/Eigen `suqu_engine` (1 thread; BLAS/OpenMP pinned to 1).
- **`single_gpu`:** `suqu_engine_cuda --serve --max-batch=1` (warm CUDA context,
  one trajectory/eigensolve per GPU batch).
- **`batch_gpu`:** `suqu_engine_cuda --serve` with the persistent SM work queue
  and batched cyclic-Jacobi ground states.

```sh
# Full built-in suite on physical GPU 5 (default: 3 interleaved repeats per case):
python3 scripts/benchmark_backends.py run --gpu 5

# Quick smoke run (~45 s):
python3 scripts/benchmark_backends.py run --gpu 5 --quick

# Selected workloads, custom suquc --grid file, or retained IR:
python3 scripts/benchmark_backends.py run --gpu 5 --only rabi_scaling device_ensemble
python3 scripts/benchmark_backends.py run --gpu 5 --config my_grid.json --keep-ir

# Re-render tables and figures offline from saved results (no GPU needed):
python3 scripts/benchmark_report.py demo/suqu-experiment/benchmark/results/backends-<timestamp>/results.json
```

Built-in workloads (`--only <prefix>` selects a subset):

| Workload | What it exercises |
|---|---|
| `rabi_scaling` | Uniform-grid closed-system batch sweep at `levels = 3`, `B ∈ {1, 8, 32, 128, 512}` |
| `rabi_levels` | Hilbert-space level sweep at fixed `B = 32`, `levels ∈ {8, 16}` |
| `device_ensemble` | Scenario 1: `D` distinct qubit settings × `M` drive points (CSE + batched Jacobi + RK4) |
| `lindblad_t1` | Open-system Lindblad `T1` sweeps via `suqu_experiment` collapse operators |
| `heterogeneous_lengths` | `1×, 4×, 16×, 32×` trajectory-length variance (persistent SM work queue) |
| `eigensolver_grid` | Batched small-matrix cyclic-Jacobi spectra (`d ∈ {3, 8, 16, 32}`) |

Every case verifies GPU results against the 1-thread CPU reference before timing
counts (`abs_tol = 1e-9`, `rel_tol = 1e-8`; eigenvector global phases aligned or
excluded), and the runner exits nonzero if parity fails. Cold one-shot GPU
startup is recorded separately from warm `--serve` wall time, and per-request
`--stats` kernel time is reported alongside JSON/H2D/D2H overhead. `results.json`
and `report.md` are checkpointed after every case, so an interrupted run still
leaves a usable partial report. To keep full runs to a few minutes, `single_gpu`
repeats are skipped above `B = 128` (`--single-gpu-max-cases`) and any mode taking
> 8 s per call drops to 1 timed repeat (`--max-mode-time`). Use an idle GPU
(`--gpu <n>`) for publishable numbers; the report records GPU utilization and
warns if contended.

## Single-qubit experiment benchmarks

Answer "how fast is this?" with reproducible numbers rather than anecdote.
Most benches are deliberately **single-qubit**: multi-qubit scaling is
superlinear (5 transmons at dim 243 take ~7 s, 6 take ~111 s) and is covered in
`ROADMAP.md` rather than here. Bench `09_carrier_frame_cost` adds the
lab-vs-rotating carrier scaling check at D=36 and a dense D=243 control.

```sh
cd demo/suqu-experiment
python3 benchmark/run_benchmarks.py            # full run, medians over 3
python3 benchmark/run_benchmarks.py --quick    # 1 repeat, 10 s per bench
python3 benchmark/run_benchmarks.py --list     # what exists, and its budget
python3 benchmark/run_benchmarks.py --only 06 --repeats 5
```

These single-qubit benches cover experiment-level costs inside `suqu_experiment`
(Rabi/Ramsey/T1/Echo/Spectroscopy, frames, shot averaging, notebooks); use the
backend comparison suite above for CPU vs. single-GPU vs. batch-GPU scaling.

Every run writes a new directory so history is kept:

```
benchmark/results/2025-11-25T13-35-14Z/
  report.md      # tables + "reading these numbers"
  results.json   # same data, for plotting / regression tracking
```

## What each bench measures

| Bench | Knob | What to look for |
|---|---|---|
| `01_experiment_types` | which experiment | relative cost of the five experiments |
| `02_sweep_cases` | number of sweep points | should be linear (~10 ms/case) |
| `03_resolution` | output time points (`dt`) | linear; the engine takes 200 RK4 substeps per interval |
| `04_levels` | Hilbert size (2…16 levels) | weak growth at single-qubit scale |
| `05_closed_vs_open` | ket vs density matrix | open system costs ~7x (rank-2 to rank-3 object) |
| `06_frame` | rotating vs lab frame | rotating is ~20x faster for the same physics |
| `09_carrier_frame_cost` | compiler-carrier lab vs rotating RWA; D=3, 36, 243 | lab sampling cost and multi-qubit scaling; see `results/carrier-frame-cost-2026-12-16/carrier_frame_cost.md` |
| `10_ashn_compilation` | calibrated AshN B/SU(4) compilation+simulation at 9- and 36-qubit pair-factorised scale vs QCIS | AshN `suqu-json` compile/run dispatch and comparison; see `results/ashn-compilation-2026-12-21/ashn_compilation.md` |
| `07_shot_averaging` | quasi-static shots | ~56 ms/shot, one engine call per shot |
| `08_notebooks` | the deliverable notebooks | end-to-end cost of what a user actually runs |

## Reading the numbers

- **`wall`** is what the user waits for, and **includes ~1.5 ms of process
  startup** per engine call (the demo shells out to `suqu_engine`).
- **`engine`** is the solver's own reported time, so `wall - engine` is the
  Python/JSON/subprocess overhead.
- **`per case`** divides by the number of sweep points: a whole sweep is one
  engine call, which is the demo's main performance story.
- **`per 1000 output points`** is only shown when a bench declares a uniform
  time grid; otherwise it would be a meaningless average (T1's grid length
  depends on its delay).
- **medians** come from `--repeats`; a single repeat makes `±` read `0.00`,
  which means "unknown", not "perfectly stable".

## Caveats

- Single-qubit only — says nothing about the multi-qubit cost that real
  circuits care about.
- **No QuTiP baseline** exists in this project, so this answers "how fast is
  Suqu", not "how fast compared to QuTiP".
- Numbers are machine-specific. Each report records `nproc`, platform, and the
  engine's SHA-256 prefix so two reports are comparable.
- The notebooks bench runs the real notebooks; it is the slowest bench and is
  clamped by its budget.
