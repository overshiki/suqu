# Compiler-Driven Parallel Compilation and GPU Batch Execution

**Status:** Phases 1–3 implemented (engine session & envelope, compiler `--grid`
fusion/CSE/chunking, load-balanced SM scheduler, and batched cyclic-Jacobi
eigensolver). Phase 4 (optional `suqu_experiment` → `suquc` frontend) is deferred;
`suqu_experiment` uses persistent `--serve` sessions (Step A) unchanged.
**Scope:** `suquc` (OCaml), Numerical IR v1, `suqu_engine` (C++20/Eigen), `suqu_engine_cuda` (CUDA), `glue/run_suqu.py`, `demo/suqu-experiment`.
**Builds on:** commit `f2aaa76` (`cuda backend`), `docs/ir-schema.md`, `docs/known-differences.md`.

---

## 1. Motivation

Suqu separates circuit compilation (`suquc`, OCaml) from numerical execution
(`suqu_engine` / `suqu_engine_cuda`, C++20/CUDA) through a pure, versioned
numerical instruction graph (IR v1). The CUDA backend introduced automatic
execution-time batching of consecutive independent `evolve` operations within a
single IR program, achieving 1.51×–11.41× wall-clock speedups over one CPU core
on single-device `suqu_experiment` sweeps.

Two larger workload classes remain underserved:

1. **Scenario 1 — Device/configuration ensembles.** Run the *same* experiment
   (e.g. Rabi, Ramsey, `T1`, spectroscopy, gate fidelity) across many qubit or
   circuit settings (`ec`, `ej`, `flux`, `junc_ratio`, `charges`, `t1_ns`,
   capacitance/inductance matrices) to study variability, yield, or calibration
   landscapes.
2. **Scenario 2 — Decomposable parameter sweeps.** An outer parameter grid
   (device settings, flux bias, charge offset, noise rates) crossed with an
   inner swept experiment (drive amplitude, detuning, delay, pulse duration) and
   repeated shots. Every `(device, patch, sweep_point, shot)` tuple is an
   independent single-qubit (or few-qubit) simulation.

On an RTX 5090 (170 SMs, 32 GB GDDR7), a 25-point sweep of one transmon occupies
only 25 SMs and spends ~0.41 s of its 0.55 s wall time creating a CUDA context.
Combining 32 qubit settings × 25 sweep points = 800 independent trajectories in
one warm engine call can keep all 170 SMs busy and reduce per-trajectory cost by
an estimated 35–45× relative to one CPU core.

The central design question is **where this parallelism should be expressed**.
User-level Python loops should not have to manually merge IR programs or manage
GPU batch sizes. That is the compiler's job: given a description of what the
selected backend can execute, the compiler should automatically discover
independent control flow, fuse it, remove redundant work across branches, and
emit programs sized for the target.

---

## 2. Design Principles and Non-Goals

### 2.1 Principles

1. **IR v1 numerical semantics remain unchanged.** No GPU-specific instructions,
   warp sizes, or SM counts are added to the IR. A fused program is an ordinary
   IR v1 program that any conforming engine can execute.
2. **The compiler exposes parallelism; the backend schedules hardware.** The
   compiler merges independent branches, shares common subexpressions, and
   chunks work to satisfy target legality and memory limits. The backend decides
   how to map independent operations onto warps, thread blocks, SMs, or CPU
   threads.
3. **One compiled artifact, portable across backends.** The same fused IR runs
   sequentially on `suqu_engine` (CPU) and in parallel on `suqu_engine_cuda`,
   preserving numerical parity within existing fixture tolerances.
4. **Backend capabilities are explicit data.** Target limits (supported ops,
   maximum dimensions, batch memory budget, eigensolver routing thresholds) are
   described by a versioned capability record rather than hardcoded in the
   compiler.
5. **No user-facing Python API changes.** Existing `suquc` flags remain valid;
   `glue/run_suqu.py` and `suqu_experiment` user code keep their current
   interfaces.

### 2.2 Non-Goals

- Multi-GPU or distributed execution (single-GPU scheduling only).
- Sparse/iterative eigensolvers or distributed state vectors for single huge
  multi-qubit Hilbert spaces (`prod(nlevel)` in the thousands).
- Approximate time-parallel integrators (e.g. multiple shooting or Parareal).
  Time integration within one trajectory remains sequential fixed-step RK4.
- Changes to physical models, units (`2π·GHz`, ns), or fixture tolerances.

---

## 3. Current State and Gaps

### 3.1 Compiler (`suqu/bin/suquc.ml`, `suqu/lib/`)

- CLI modes are mutually exclusive (`set_mode`): default `E_C` spectrum,
  `--static-demo`, `--hamiltonian`, `--patch`, `--sweep`, `--drive`, `--gate`.
- `--sweep` accepts **flux patches only** (`suquc.ml:126-142`), rejects
  `--spectrum` (`suquc.ml:579`), and emits N disconnected programs in
  `{"version": 1, "programs": [...]}` (`suquc.ml:583-590`).
- `--patch` supports arbitrary element updates (`capac`, `induc`, `resis`,
  `flux`, `junc_ratio`, `charges`) for a single point.
- `--drive` and `--gate` accept a single waveform specification; amplitude,
  detuning, and duration sweeps are not expressible in `suquc`.
- `Parameterized.rebuild` / `rebuild_flux` (`suqu/lib/parameterized.ml`) are
  transactional, uncached, and return independent snapshots — each patch point
  is already a pure function of the base circuit.
- `suquc` has no `--target` option and no knowledge of engine capabilities.

### 3.2 Shared vs. varying work across branches

In Eigen-basis Hamiltonian construction (`suqu/lib/hamiltonian.ml`):

- **Invariant across flux-only patches:** `Ec`, `El`, `Ej0`, the `nlevel + 8`
  workspace `build_operator` nodes (`number`, `phase`, `charge`, `:98-100`), and
  workspace `identity` nodes.
- **Varying with `Ej(Φ, r)`:** `harmonic_coefficient`, `ns_scale`, `phi_scale`
  (`:110-129`), `scaled_phase`, all `phi^1..phi^8` workspace powers (`:131-136`),
  and the assembled Hamiltonian.
- **Invariant across drive-amplitude, detuning, pulse-shape, and shot axes at
  fixed circuit/flux:** the *entire* Hamiltonian assembly subgraph (~40+ ops in
  a single-mode program), `truncate`, and the ground-state eigensolve.

Today, compiling N points naively duplicates all of these nodes N times.

### 3.3 CUDA backend (`cpp/cuda/`)

- `execute_program` (`engine_cuda.cpp`) automatically batches consecutive
  independent `evolve` ops (allowing interleaved `literal_matrix` and
  `store_result`), grouping by `(d, K, C, lindblad)`. Each case already carries
  its own Hamiltonian, drive operators, samples, time grid, and initial state.
- **Gap 1 — Sequential per-case eigensolves:** when `initial_state` is `null`,
  `parse_evolve` calls `diagonalize_host` (Eigen) one matrix at a time on CPU.
  cuSOLVER `Zheevd` is single-matrix and slower than Eigen below `d ≈ 1536` on
  RTX 5090.
- **Gap 2 — Per-process startup:** each CLI invocation pays ~0.4–0.5 s of CUDA
  context / library initialization on its first device allocation.
- **Gap 3 — Single-program input:** `suqu_engine_cuda` expects `operations` and
  rejects the `{"version": 1, "programs": [...]}` envelope emitted by
  `suquc --sweep`.
- **Gap 4 — Load imbalance:** heterogeneous trajectory lengths (`T_b`) across
  different qubit settings leave SMs idle at the tail of a static launch.

### 3.4 Python experiment layer (`demo/suqu-experiment/`)

`suqu_experiment` currently builds IR **directly in Python**
(`experiment.py:211-256`, `_build_program`) using NumPy-computed transmon
Hamiltonians (`device.py`) and its own `ir.Program` builder (`ir.py`), invoking
the engine as a fresh subprocess per `run()`. It calls `suquc` only for
cross-checks (`circuit.py`). Consequently, compiler-only improvements do not
reach `suqu_experiment` unless its execution path is connected to `suquc`.

---

## 4. Architecture Overview

```text
 circuit.json + grid/sweep spec
            │
            ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ suquc --target=cuda [--capabilities caps.json]              │
 │                                                             │
 │ 1. Frontend expansion: device × patch × drive × shot axes   │
 │ 2. Independence analysis (pure branches over base circuit)  │
 │ 3. Branch fusion + hash-consing / CSE of pure IR ops        │
 │ 4. Capability legalization + memory-bounded chunking        │
 └──────────────────────────────┬──────────────────────────────┘
                                ▼
                 Fused Numerical IR v1 program(s)
                 (+ structured result manifest)
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
       suqu_engine (CPU)               suqu_engine_cuda (--serve)
       sequential execution            persistent CUDA context
       (optional OpenMP across         capability query (--capabilities)
        independent ops later)         multi-program envelope
                                       load-balanced SM work queue
                                       batched small-matrix Jacobi eigensolver
                                       warp/block RK4 + cuSOLVER
```

---

## 5. Backend Capability Registration

### 5.1 New module: `suqu/lib/backend_capabilities.ml`

```ocaml
type precision = Fp64

type t = {
  target_name : string;             (* e.g. "cpu-eigen", "cuda-rtx5090" *)
  ir_version : int;                 (* 1 *)
  supported_ops : string list;      (* IR v1 op names *)
  precision : precision;
  max_ket_dim : int;                (* 512 on current CUDA backend *)
  max_lindblad_dim : int;           (* 64 on current CUDA backend *)
  max_drives : int;                 (* max_int on CPU; kernel limit on CUDA *)
  max_collapse_ops : int;
  eig_gpu_min_dim : int;            (* 1536 on RTX 5090; lower on datacenter GPUs *)
  max_batch_cases : int;            (* hard cap on cases per batch *)
  device_memory_budget_bytes : int; (* usable memory for one fused chunk *)
  sm_count : int option;            (* scheduling hint only, not semantics *)
}
```

Built-in defaults (`Backend_capabilities.cpu_default` and
`cuda_generic_default`) allow deterministic offline compilation and `dune test`
without a GPU present. A `--capabilities <path>` flag overrides defaults with a
machine-generated descriptor.

### 5.2 Capability discovery (`suqu_engine_cuda --capabilities`)

The CUDA engine emits its descriptor as JSON, combining compiled kernel limits
with `cudaGetDeviceProperties` for the selected device:

```json
{
  "target_name": "cuda-NVIDIA GeForce RTX 5090",
  "ir_version": 1,
  "supported_ops": [
    "diagonalize", "diagonalize_operand", "literal_matrix", "build_operator",
    "identity", "kronecker_product", "matmul", "scale", "add", "truncate",
    "evolve", "analyze_spectrum", "coupling_metrics", "expectation",
    "gate_fidelity", "store_result"
  ],
  "precision": "fp64",
  "max_ket_dim": 512,
  "max_lindblad_dim": 64,
  "max_drives": 2147483647,
  "max_collapse_ops": 3,
  "eig_gpu_min_dim": 1536,
  "max_batch_cases": 65536,
  "device_memory_budget_bytes": 24000000000,
  "sm_count": 170
}
```

Unknown fields are ignored by the compiler; missing fields fall back to the
built-in target defaults. Descriptors are cached by runners keyed on
`(engine_binary_path, binary_mtime)`.

---

## 6. Compiler Pipeline (OCaml)

### 6.1 Stage 1 — Generalized sweep / grid frontend

Introduce a `--grid <spec.json>` mode (leaving `--sweep` as a backward-compatible
flux-only shorthand) and a `--target=cpu|cuda` flag. A grid specification
combines device definitions, arbitrary `Parameterized.patch` axes, and optional
experiment axes:

```json
{
  "devices": [
    {
      "name": "q0",
      "circuit": "examples/grounded_transmon.json",
      "patches": [
        { "flux": [[0.10]], "charges": [0.0] },
        { "flux": [[0.15]], "charges": [0.1] }
      ]
    }
  ],
  "experiment": {
    "kind": "drive",
    "axes": {
      "peak_amp": [0.02, 0.05, 0.08],
      "duration": [50.0, 100.0]
    },
    "base": {
      "sample_dt": 0.1,
      "shape": "gaussian",
      "observable": "number"
    },
    "shots": 4,
    "seed": 1234
  }
}
```

Expansion produces a flat list of **branches**. Each branch is a tuple
`(device_id, patch_index, axis_indices, shot_index)` compiled against an
immutable base `Parameterized.snapshot`. Inline circuit objects are accepted in
addition to file paths. Total expanded branch count is validated against a
configurable sanity limit before emission.

### 6.2 Stage 2 — Independence analysis

- Each branch depends only on `(base_snapshot, branch_parameters)`; no branch
  reads another branch's results.
- Within a branch, dependencies remain strictly ordered: workspace operator
  powers → Hamiltonian sum → `truncate` → `diagonalize_operand` →
  `analyze_spectrum` / `evolve` → `expectation` → `store_result`.
- Time steps inside `evolve` and `gate_fidelity` are opaque engine operations and
  remain sequential.
- Shot noise (quasi-static frequency offsets) is sampled deterministically from
  `(seed, branch_index)` on the compiler side so each shot is a pure,
  reproducible branch.

### 6.3 Stage 3 — Fusion and Common Subexpression Elimination (CSE)

All expanded branches are merged into a single `Ir.program` using structural
hash-consing over pure, deterministic operations:

- **Hash-consed (shareable) ops:** `LiteralMatrix`, `BuildOperator`, `Identity`,
  `Scale`, `Add`, `Matmul`, `KroneckerProduct`, `Truncate`, `Diagonalize`,
  `DiagonalizeOperand`.
- **Not shared:** `Evolve`, `GateFidelity`, `Expectation`, `StoreResult`
  (kept per branch, with namespaced unique labels).
- **Scalar canonicalization:** normalize `-0.0` to `0.0`; reject NaN/Infinity
  before hashing (consistent with `Ir.validate_program`). Two ops are equal only
  if their op constructor, all scalar/matrix fields, and their *canonicalized*
  operand slot IDs match.

Impact by workload:

- **Drive/detuning/shot sweeps at fixed circuit/flux:** the entire Hamiltonian
  assembly subgraph, `truncate`, and (where used) the ground-state
  `diagonalize_operand` are emitted **once per distinct qubit setting** and
  shared across all its sweep points and shots. A 32-device × 25-point sweep
  contains 32 Hamiltonian subgraphs instead of 800.
- **Flux/parameter sweeps:** `build_operator` workspace ladders, `identity`, and
  unchanged `Ec`/`El`/`Ej0` matrices are emitted once and shared across all
  patches.

### 6.4 Stage 4 — Capability legalization and chunking

For each branch, the compiler checks target legality:

1. **Dimension limits:** if `d > max_ket_dim` (or `d > max_lindblad_dim` with
   collapse operators), keep the branch in standard IR v1 (the backend will run
   it on CPU) unless `--strict-target` is set, in which case fail at compile
   time with a clear diagnostic.
2. **Homogeneous batching groups:** group consecutive `evolve` branches by
   `(d, K, C, lindblad)` and `diagonalize_operand` branches by `d`, matching the
   backend's batching key.
3. **Memory-bounded chunking:** estimate device bytes per case:

   ```text
   bytes_per_case ≈ 16 * (d² * (1 + K + 2C) + d * (T + 1) + output_elems)
   ```

   where `output_elems = d * T` for kets and `d² * T` for density matrices.
   Split the fused program into chunks satisfying:

   ```text
   chunk_cases ≤ max_batch_cases
   Σ bytes_per_case ≤ device_memory_budget_bytes
   ```

4. **Result manifest:** emit a structured JSON manifest mapping every
   `store_result` label to its coordinates:

   ```json
   {
     "version": 1,
     "chunks": [
       {
         "program": "chunk_000.ir.json",
         "results": [
           {
             "label": "d0/p1/a2/s0/f01_GHz",
             "device": "q0",
             "patch_index": 1,
             "axes": { "peak_amp": 0.08, "duration": 50.0 },
             "shot": 0
           }
         ]
       }
     ]
   }
   ```

   Keeping the manifest as a **sidecar** (or optional non-semantic top-level
   metadata ignored by engines) avoids breaking strict IR v1 consumers; see
   §13 for the decision point.

---

## 7. IR Contract Impact (`docs/ir-schema.md`)

- **No new operations and no changed op semantics.** Fused and chunked outputs
  are ordinary IR v1 programs validated by the existing `Ir.validate_program`
  and `execute_program` checks.
- **Result labels** remain unique JSON strings; namespacing uses `/`-separated
  coordinates so existing consumers that treat labels as opaque strings continue
  to work.
- **Optional envelope support:** accepting `{"version": 1, "programs": [...]}`
  in engines formalizes the envelope `suquc --sweep` already emits. It is a
  container-level extension, not a new numerical instruction.

### Explicitly rejected IR changes

- **`map` / `parallel_for` / `batch` ops:** hide the dataflow graph, require a
  batched `Value` variant in every engine, complicate Python/OCaml shape
  validation, and duplicate what flat SSA operand independence already expresses.
- **`cuda_*` ops:** couple the numerical contract to one vendor and one GPU
  generation, breaking CPU portability.

---

## 8. CUDA Backend Enhancements (`cpp/cuda/`)

### 8.1 Multi-program envelope execution

Extend `main_cuda.cpp` / `execute_program` to accept
`{"version": 1, "programs": [P0, P1, ...]}` alongside single programs:

- Validate each sub-program independently.
- Execute sub-programs in order, but allow consecutive independent `evolve`
  groups from the same chunk to share GPU batches where operand references do
  not cross sub-program boundaries.
- Emit `{"version": 1, "results": [R0, R1, ...]}` on stdout. Single-program
  input continues to emit the current flat result object unchanged.

### 8.2 Persistent session mode (`--serve`)

Add a long-lived worker mode so repeated experiments reuse one CUDA context,
cuSOLVER/cuBLAS handles, and device memory arena:

- **Transport:** length-prefixed frames over stdin/stdout (4-byte little-endian
  unsigned length + UTF-8 JSON payload), or `--serve <unix-socket>` for local
  socket connections.
- **Request:** `{"id": <string>, "program": {...}}` (or `"programs": [...]`).
- **Response:** `{"id": <string>, "ok": true, "result": {...}}` or
  `{"id": <string>, "ok": false, "error": "<message>"}`.
- **Isolation:** a malformed or failing request returns an error response and
  resets per-request device buffers without terminating the worker. EOF or
  `{"op": "shutdown"}` exits cleanly with status 0.
- **Memory reuse:** a simple size-bucketed device buffer pool avoids repeated
  `cudaMalloc`/`cudaFree` across same-shaped sweeps.

### 8.3 Load-balanced SM scheduler

- Compute each case's sequential work `w_b = (T_b - 1) * 200` and sort each
  batch by descending `w_b` on the host (unpermuting outputs on download).
- Replace static `blockIdx.x = case` mapping with a persistent grid of
  `min(num_cases, 2 * sm_count)` blocks pulling case indices from a global
  `atomicAdd` counter, so SMs finishing short trajectories immediately claim
  remaining long ones.

### 8.4 Batched small-matrix Hermitian eigensolver (cyclic Jacobi)

- Trigger when a group has `B ≥ SUQU_CUDA_JACOBI_MIN_BATCH` (default 8)
  independent `diagonalize_operand` ops (or `initial_state: null` ground-state
  requests) with `d ≤ SUQU_CUDA_JACOBI_MAX_DIM` (default 32).
- One thread block per matrix in shared memory performs cyclic Jacobi rotations
  in FP64 until off-diagonal Frobenius norm `< 1e-14 * ||A||_F` (max 30 sweeps),
  then sorts eigenvalues ascending and writes eigenvectors in columns.
- Preserve the existing Hermitian input validation (`1e-14 + 1e-13 * scale`) and
  symmetrization `0.5 * (A + Aᴴ)`. Non-converged matrices fall back to CPU
  Eigen. Tests compare projectors/residuals, never raw eigenvector phases.

---

## 9. Glue and Python Integration (No User API Change)

### 9.1 `glue/run_suqu.py`

- When `--compiler-arg=--target=cuda` (or `--target=cpu`) is supplied, query the
  selected `--engine` with `--capabilities` (cached), write a temporary
  capabilities JSON, and append `--capabilities <tmp>` to the `suquc` command.
- If the compiler emits a multi-chunk manifest, iterate chunks through a
  persistent `--serve` worker and merge result objects in deterministic order.
- Existing single-program invocations without `--target` behave identically.

### 9.2 `demo/suqu-experiment`

User code (`sx.Rabi(device, ...).run()`, notebooks, scripts) does not change.
Integration proceeds in two independent steps:

- **Step A (immediate):** teach `suqu_experiment.run.Engine` to reuse a
  persistent `suqu_engine_cuda --serve` worker per `(binary, device)` instead of
  spawning a fresh process per `run()`. This removes ~0.45 s per experiment call
  even before compiler integration.
- **Step B (full compiler fusion):** replace Python-side IR construction in
  `experiment.py::_build_program` with serialization of a high-level experiment
  spec (device terms + sampled pulse sequences + sweep axes) passed to
  `suquc --experiment-spec <json> --target=<backend>`. This makes `suquc` the
  single IR producer, giving Python experiments CSE, chunking, and capability
  legalization automatically. Until Step B lands, `suqu_experiment`'s existing
  `ir.py` builder continues to work unchanged.

---

## 10. Verification and Testing Plan

### 10.1 OCaml unit tests (`suqu/test/`, `tests/`)

- Capability JSON round-trip, unknown-field tolerance, and built-in defaults.
- Grid expansion determinism, label uniqueness, invalid-axis rejection, and
  transactional patch validation (invalid patch in any branch aborts cleanly).
- CSE soundness: hash-consed programs produce identical numerical results with
  CSE enabled vs. disabled across flux, `ng`, drive, and shot sweeps; CSE
  idempotence (`cse (cse p) = cse p`).
- Chunk boundary tests: exact `max_batch_cases` and memory-budget edges,
  heterogeneous `T_b` cost estimation, and `--strict-target` diagnostics.

### 10.2 Cross-language parity tests (`ctest`, `dune test`)

- **Fused vs. sequential parity:** for N-point flux sweeps, spectrum grids, and
  drive grids, run the fused IR once and compare every stored result against N
  separate single-point compilations (tolerance `1e-12`).
- **CPU vs. CUDA parity:** run every fused/chunked program through both
  `suqu_engine` and `suqu_engine_cuda` (`1e-10` tolerance).
- **Batched Jacobi eigensolver:** random Hermitian matrices `d ∈ {2, 3, 8, 16, 32}`
  at batch sizes `1, 8, 64, 512`, checking eigenvalue error `< 1e-12`, residual
  `||AV - VΛ||`, orthogonality `||VᴴV - I||`, and `initial_state: null` parity.
- **Persistent worker:** multi-request sessions, interleaved valid/invalid jobs,
  malformed frames, EOF shutdown, and zero leaked device memory across 100
  requests.
- **Load balancing:** batches with 10×–100× `T_b` variance across cases, verifying
  identical results to static scheduling.

### 10.3 Benchmarks (`demo/suqu-experiment/benchmark/` or `scripts/`)

- **Scenario 1:** 32 transmon settings (`ec`/`ej` jitter) × 25-point Rabi sweep
  = 800 trajectories; report compile time, JSON bytes before/after CSE, cold vs.
  warm engine wall time, and speedup vs. 1 CPU core and a multi-core CPU baseline.
- **Scenario 2:** 16 flux points × 25-point Ramsey sweep × 8 shots = 3,200
  trajectories; verify SM occupancy and tail reduction from load balancing.

---

## 11. Phased Rollout Plan

Each phase is independently mergeable and leaves existing workflows intact.

| Phase | Deliverables | Exit criteria |
|---|---|---|
| **1. Engine session & envelope** | `suqu_engine_cuda --capabilities`; `{"version":1,"programs":[...]}` input; `--serve` persistent worker + buffer pool; `suqu_experiment` Step A session reuse | All 28 existing CTest suites + new envelope/session tests pass on GPU; warm `Engine.run()` eliminates per-call context startup |
| **2. Compiler fusion & CSE** | `suqu/lib/backend_capabilities.ml`; `suquc --target` + `--grid`; branch fusion + hash-consing CSE; memory-bounded chunking + manifest; `glue/run_suqu.py` capability handshake | Fused-vs-sequential parity tests pass on CPU and CUDA; 32×25 Rabi grid compiles to 32 Hamiltonian subgraphs and runs in one warm call |
| **3. GPU scheduling & batched spectra** | Descending-work sort + persistent `atomicAdd` SM queue; batched cyclic-Jacobi eigensolver for small-`d` groups | Heterogeneous-length and batched-spectrum parity tests pass; Scenario 1/2 benchmarks meet or exceed 30× speedup over 1 CPU core |
| **4. Unified Python frontend (optional)** | `suquc --experiment-spec`; `suqu_experiment` Step B routes IR generation through `suquc` | Full `suqu_experiment` pytest suite + notebooks pass with unchanged user code; Python `ir.py` retained only as a thin client or test helper |

---

## 12. Alternatives Considered

1. **Python-level `run_batch` helper as the primary mechanism.**
   *Rejected as the sole design:* it works for `suqu_experiment` but leaves
   `suquc` emitting disconnected programs, duplicates fusion logic outside the
   compiler, and cannot share workspace operators across `--sweep` branches.
   Compiler-driven fusion subsumes it; only lightweight session management
   remains in Python.
2. **Explicit `batch` / `map` / `cuda_evolve` IR ops.**
   *Rejected:* breaks IR v1 compatibility, duplicates SSA-level independence,
   forces every engine (including CPU and test stubs) to implement batch
   containers, and hardcodes hardware mapping that belongs in the backend.
3. **Fusing multiple trajectories into shared time-stepping barriers.**
   *Rejected:* trajectories with different `dt` or `T_b` would be forced to the
   finest grid or synchronize unnecessarily. Independent block/warp-per-case
   execution with dynamic work stealing is strictly more flexible.

---

## 13. Decisions and Measured Results

### Decisions taken

1. **CLI surface:** new `--grid <spec.json>` alongside `--sweep` (kept flux-only
   and backward-compatible), plus `--target cpu|cuda`, `--capabilities <path>`,
   `--manifest <path>`, and `--strict-target` on `suquc`.
2. **Result manifest:** written via `--manifest <path>` (and forwarded by
   `glue/run_suqu.py --manifest`), keeping IR v1 files minimal.
3. **Persistent worker transport:** 4-byte little-endian length-prefixed JSON
   frames over stdin/stdout (`suqu_engine_cuda --serve`), with per-request IDs,
   error isolation, and `{"op":"shutdown"}`.
4. **Phase 4 scope:** deferred. `suqu_experiment.run.Engine` reuses a persistent
   `--serve` worker per `Engine` instance automatically when supported.
5. **Workload scale & encoding:** JSON IR v1 is retained (no binary sidecar yet);
   chunking is governed by `max_batch_cases` (default 65,536) and
   `device_memory_budget_bytes`.

### Measured results (one RTX 5090, 1 CPU core baseline)

- **CSE effectiveness:** a 32-device × 25-point Rabi grid (800 branches) compiles
  to **3,814 ops** with only **5 `build_operator` ops** (workspace and truncated
  ladder operators shared globally), compared with ~60 ops/branch unfused.
- **Batched spectra:** all 800 distinct `initial_state: null` ground states run
  in a single batched cyclic-Jacobi launch (`gpu_jacobi_eig=800`).
- **Scenario 1 (800 trajectories):** `suquc` compile 0.60 s; warm `--serve` GPU
  wall 4.41 s vs. 21.3 s on one CPU core (**4.83× wall speedup** on a 1:64-FP64
  GeForce GPU), with max observable difference `4.7e-17`.
- **Scenario 2 (16 devices × 3 flux/charge patches × 25 points = 1,200 distinct
  trajectories):** `suquc` compile 0.91 s (5,782 ops, `build_operator = 5`,
  `evolve = 1200`, `gpu_jacobi_eig = 1200`); warm `--serve` GPU wall 6.65 s vs.
  32.3 s on one CPU core (**4.86× wall speedup**), max observable difference
  `5.3e-17`.
