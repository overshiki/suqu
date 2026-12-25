# Parallel execution design: multithreaded CPU backend and multi-GPU CUDA backend

> Status (2026-12-25, `multithreads` branch): steps 1 (CPU thread pool,
> `SUQU_CPU_THREADS`) and 3 (in-engine multi-GPU, `SUQU_CUDA_DEVICES` /
> `SUQU_CUDA_DEVICE_COUNT`) are implemented, with determinism CTests
> (`cpu_threads_determinism`, `cuda_multi_device_determinism`). Step 2
> (process sharding) was superseded by step 3 and step 4 (large single-op
> threading) remains unimplemented.

This document is the design contract for engine-side parallelism on the
`multithreads` branch. It covers two independent workstreams:

1. **Multithreaded / multiprocess execution in the C++ CPU engine**
   (`suqu_engine`, `cpp/src/engine.cpp`).
2. **Multi-GPU execution in the CUDA engine** (`suqu_engine_cuda`,
   `cpp/cuda/`).

It does not cover compiler-side parallelism (`suquc --grid`, CSE fusion,
chunking), which is documented in `docs/parallel-compilation.md`. The two
compose: the compiler already fuses independent sweep branches into one IR
program with many independent cases, and this document defines how the engines
execute those cases in parallel.

## 1. Current state and motivation

Measured facts on the development machine (Xeon Gold 6530, 128 cores, 8×
RTX 5090):

- The CPU engine executes the operation list strictly sequentially in one
  thread (`execute_program`, `cpp/src/engine.cpp:1157`); Eigen is built
  without OpenMP and no threaded BLAS is linked.
- The CUDA engine drives one GPU, selected once by `SUQU_CUDA_DEVICE` /
  `CUDA_VISIBLE_DEVICES` (`ensure_backend`,
  `cpp/cuda/engine_cuda.cpp:963`). Its batch launcher already sorts cases by
  descending trajectory length (`descending_work_order`, `cpp/cuda/kernels.cu`)
  and load-balances them on that device.
- All recorded CPU benchmarks are 1-thread numbers. Sweep-shaped workloads
  dominate the runtime profile: the Zuchongzhi Fig. 2 panel-(b) e-RST sweep is
  536 s for 196 sequential engine calls (`benchmark/results/
  fig2-panel-b-gpu-batch-2026-12-25/`), and the 512-trajectory Rabi sweep is
  14 s on one thread.
- A compiled IR program is a dataflow DAG. `evolve`, `gate_fidelity` and
  `diagonalize` cases depend only on earlier *static* operations, and are
  independent of each other. `suquc --grid` CSE-fusion places hundreds to
  thousands of such cases into one program. That is an embarrassingly parallel
  batch sitting behind a sequential loop.

Conclusion: both engines leave large, safe parallelism unclaimed — case-level
parallelism on the CPU (up to ~128×) and device-level parallelism on the CUDA
side (up to 8×).

## 2. Normative rules

These rules define correctness for the whole design:

1. **No IR v1 change.** All parallelism is an execution strategy inside the
   engines. The compiler, the IR schema, and the Python layer do not change.
2. **Determinism is preserved bitwise.** Every case is integrated independently
   with the identical per-case arithmetic as today (same integrator, same step
   counts, same operation order inside a case). Parallel execution must not
   change any numeric result: on the CPU, results must be bit-identical between
   1 and N threads; on the GPU, bit-identical between 1 and G devices.
3. **Opt-in with safe defaults.** Single-threaded / single-device behavior
   remains the default. Thread or device counts are selected by environment
   variables, validated, and clamped; `1` must reproduce today's behavior
   exactly.
4. **One owner per case.** A case is executed wholly by one worker (one CPU
   thread, one GPU device). No case is ever split across workers. This is what
   makes rule 2 achievable.
5. **Static/dataflow operations stay sequential** on the CPU engine and stay
   on the host in the CUDA engine. Only case-shaped operations
   (`evolve`, `gate_fidelity`, batched `diagonalize`) are parallelized.
6. **Results are reassembled in slot order.** Output JSON layout, result
   labels and store semantics are unchanged; parallelism never reorders
   results.
7. **The `--serve` worker mode and `--capabilities` report the parallelism
   configuration**, so callers can see and control it.
8. **No nested threading.** Pool workers must not spawn their own threads
   (Eigen/OpenMP/BLAS nested parallelism is disabled inside workers) to avoid
   oversubscription and nondeterministic scheduling.

## 3. CPU backend: multithreaded case execution

### 3.1 Design: thread pool + parallel case groups

The design mirrors the CUDA engine's existing group machinery, applied to the
sequential CPU loop:

1. **Parse and plan sequentially.** The operation array is parsed once, in
   order, by a single thread. Static operations (`literal_matrix`,
   `build_operator`, `matmul`, `add`, `scale`, `truncate`, `eigenvalues`,
   `eigenvectors`, `adjoint`, `band`, `apply_matrix`, `diagonalize_operand`
   with ready operands, ...) execute inline as today, filling `values[]`.
2. **Accumulate case-shaped operations into keyed groups.** Consecutive
   eligible `evolve` ops are collected into groups keyed by case shape
   (dimension, drive count, collapse count — the same notion of "key" the CUDA
   backend uses to flush its pending queue). `gate_fidelity` and
   `diagonalize` form their own groups. When a data dependency arrives (an op
   reading a not-yet-complete case slot), the current groups are flushed
   before continuing, exactly like the CUDA `flush_all` boundary.
3. **Flush each group with a parallel-for over cases.** A fixed thread pool
   (`std::thread` workers + a queue, no OpenMP required) runs one case per
   worker up to `SUQU_CPU_THREADS`. Each case reads its own operand matrices
   from `values[]` (read-only during the flush) and writes only its own result
   slot. `values[]` slots are pre-sized, and each worker publishes exactly one
   slot, so there are no data races and no locks on the hot path.
4. **Ordered fan-in.** The flush waits for all group cases, then the
   sequential loop continues. Output assembly (`store_result` envelopes) is
   unchanged.

### 3.2 Why this is safe

- **Thread safety:** each case operates on distinct Eigen objects. Eigen is
  thread-safe when no two threads share matrix objects, which rule 1 of the
  flush guarantees. The JSON value pool is read-only during a flush.
- **Determinism:** a case's arithmetic does not depend on scheduling (rule 2
  of §2): same inputs, same code, same order of operations inside the case.
  The only shared mutable state outside case slots is `values[]` slot
  assignment, which is decided before the flush starts.
- **Memory:** peak memory is roughly the sequential peak plus one working set
  per thread (case state ~ O(d²) each). For d ≤ 64 density cases this is a few
  MB per thread.

### 3.3 Configuration

- `SUQU_CPU_THREADS` (default `1`): worker thread count. `1` reproduces
  today's sequential engine bit-for-bit. Values are clamped to
  `[1, hardware_concurrency]`.
- The pool is created lazily once per process and reused across envelope
  programs and `--serve` requests.

### 3.4 What is deliberately not parallelized

- **Intra-case integration.** The RK4 chain inside one case is sequential.
  For the dominant small-matrix workloads (d ≤ 64) one case is latency-bound,
  and splitting it would add synchronization overhead without gain. This is a
  non-goal (see §8).
- **Static ops** (matmul, kronecker, eigenbasis transforms) stay sequential,
  except for the large-op path below.

### 3.5 Secondary path: large single operations

For large one-off operations, enable library-level threading with thresholds:

- Build Eigen with OpenMP (`-fopenmp`, do **not** define
  `EIGEN_DONT_PARALLELIZE`) or link a threaded LAPACK (OpenBLAS/MKL) so that
  large GEMMs and `SelfAdjointEigenSolver` (`diagonalize` at d ≥ a few
  hundred) use internal threads. Gate this behind `SUQU_CPU_LARGE_OP_THREADS`
  (default `1`) and document that only the *large* path may exceed one thread
  during a flush of small cases, so rule 8 of §2 holds by construction.
- Payoff profile: big-spectrum and large dense static workloads (d ≥ 300);
  irrelevant to small-d sweeps. This is an optimization, not a dependency
  change — Eigen remains the only matrix library.

### 3.6 Multiprocess execution (no engine change)

Independent of the thread pool, envelope programs can be sharded across N
`suqu_engine` processes today. This remains useful as a stopgap and for
machines where a thread pool is undesirable:

- Pros: zero code, process isolation, per-process memory caps.
- Cons: each process re-parses the IR and re-executes shared static
  subgraphs (CSE'd Hamiltonian/eigenbasis work is duplicated), plus per-process
  startup (~1.5 ms) and IPC.
- Convention: shard by contiguous envelope ranges; static-op duplication is
  accepted for evolve-dominated sweeps.

The benchmark and glue drivers may grow a `--shards N` helper that splits an
envelope and fans out processes; that is a driver feature, not an engine
feature.

### 3.7 Expected gains

Case-level work is small-matrix and latency-bound per core, so scaling is
near-linear until memory bandwidth:

| Workload (1 thread today) | ~64 threads (est.) |
|---|---:|
| Fig. 2 panel b, 196 reset cases (536 s) | ~10–20 s |
| `rabi_scaling` B=512 (14.0 s) | ~0.3–0.5 s |
| `lindblad_t1` 64 points (14.8 s) | ~0.5–1 s |
| `device_ensemble` B=512 (14.0 s) | ~0.3–0.5 s |

CTest suites, fixture regeneration (`dune build @fixtures`) and
`audit_fixtures.py` runs shrink by the same factor.

## 4. CUDA backend: multi-GPU execution

### 4.1 Level 1 — process sharding (works today)

N `suqu_engine_cuda` processes, one per device via `CUDA_VISIBLE_DEVICES`,
each consuming a slice of an envelope. Identical tradeoffs to §3.6. This is
the immediate multi-GPU answer and needs no engine change.

### 4.2 Level 2 — in-engine device sharding

**Unit of sharding.** The existing batch launcher already receives a sorted
case group: `launch_ket_batch` / `launch_density_batch` reorder cases by
descending trajectory length before packing. The multi-GPU driver shards that
sorted group across G devices **round-robin** (case i → device i mod G). With
the length sort, round-robin is an LPT (longest-processing-time) schedule, so
per-device makespans balance to within one case. No work stealing, no dynamic
rebalancing in the first version.

**Execution.**

1. `ensure_backend` becomes `ensure_backends(count)`: select G devices
   (default 1; `SUQU_CUDA_DEVICES="0,1,2,3"` or `SUQU_CUDA_DEVICE_COUNT`).
2. One host worker thread per device. Each worker owns its CUDA context (the
   `DeviceBuffer` pool is already `thread_local`, so per-device buffers stay
   isolated) and calls the **existing unmodified single-device launcher** on
   its shard.
3. The driver thread joins all workers, then gathers per-shard outputs and
   reassembles them into the original slot order of the group.
4. Small groups (fewer cases than a per-device minimum, or tiny cases) may run
   on device 0 only; the threshold is a tuning constant.

**Determinism.** Kernels use atomics only for work-queue scheduling, never for
numerics, and each case runs entirely on one device — so results are
bit-identical to single-device execution (rule 2 of §2) as long as all devices
share the same compute capability and kernel code, which is the supported
configuration.

**Memory.** Each device keeps its own buffer pool (512 MB cap per device), so
aggregate batch memory grows with G. Cases that individually exceed one
device's limits keep the existing soft fallbacks (CPU offload for oversize
Lindblad, `--max-batch` caps).

### 4.3 Capabilities and compiler interaction

- `--capabilities` reports `device_count: G` and the per-device memory budget,
  in addition to today's single-device fields.
- Optionally, `grid_compiler.ml` chunking may treat the budget as aggregate
  (G × per-device bytes) when `device_count > 1`, letting `--grid` emit larger
  chunks. This is a refinement, not a requirement; the engine shards whatever
  it receives.
- `--stats` reports per-device case counts and kernel times.

### 4.4 Expected gains

Batch-dominated sweeps scale ~G× until the per-case latency floor:

| Workload (1 GPU today) | 8 GPUs (est.) |
|---|---:|
| Fig. 2 panel b, 196 cases (55.9 s batched) | ~8–10 s |
| Fig. 2 full panel, 1722 points (~491 s extrapolated) | ~70 s |
| `rabi_scaling` B=512 (1.05 s) | ~0.2–0.3 s (launch-bound) |

For small B the launch/host overhead dominates and multi-GPU adds nothing;
the driver should not shard groups below the minimum size.

## 5. Interaction with existing features

- **`--grid` / envelopes:** unchanged. Envelope sub-programs already share one
  pending queue in the CUDA engine (`cpp/cuda/engine_cuda.cpp:1015`), so
  cross-program batching — and therefore cross-program device sharding —
  works without new plumbing. The CPU engine gains the same shared-queue
  treatment when it gets its group flush.
- **`--serve` worker mode:** the thread pool and device set are process-wide,
  created lazily and reused across requests; a request is processed as today
  with the pool simply active. Error isolation per request is unchanged.
- **Benchmarks:** `scripts/benchmark_backends.py` gains CPU-threads and
  multi-GPU modes; results are recorded under
  `demo/suqu-experiment/benchmark/results/` with the accuracy gate (cross-
  backend max diff) unchanged.
- **Structured Lindblad fast path, carrier/frame lowering, QCIS/AshN
  lowerings:** all untouched — they shape individual cases, and cases remain
  the parallel unit.

## 6. Validation and fixtures

Every layer keeps the existing numerical contract:

1. **Bitwise determinism tests** (new CTest entries):
   - CPU: run a fused sweep program with `SUQU_CPU_THREADS=1` and `=8`;
     outputs must be byte-identical.
   - GPU: run an envelope on 1 device and on G devices; outputs must be
     byte-identical.
2. **Existing parity suites unchanged and still green:** all current CPU and
   CUDA CTest suites (including `qcis_validation`, `ashn_lowering_validation`,
   `carrier_validation`, and the structured-Lindblad suite) must pass with the
   pool enabled, since they assert CPU/GPU agreement.
3. **Performance regression records:** before/after numbers for the Fig. 2
   panel-(b) sweep and the `backends-full` suite, committed under
   `demo/suqu-experiment/benchmark/results/`.
4. **No new fixture provenance:** determinism tests compare engine outputs
   against each other, not against new golden references, so no exporter or
   audit changes are needed.

## 7. Implementation sequence

1. **CPU thread pool for case groups** (§3.1–§3.3): pool, keyed group
   accumulation in `execute_program`, parallel flush, `SUQU_CPU_THREADS`,
   determinism CTest. This is the largest single win and reuses the CUDA
   engine's proven grouping concept.
2. **CUDA process-sharding helper** in the benchmark/glue drivers (§4.1):
   immediate multi-GPU and multi-CPU usage without engine surgery.
3. **In-engine multi-GPU shard** (§4.2): multi-select devices, per-device
   worker threads, LPT shard of the sorted group, ordered fan-in,
   `--capabilities`/`--stats` updates, determinism CTest.
4. **Large single-op threading** (§3.5): Eigen OpenMP / threaded LAPACK with
   thresholds, only if large-spectrum workloads justify it.

Each step lands with its tests and docs; steps 1 and 3 are independent and
either can land first.

## 8. Non-goals and risks

Non-goals for this design:

- **Intra-case parallel integration** (splitting one RK4 trajectory across
  threads). The dependency chain is tight and the matrices are small; the
  batch level already provides the parallelism that matters.
- **Work stealing / dynamic load balancing** beyond the LPT shard; the sorted
  round-robin is within one case of optimal for homogeneous devices.
- **Heterogeneous GPU fleets** (mixed compute capabilities): sharding assumes
  identical devices, which holds bitwise determinism.
- **Changing the IR, the compiler, or the Python API.**
- **Distributed execution across machines.**

Risks and mitigations:

- *Memory-bandwidth saturation* on the CPU pool beyond ~32–64 threads:
  expected; `SUQU_CPU_THREADS` exposes the knob and benchmarks pick the
  practical plateau.
- *Oversubscription* from nested Eigen/BLAS threads inside pool workers:
  prevented by rule 8 of §2 (build-time flags or env pinning in workers).
- *Device memory pressure* with G devices and large batches: per-device pools
  are independent and the existing soft fallbacks apply per device.
- *Result reordering bugs* in fan-in: mitigated by reassembling in original
  slot order and by the byte-identical determinism tests.
