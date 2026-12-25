# Supported models, conventions, and differences from `pysuqu`

This document records what Suqu implements, the numerical conventions it uses,
its practical limits, and the deliberate differences from the Python reference
project [`pysuqu`](https://github.com/znb888/pysuqu).

## Supported models

| Area | Implemented | Notes |
|---|---|---|
| Circuit conversion | \(S\)-matrix, Maxwell matrices, \(E_C, E_L, E_J^{(0)}\), flux/ratio projection | grounded and floating structures, mixed-node circuits |
| Josephson energy | \(E_J(\Phi,r)=E_{J0}\lvert\cos\pi\Phi\rvert\sqrt{1+((r-1)\tan\pi\Phi/(r+1))^2}\) | NumPy-like scalar/vector/matrix broadcasting |
| Eigen-basis Hamiltonian | harmonic + \(\phi^4/\phi^6/\phi^8\), charge offsets, capac/induc/Josephson pair terms | `nlevel+8` workspace, explicit truncation |
| Transmon spectrum | absolute/relative levels, \(f_{01}\), anharmonicity, eigenstates | single mode, `trunc_ener_level ≥ 3` |
| Multi-qubit | F-G-F coupler Hamiltonian, mode \(f_{01}\)s, `qc_g`, `qq_g`, `qq_geff` | three modes; subsystem 0 leftmost |
| Parameterized rebuild | \(E_C,E_L,E_{J0},E_J\), Hamiltonian from patches; flux sweeps | uncached, transactional |
| Dynamics | closed-system Schrödinger `evolve` (sampled drives) | RK4, ket renormalized |
| Gates | process/average fidelity, unitarity error, leakage | single mode, `--gate` |
| Open systems | Lindblad `dρ/dt = −i[H,ρ] + Σ(LρL† − ½{L†L,ρ})` | density matrices returned |
| Dephasing | 1/f+white & white PSDs, Ramsey/echo/CPMG filters, dephase integral, \(T_\phi\) | |
| Noise rates | Z white-noise \(T_{\phi1}\), XY inductive/capacitive \(T_1\), R readout \(T_\phi\) | rate formulas only |
| Readout coupling | grounded and floating \(g\) | \(C_\text{eff}\) conventions per structure |

Not implemented: pysuqu's bias-current computation, PSD *fitting*
(`electronics.py`), auto-derived sensitivities, plotting/reporting, the
`PulseEvent`/`ChannelSchedule` scheduling layer, and charge-basis (non-Eigen)
Hamiltonians.

## Units and numerical conventions

- **Energies are in `2π·GHz`** (angular-frequency coefficients divided by `1e9`),
  the pysuqu convention. Frequencies in GHz: `ΔE / (2π)`; anharmonicity:
  `(E₂−E₀)/(2π) − 2·f₀₁`.
- **Time** is nanoseconds in `evolve`/drive specifications; a `2π·GHz`
  Hamiltonian produces dimensionless phase over nanoseconds.
- **Operators:** number = \(a^\dagger a\); charge = \(-i(a-a^\dagger)/2\);
  phase = \(a+a^\dagger\). `build_operator.number` is occupation, not charge.
- **Tensor order:** subsystem 0 is the leftmost/slowest factor; the last mode is
  fastest (matching NumPy/QuTiP left-to-right Kronecker convention).
- **Eigen-Hamiltonian scales:** `harmonic = sqrt(8·Ec·(El+Ej))`,
  `n_s = ((El+Ej)/(2·Ec))^0.25`, `φ_s = sqrt(4·Ec/harmonic)`; the workspace is
  `nlevel+8` per mode, truncated explicitly to `nlevel` afterward.
- **Pair charging:** `(n_s,i·n_i − n_g,i·I)(n_s,j·n_j − n_g,j·I)` with
  coefficient `4·(Ec_ij + Ec_ji)` (the symmetric \(E_C\) sum).
- **Complex values:** real JSON numbers are canonical for zero imaginary part;
  non-real scalars use `{"re":…,"im":…}`.
- **Eigensystems:** eigenvalues sorted ascending; eigenvectors have unit norm;
  phases are not part of the golden contract (compare projectors or align phase).

## Not implemented, and not planned: stochastic master equations

**Suqu does not implement stochastic master equations or quantum trajectories,
and there is no plan to.** This is a deliberate scope decision, not an
oversight, for three independent reasons:

1. **Suqu's own measurement model is already an ensemble average.** Suqu's
   readout is the ensemble diagonal
   `rho -> diag(confusion^T |diag(rho)|)` — an approximation of collapse rather
   than a recorded trajectory. Adding SME would be a new capability, not a
   refinement of what Suqu models.
2. **It would need a new engine feature.** The engine evolves Lindblad `rho(t)`
   and has no notion of a measurement record or of conditional dynamics, so SME
   would require per-trajectory or batched-`rho` support in C++, not just more
   IR operations.
3. **The measured cost is prohibitive.** Real QuTiP 5.3.1 `smesolve`
   (heterodyne, seeded) took **47 s for 2 trajectories x 201 time points at
   dimension 24**. A readout acquisition needs `readout_shots_per_state = 5000`
   for three prepared states, i.e. one trajectory per shot -> **~20 hours per
   acquisition**, against the controller's 24-step episode budget. That is
   roughly 10^6x too slow for RL training even with a Cython-optimised solver.

The rate-based and ensemble-diagonal alternatives are what Suqu implements:
Lindblad `evolve` for `rho(t)` with collapse operators, and the IQ readout data
model described in `demo/suqu-experiment/README.md`, whose confusion is either
derived from the IQ geometry (`ReadoutModel.from_geometry`) or configured
outright (`from_components`, `from_diagonals`).

## Dimension limits

The engine keeps operator arithmetic **sparse** (banded phase/charge/number
operators, sparse powers) and stores/eigensolves **dense** matrices. The limit
is the **truncated** dimension `prod(nlevel)` (bounds the dense O(d³)
eigensolver and the dense truncated-Hamiltonian memory `16·d²` bytes); the
workspace `prod(nlevel+8)` is not a limit for operator arithmetic. See
`docs/ir-schema.md` §9 for the practical table (≤18 fully supported; ~1000
eigensolver-feasible; beyond ~8000 impractical with the dense solver).

## CUDA backend (`suqu_engine_cuda`)

`./scripts/build_cuda.sh` builds `suqu_engine_cuda`, a drop-in backend that
executes the same IR v1 JSON and emits the same result JSON. There is no IR
change and no GPU-specific operation. Execution is hybrid:

- **On GPU (FP64 / `complex<double>`):**
  - `evolve` (closed system): a register-resident warp-per-case RK4 kernel for
    `d ≤ 16` with `K ≤ 2` drive operators, and a shared-memory block-per-case
    kernel for other `d ≤ 512` (or `K > 2`).
  - `evolve` (Lindblad): a register warp-shuffle kernel (`d ≤ 4`) and a
    shared-memory block-per-case RK4 kernel (`d ≤ 64`). `parse_evolve` analyzes
    operator structure once at load time: when `H(t)` is diagonal at a stage
    (e.g. eigenbasis `H0` with zero or diagonal drive coefficients), `-i[H,ρ]`
    is evaluated elementwise as `-i(λ_r − λ_c)ρ_{rc}` with no GEMMs; collapse
    operators with a single nonzero entry (`T1` lowering) or diagonal
    (`T2` dephasing) use `O(d)` / `O(d²)` elementwise updates instead of four
    dense GEMMs. Stages with an active dense drive or a dense `L_k`
    automatically fall back to dense GEMMs for just that term.
  - `gate_fidelity`: propagates both basis kets on GPU (`d ≤ 512`); the 2×2
    projection, SVD, and fidelity metrics run on CPU.
  - `diagonalize` / `diagonalize_operand`: cuSOLVER `cusolverDnZheevd` for
    `d ≥ 1536` (measured CPU/GPU crossover on RTX 5090 vs AVX-512 Xeon; CPU
    Eigen is faster below that once cuSOLVER startup is included).
- **On CPU:** JSON parsing and IR validation, sparse `nlevel+8` workspace
  assembly (`build_operator`, sparse `matmul`/`add`/`scale`/`kronecker_product`),
  `truncate`, small eigensolves (`d < 1536`), `expectation`, `analyze_spectrum`,
  `coupling_metrics`, and result serialization.
- **Automatic sweep and grid batching:** independent `evolve` operations in one
  program or `{"version":1,"programs":[...]}` envelope are grouped by
  `(d, K, C, lindblad)` and executed on a persistent `atomicAdd` work queue
  sorted by descending trajectory length, supporting heterogeneous `time_points`
  per case. `suquc --grid` fuses device × patch × sweep × shot branches with
  common subexpression elimination and chunks against `suqu_engine_cuda
  --capabilities` (see `docs/parallel-compilation.md`). Small Hermitian
  eigensolves (`d ≤ 32`, batch ≥ 8), including deferred `initial_state: null`
  ground states, run in a batched cyclic-Jacobi kernel. A `--serve` worker mode
  reuses one CUDA context across requests (used automatically by
  `suqu_experiment`). RK4 drive interpolation uses the current output interval's
  sample segment directly, so the 200-substep inner loop performs no binary
  searches or sample loads.
- **Precision:** all GPU kernels use double precision to preserve fixture
  parity (measured population/density differences vs CPU are ~1e-15). Consumer
  GeForce GPUs have only 2 FP64 lanes per SM (1:64 FP64:FP32), so one-warp-per-SM
  scheduling matters; compute-bound FP64 eigensolvers gain more on datacenter
  GPUs.

Measured on one RTX 5090 (`suqu_experiment`, single CPU core baseline):

| Workload | CPU wall | CUDA wall | Speedup | Max population diff |
|---|---|---|---|---|
| `Rabi` (3 levels, 25 points) | 0.83 s | 0.55 s | 1.51× | 3.3e-15 |
| `Ramsey` (3 levels, 41 delays) | 3.29 s | 1.30 s | 2.53× | 5.4e-15 |
| `T1` Lindblad (3 levels, 17 delays) | 8.31 s | 2.85 s | 2.91× | 1.0e-15 |
| `Rabi` (8 levels, 50 points) | 8.89 s | 0.96 s | 9.26× | 3.9e-15 |
| `Rabi` (12 levels, 50 points) | 18.75 s | 1.64 s | 11.41× | 3.2e-15 |
| Hermitian `diagonalize` (`d = 2048`) | 32.4 s | 12.1 s | 2.68× | < 1e-10 (evals) |

Each `suqu_engine_cuda` process pays a one-time ~0.4–0.5 s CUDA/cuSOLVER context
startup on its first device allocation; `--stats` reports `gpu_kernel_time_s`
including that first-call setup.

### Structured Lindblad fast path (measured on RTX 5090)

For open-system runs with diagonal `H(t)` and single-entry (`T1`) or diagonal
(`T2`) collapse operators (16 delays per sweep, `t1_ns = 2000`, `t2_ns = 1500`),
eliminating dense GEMMs gives:

| Workload | CPU wall | Dense-GPU kernel (before) | Structured-GPU kernel (after) | Kernel speedup | Structured GPU wall | GPU wall vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| `d = 3` `T1` | 2.79 s | 0.89 s | 0.23 s | **3.9×** | 0.87 s | **3.2×** |
| `d = 3` `Ramsey` (`T1+T2`) | 11.66 s | 3.68 s | 0.96 s | **3.8×** | 1.68 s | **7.0×** |
| `d = 8` `T1` | 26.39 s | 21.78 s | 0.83 s | **26.2×** | 1.52 s | **17.3×** |
| `d = 8` `Ramsey` (`T1+T2`) | 112.03 s | 89.41 s | 3.74 s | **23.9×** | 5.19 s | **21.6×** |
| `d = 16` `T1` | 158.46 s | — | 1.28 s | — | 2.12 s | **74.6×** |

Max density-matrix difference vs. CPU is `≤ 3e-15` across all cases.

Runtime controls: `CUDA_VISIBLE_DEVICES` / `SUQU_CUDA_DEVICE` (default `0`),
`SUQU_CUDA_DEVICES` (comma-separated multi-GPU list; alternatively
`SUQU_CUDA_DEVICE_COUNT` contiguous devices), `SUQU_CUDA_EIG_MIN_DIM` (default
`1536`), `SUQU_CUDA_EVOLVE_MIN_DIM` (default `1`), `SUQU_CUDA_MAX_KET_DIM`
(default `512`), and `--backend=cuda|cpu` / `--stats` CLI flags. Dimensions
above the GPU limits fall back to the CPU engine automatically. The CPU engine
runs independent `evolve`/`gate_fidelity` cases as one parallel group when
`SUQU_CPU_THREADS` (default `1`) is greater than one, with byte-identical
results (see `docs/parallel-execution-design.md`).

## QCIS v1 layer and non-goals

QCIS support is an **OCaml compile-time layer over the existing IR v1**:
`suquc --qcis --calibration` lowers the accepted QCIS v1 text into ordinary
IR operations (`Eigenvectors`, `DiagonalizeOperand`, `KroneckerProduct`,
`ApplyMatrix`, `Evolve`, `Band`, `Expectation`, `StoreResult`), and the
numerical engine is unchanged — no new instruction kind or IR version is
introduced. See [docs/qcis.md](qcis.md) for the accepted subset and schema.

The following are deliberate non-goals of v1 (rather than bugs):

- **Mid-circuit measurement and classical feedforward.** `M` (and its exact
  alias `MEASURE`) is terminal only (at most one measurement block, no
  instructions after it), so reset after a terminal measurement is not
  expressible. Measurement outcomes do not condition later operations.
  Classical control and feedforward opcodes `SET`/`CMT` remain explicit
  rejections (`unsupported QCIS instruction ... (not implemented in the QCIS
  v1 subset)`).
- **Reset scope.** `LRU Qnn`, `RST Qnn`, and `ERST Qnn` are accepted in
  reset-only programs (resets, virtual-Z, `I`, barriers, and one terminal `M`
  over the reset qubits), lowered to one Lindblad `Evolve` on the ordered
  qutrit⊗resonator product space of up to four reset qubits (product
  dimension ≤ 256) using each qubit's explicitly calibrated resonator
  truncation and the default RWA sideband model; optional per-qubit
  `flux_modulation` metadata selects the full time-dependent
  `Ej(Phi(t))` transmon-resonator model without changing that default.
  Coupler reset, overlapping resets, reset interleaved with ordinary gates or
  rotations, and lab-frame reset programs remain non-goals. Reset metadata
  (`resonator`, `lru`, `rst`, optional `flux_modulation`) is explicit user
  calibration, never chip-specific defaults; the models are validated against
  independent NumPy/SciPy Lindblad fixtures in
  `tests/fixtures/p136_reset_physics.json`,
  `tests/fixtures/p137_multimode_reset.json`,
  `tests/fixtures/p138_flux_modulated_reset.json`, and
  `tests/fixtures/p141_erst.json`.
- **Custom arbitrary-angle rotations beyond the fixed set.** Fixed-amplitude
  `X`, `Y`, `X2P`, `X2M`, `Y2P`, `Y2M` gates, `XY`/`XY2P`/`XY2M Qnn <azimuth>`
  forms, zero-duration virtual-Z gates `Z`, `S`, `SD`, `T`, `TD`,
  `RZ Qnn <angle>`, and synthesized `H`, `RX Qnn <angle>`, `RY Qnn <angle>`,
  `RXY Qnn <azimuth> <angle>` instructions are accepted; other arbitrary
  single-qubit rotation opcodes remain non-goals.
- **Readout (`R`) calibration.** The optional `readout` descriptor is parsed
  and validated metadata only; the textual `R` readout opcode and readout-pulse
  simulation are not implemented and `R` is an explicit rejection.
- **Deferred two-qubit/unitary opcodes.** `SWP`/`ISWP`/`SISWP`, `FSIM`, `CP`,
  `X12`/`X23`, and the pulse/control opcodes `AXY`/`DTN`/`PLS`/`PLSXY` are
  explicit rejections rather than silently ignored; only the documented
  single-qubit gates, virtual-Z, `CZ`, `CNOT`, idle, barrier, single-qubit
  `LRU`/`RST`/`ERST`, and terminal `M`/`MEASURE` are accepted in v1.
- **Dynamical-decoupling extensions** such as CPMG, XY, or XYYX sequences
  beyond writing the explicit `I`/`X`/`Y` lines in QCIS text.
- **General flux gates beyond the calibrated `CZ`/`CNOT`.** `CZ Gnnnn` and
  the `CNOT Qcontrol Qtarget` alias (unique calibrated coupler, lowered to
  `H`–`CZ`–`H`) require a calibration coupler entry and (for multi-qubit
  circuits) a positional circuit JSON; arbitrary flux waveforms or parametric
  two-qubit gates are not supported.
- **Engine/IR changes.** QCIS does not add frame-aware or QCIS-specific engine
  operations; rotating/lab lowering, virtual-Z phases, terminal measurement
  probabilities, and reset dynamics are realized by the existing IR v1
  operations (reset programs use the IR v1 Lindblad `Evolve` collapse
  fields).

## AshN compilation target and `suqu` namespace

The AshN path is deliberately separate from QCIS and uses its own instruction
set and calibration schema (`docs/ashn.md`); its scope boundaries are:

- AshN lowers calibrated effective pair models (`H = Δ(ZI+IZ)/2 +
  g(XX+YY)/2 + Ω1 XI/2 + Ω2 IX/2`, `[2,2]` levels) and synchronized local
  drive/exchange/detuning channels to existing IR v1 `Evolve`/`Expectation`
  operations; no IR schema or engine operation is added.
- AshN does **not** model leakage levels, multi-pair entangled wavefunctions,
  unequal-frequency pair synthesis, virtual-Z crossing a two-qubit B gate,
  readout-pulse simulation, or automatic calibration fitting; those cases are
  rejected or explicitly outside the effective model.
- The Python demo package exposes a common `suqu_experiment.suqu` namespace
  (`SUPPORTED_FORMATS`, `SUPPORTED_TARGETS`, `compile_program`, `run_program`,
  `AshnProgram`, `AbstractProgram`), while `run_qcis`/`QcisResult` stays
  backward compatible (new optional `format`/`target` fields and a `source`
  property).
- The 9- and 36-qubit AshN benchmark is pair-factorised (disjoint calibrated
  pairs/single block) and compares compilation plus simulation wall time with
  the QCIS path; it is not a dense `2^36` statevector benchmark.

## Known differences from `pysuqu`

1. **Dephasing integral: exact PSD vs log-spline.** pysuqu fits a `log_spline`
   to the sampled PSD and integrates that interpolant; Suqu integrates the
   *exact* PSD. For a 1/f+white spectrum this differs by ~2%. Suqu's value is
   the independent ground truth (validated against `quad` of the exact PSD).
2. **Reference provenance: SciPy/NumPy, not QuTiP.** Golden values are produced
   by independent NumPy/SciPy computations, not by real QuTiP, whose test stub
   pysuqu's own suite sometimes relies on. Every fixture declares a machine-
   checked `reference_class` (`scripts/audit_fixtures.py` rejects stub-derived
   and engine-circular values). Real-QuTiP values would be tagged
   `reference_class: real_qutip`; none are committed because QuTiP could not be
   installed in this environment.
3. **Uncached rebuilds.** pysuqu caches spectra/Hamiltonians; Suqu deliberately
   recomputes. pysuqu's own cache layer is a known error source, and caching is
   only worth adding against a measured need with cold/warm parity tests.
4. **Fixed-step RK4.** `evolve`/Lindblad use 200 RK4 sub-steps per output
   interval (no adaptive tolerance). This matches independent `solve_ivp`
   references to ~1e-8 on kets/populations and ~1e-10 on Lindblad density
   matrices, but is not a tolerance-controlled integrator.
5. **Rate models only.** The Z/XY/R decoherence and readout-coupling ports cover
   the numerical rate formulas, not pysuqu's bias-current/PSD-fit/plotting
   scaffolding.
6. **Reporting surface.** Suqu emits structured JSON; pysuqu returns rich Python
   result objects and matplotlib figures.
7. **`--drive`/`--gate` carrier and frame choice.** The drive spec now accepts
   `carrier_ghz` (cyclic GHz, default `0` = baseband), `phase` (radians,
   default `0`), and `frame` (`"lab"` default, or `"rotating"`). Omitting them
   preserves the legacy baseband program byte-for-byte.
   - **Lab frame** samples the real RF carrier
     `Re[z(t) * exp(i*(2*pi*f*t + phase))]` into `evolve.drive_samples` on the
     charge operator. It is exact for the sampled-table IR, but the compiler
     requires at least **20 samples per carrier period** and rejects a coarser
     `sample_dt`; at 4.93 GHz this is about 10.1 ps per point (1973 points for
     a 20 ns pulse). Lab is the ground truth and is cheap for single-qubit
     pulses (84 ms wall for a 20 ns Rabi), but becomes expensive when a dense
     Hilbert space is integrated at that grid: measured 7.3 s for a
     two-qubit D=36 4-ket unitary and 169 s for a dense D=243 4-ket 2 ns
     pulse (~28 min at 20 ns, ~35x the rotating frame; see
     `benchmark/results/carrier-frame-cost-2026-12-16/`).
   - **Rotating frame** emits the RWA eigenbasis program through the IR
     dataflow ops: static Hamiltonian `diag(E) - omega*K`, transformed drive
     operator projected to the nearest-level band, Hermitian quadrature pair
     with the `1/2` rotating-wave factor, and `phase` as the virtual-Z drive
     axis rotation (the compiler's quadrature mixing convention; see
     `docs/ir-schema.md`). It is an approximation: counter-rotating terms are
     dropped with relative error `O(Omega/omega)` (validated against exact
     lab-frame SciPy integration in `tests/fixtures/p87_carrier_validation.json`).
     It needs a positive `carrier_ghz`; `--gate` rejects DRAG quadrature in
     this frame because its drive series is real. The rotating frame is fast
     (~9.6x at D=36 and ~35x at dense D=243 in the recorded benchmark) and is
     the intended default for multi-qubit QCIS-style work, while lab remains
     the explicit exact/validation choice.
   - An ideal 2-level drive still gives fidelity 1.0 in the tests; the legacy
     baseband `--gate` `frame="rotating"` path is retained only as the
     historical `phase_shift_rad = 2*pi*f01_ghz*duration` correction, not as a
     carrier frame. Pulse scheduling (`PulseEvent`/`ChannelSchedule`) and
     charge-basis Hamiltonians remain unimplemented.
