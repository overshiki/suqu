# Suqu

Superconducting-qubit simulation compiler. `suquc` (OCaml) compiles a circuit
specification into a versioned numerical IR; `suqu_engine` (C++20/Eigen)
executes it. The pipeline is:

```text
circuit.json ──suquc──▶ IR (JSON) ──suqu_engine──▶ results (JSON)
                    └────── glue/run_suqu.py ──────┘
```

`glue/run_suqu.py` runs both stages and returns structured results.

Suqu is inspired by the Python project
[`pysuqu`](https://github.com/znb888/pysuqu): its physical and numerical models
were learned from that project and are meant to behave the same way, with the
deliberate differences listed in `docs/known-differences.md`. What Suqu adds is
the organisation — those models rearranged into a layered language, compiler
and backend, where `suquc` (OCaml) compiles a circuit description into a
versioned IR and `suqu_engine` (C++20/Eigen) executes it — which gives
expressive power at the front end and performance at the back end. Expected
values in the test fixtures are not taken from `pysuqu`: they are computed
independently from NumPy/SciPy and analytic references, and the fixture audit
in `scripts/audit_fixtures.py` re-derives every one of them.

## Install

`suquc` is the only OCaml executable, so `dune install` puts it in the active
opam switch's `bin/`. The C++ engine is a separate CMake build; use the installer
to get **both** on your `PATH`:

```sh
./scripts/install.sh                  # build both; install to ~/.local/bin
./scripts/install.sh --prefix /opt/suqu
./scripts/install.sh --skip-build     # reinstall existing build artifacts
```

`~/.local/bin` is normally already on `PATH`. If not, add it:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

After installing you can drive the whole pipeline from any directory:

```sh
suquc circuit.json --hamiltonian --spectrum -o program.ir.json
suqu_engine program.ir.json
# or, in one step, with the bundled runner:
python3 glue/run_suqu.py circuit.json
```

`glue/run_suqu.py` prefers the in-tree build artifacts and otherwise uses the
`suquc`/`suqu_engine` found on `PATH`, so it works either way.

## Build

Requirements: OCaml (≥ 5.x) with `dune` ≥ 3.14, `yojson`, `ounit2` (tests),
CMake ≥ 3.14, a C++20 compiler, and **Eigen3 ≥ 3.3 headers**. Eigen3 is
header-only but is not part of a default toolchain, so install the development
package first; otherwise `./scripts/build_cpp.sh` stops in CMake with
`Could not find a package configuration file provided by "Eigen3"`:

```sh
sudo apt install libeigen3-dev    # Debian/Ubuntu; provides /usr/include/eigen3
```

Nothing Eigen is linked at run time — `suqu_engine` stays a standalone binary.

```sh
dune build                     # builds suquc
./scripts/build_cpp.sh         # configures and builds suqu_engine in _build_cpp/
```

### CUDA backend (`suqu_engine_cuda`)

With an NVIDIA GPU and the CUDA Toolkit installed, `./scripts/build_cuda.sh`
builds a drop-in CUDA engine in `_build_cuda/suqu_engine_cuda` that accepts the
same IR v1 JSON and emits the same result JSON. Independent `evolve` operations
in one program are batched onto the GPU automatically; small eigensolves stay
on the CPU.

```sh
./scripts/build_cuda.sh        # configures _build_cuda/ with -DSUQU_ENABLE_CUDA=ON
_build_cuda/suqu_engine_cuda spec.ir.json --stats
```

Select it in the Python/glue runners with
`SUQU_ENGINE="$PWD/_build_cuda/suqu_engine_cuda"`. `CUDA_VISIBLE_DEVICES` or
`SUQU_CUDA_DEVICE` picks the GPU; `SUQU_CUDA_DEVICES="0,1"` (or
`SUQU_CUDA_DEVICE_COUNT=N`) shards large case batches across multiple GPUs.
The CPU engine runs independent `evolve` cases as one parallel group when
`SUQU_CPU_THREADS` is greater than one (both are opt-in; default `1` is
unchanged). `SUQU_CUDA_ARCH` overrides the CUDA architecture (default
`native`). See
`docs/known-differences.md#cuda-backend-suqu_engine_cuda` for offload
thresholds and limits, `docs/parallel-execution-design.md` for the
parallelism design, and `docs/parallel-compilation.md` for `--grid`
envelopes and the persistent `--serve` worker mode.

## Test

```sh
dune test                      # OCaml unit tests, fixtures, CLI, integration, audit
ctest --test-dir _build_cpp --output-on-failure   # C++ + Python-driven parity tests
```

`dune build @fixtures` regenerates and re-checks the trusted reference fixtures;
`python3 scripts/audit_fixtures.py [--selftest]` audits fixture provenance.

## Performance benchmarks

Reproducible sweep benchmarks (`scripts/benchmark_backends.py`) run the **same
compiled IR v1** on a CPU (Xeon Gold 6530, 1 thread), a single-trajectory GPU,
and a batched GPU (NVIDIA RTX 5090). Every case agrees across backends
(density-matrix / observable difference ≤ `8.1e-12`, typically ~`1e-15`).

Selected medians from the [full benchmark report](demo/suqu-experiment/benchmark/results/backends-full/report.md):

| Workload | Setup | Trajectories `B` | CPU (1 thread) | Single GPU | Batch GPU | Speedup vs CPU |
|---|---|---:|---:|---:|---:|---:|
| `rabi_scaling` (`d = 3`) | 8 amplitudes | 8 | 214 ms | 776 ms | 110 ms | **1.94×** |
| `rabi_scaling` (`d = 3`) | 32 amplitudes | 32 | 864 ms | 4.43 s | 192 ms | **4.50×** |
| `rabi_scaling` (`d = 3`) | 128 amplitudes | 128 | 3.61 s | 23.76 s | 390 ms | **9.26×** |
| `rabi_scaling` (`d = 3`) | 512 amplitudes | 512 | 14.03 s | skipped¹ | 1.05 s | **13.31×** |
| `rabi_levels` (`d = 16`) | 32 amplitudes | 32 | 13.35 s | 27.19 s | 1.09 s | **12.20×** |
| `device_ensemble` (`d = 16`) | 16 devices × 32 points | 512 | 14.01 s | skipped¹ | 1.23 s | **11.41×** |
| `lindblad_t1` (`d = 3`) | 64 sweep points | 64 | 14.84 s | 78.32 s | 2.57 s | **5.77×** |
| `eigensolver_grid` (`d = 32`) | 64-point Jacobi grid | 64 | 209 ms | 288 ms | 240 ms | 0.87× |

¹ Single GPU is capped at `B ≤ 128`; beyond that only batch GPU runs.

![Batch GPU speedup vs CPU and single GPU](demo/suqu-experiment/benchmark/results/backends-full/figures/speedup_vs_batch.png)

![Throughput vs batch size](demo/suqu-experiment/benchmark/results/backends-full/figures/throughput_vs_batch.png)

**In short:** batch GPU is a big win for sweeps — from about 2× at 8
trajectories up to 13× at 512 — while tiny eigensolves (d ≤ 32) stay on the CPU
automatically. Open-system runs benefit further from the Lindblad fast path,
and QCIS/AshN programs (including reset sweeps) batch the same way, with
oversize Lindblad cases (d > 64) falling back to the CPU engine
(see `docs/known-differences.md` for details and limits).

To reproduce (see `demo/suqu-experiment/benchmark/README.md` for options):

```sh
python3 scripts/benchmark_backends.py run --gpu 5
```

Pair-factorised 9- and 36-qubit AshN B/SU(4) compilation + simulation
benchmarks against the QCIS path are recorded in
`demo/suqu-experiment/benchmark/results/ashn-compilation-2026-12-21/ashn_compilation.md`.
The Zuchongzhi Fig. 2 panel-(b) e-RST sweep (flux-modulated QCIS reset,
196-point grid) runs **9.6× faster** as one batched GPU launch than as
sequential CPU engine calls, at identical accuracy (max final-density diff
`3.9e-15`); per-point data and protocol are in
`demo/suqu-experiment/benchmark/results/fig2-panel-b-gpu-batch-2026-12-25/`.
Engine-side parallelism (`SUQU_CPU_THREADS`, `SUQU_CUDA_DEVICES`) is measured in
`demo/suqu-experiment/benchmark/results/parallel-execution-2026-12-25/`: the
same fused 196-case program runs 535 s on one CPU thread, 18 s on 64 threads
(30×), and 31 s on two GPUs (17×), with byte-identical results.

## Python experiments (`demo/suqu-experiment`)

`demo/suqu-experiment` is a pure-Python package (`suqu_experiment`; numpy,
scipy, matplotlib) layered on the same pipeline. You describe a transmon
calibration experiment — Rabi, Ramsey, `T1`, echo/CPMG, spectroscopy — it
compiles the sweep to one IR program, runs `suqu_engine`, then fits and plots.
One `run()` is **one engine call**.

```sh
pip install -e demo/suqu-experiment      # or put demo/suqu-experiment on PYTHONPATH
```

```python
import suqu_experiment as sx

device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
result = sx.Rabi(device, amplitudes=sx.linspace(0.05, 0.9, 25), duration=100.0).run()
result.populations[:, 1]                 # P(|1>) per sweep point
result.fit(1)["period"]                  # fitted Rabi period
result.plot(level=1, fit=True)
```

Frequencies are `sx.Frequency` (canonical form `2*pi*GHz`) and times are
`sx.Time` (nanoseconds). Build parameters with `sx.ghz()` / `sx.mhz()` /
`sx.hz()`, never `sx.Frequency(x)` directly: the constructor stores `x` in
2π·GHz, so `sx.Frequency(0.22)` builds a 0.78 GHz transmon, not a 4.93 GHz one.

The package locates the binaries itself — an explicit `engine=` / `compiler=`
argument first, then `$SUQU_ENGINE` / `$SUQU_COMPILER`, then the in-tree
`_build_cpp/suqu_engine` and `_build/default/suqu/bin/suquc.exe`, then `PATH` —
so no environment setup is needed after a build. Its pytest suite is part of
`dune test` above; run it alone with:

```sh
python3 -m pytest demo/suqu-experiment/tests -q          # from the repo root
cd demo/suqu-experiment && python3 -m pytest -q          # or from the package
python3 -m pytest demo/suqu-experiment/tests --slow -q   # also runs the notebooks
```

Four worked notebooks (`notebooks/01_rabi.ipynb` … `04_spectroscopy.ipynb`),
the experiment/fitter reference and the known limitations are in
`demo/suqu-experiment/README.md`.

### Scripts

`demo/suqu-experiment/scripts/` holds small, self-contained demos that answer
one calibration question each. They run from the repository root (the package
finds the binaries itself), take `--points` (sweep size) and `--out` (default
`demo/suqu-experiment/imgs`), print a short table of headline numbers, and save
a PNG:

```sh
python3 demo/suqu-experiment/scripts/find_pi_amplitude_by_rabi.py
python3 demo/suqu-experiment/scripts/ramsey_scan.py --points 200 --out /tmp/figs
```

Four scripts, one calibration question each. These are their default figures.

**Rabi: the π-pulse amplitude** — `find_pi_amplitude_by_rabi.py`

![Rabi oscillation of P(|1>) against drive amplitude](demo/suqu-experiment/imgs/find_pi_amplitude_by_rabi.png)

P(|1⟩) at 25 drive amplitudes of a 100 ns pulse, with the fitted sinusoid and
markers at A_π/2 and A_π: the analytic A_π = π/(|X01|·T) = 0.064242 against
the fitted 0.064261, 0.03 % apart (r² = 1.000000).

**Ramsey: frame detuning and T2** — `ramsey_scan.py`

![Ramsey fringes with a fitted decaying envelope](demo/suqu-experiment/imgs/ramsey_scan.png)

41 delays from 4 to 600 ns at a 5 MHz detuning, with the fitted decaying fringe
and its ±e^(−τ/T2) envelope: the 199.448 ns period recovers 5.0138 MHz
(+0.28 %) and the decay gives T2 = 1221.9 ns where 1200 ns was asked for.

**Dispersive shift: χ against detuning** — `dispersive_shift.py`

![Dispersive shift against qubit–resonator detuning](demo/suqu-experiment/imgs/dispersive_shift.png)

|χ| over Δ ∈ [−2.4, −0.6] GHz at g = 50 MHz and 6+6 levels, for the
exact dressed states, the second-order `g²α/(Δ(Δ+α))` and the naive
two-level `g²/Δ`, with the exact/formula ratio below it: the formula holds to
2.1 % down to Δ = −0.6 GHz.

**AC Stark shift: dressed states against perturbation theory** —
`ac_stark_shift.py`

![AC Stark shift against drive amplitude and detuning](demo/suqu-experiment/imgs/ac_stark_shift.png)

The shift of f01 against drive amplitude at Δ = +1 GHz, and against detuning at
A = 0.05 (2π·GHz), each with the exact dressed-state result beside the
second-order and two-level estimates: at Δ = +1 GHz the exact shift is
−0.0710 MHz where two-level theory gives +0.298 MHz, the wrong sign, because
the drive sits nearer the 1→2 transition at Δ + α than the 0→1.

The Rabi and Ramsey figures are real engine runs; the dispersive and Stark
figures diagonalise a two-mode / rotating-frame model built in numpy from the
device's own level energies, so they need no binaries. `tests/test_scripts.py`
re-runs all four at reduced point counts and checks the headline numbers, and
re-running a script rewrites its figure.

## Usage

### Compiler modes (`suquc`)

Run `suquc --help` for the full list. Every mode writes IR JSON to stdout, or to
`-o/--output <path>`.

| Mode | Output |
|---|---|
| `suquc circuit.json` | \(E_C\) eigenvalue program (default) |
| `--static-demo` | operator/tensor/truncation test program |
| `--hamiltonian` | Eigen-basis Hamiltonian + `nlevel+8` workspace matrices |
| `--hamiltonian --spectrum` | adds eigenlevels, `f01_GHz`, anharmonicity, eigenstates (single mode, `trunc_ener_level ≥ 3`) |
| `--hamiltonian --coupling` | adds three-mode coupler metrics `f01`s, `qc_g`, `qq_g`, `qq_geff` |
| `--hamiltonian --charge-offsets 0.2,-0.1` | nonzero charge offsets |
| `--patch changes.json` | rebuild \(E_C,E_L,E_{J0},E_J\) + Hamiltonian from a parameter patch (uncached) |
| `--sweep fluxes.json` | one freshly rebuilt IR program per flux-only patch |
| `--grid grid.json` | fuse device × patch × sweep × shot branches with CSE; chunk against `--target` capabilities |
| `--drive drive.json` | sampled-waveform driven evolution (single mode) |
| `--gate gate.json` | driven-gate process/average fidelity and leakage (single mode) |
| `--qcis program.qcis --calibration cal.json` | compile a QCIS v1 program to IR (`--frame rotating` or `--frame lab`; positional circuit JSON optional for one qubit, required for multi-qubit `CZ`) |
| `--format <fmt> --target <target> program --calibration cal.json` | unified `suqu` compilation: formats `qcis`, `suqu-json`, `ashn-json`; targets `qcis`, `ashn` (`--qcis` remains a QCIS alias) |

Example:

```sh
suquc examples/single_qubit.json                       # EC spectrum IR (no flux needed)
suquc examples/grounded_transmon.json --hamiltonian --spectrum -o spec.ir.json
suqu_engine spec.ir.json
```

(Note: `examples/single_qubit.json` has empty flux / `trunc_ener_level [5]`, so
it only supports the default mode; use `examples/grounded_transmon.json` for
Hamiltonian, spectrum, drive, and gate modes.)

Example circuits shipped in `examples/`:

| File | Structure | Use for |
|---|---|---|
| `single_qubit.json` | 1 node | default \(E_C\) mode only (empty flux) |
| `grounded_transmon.json` | 1 grounded | `--hamiltonian`, `--spectrum`, `--drive`, `--gate`, `--patch`, `--sweep` |
| `two_qubit.json` | 1+1 grounded | multi-mode `--hamiltonian` (4×4 truncated) |
| `three_mode_coupler.json` | 2+1+2 (F-G-F) | `--hamiltonian --coupling` (three-mode metrics) |

### QCIS front end

`suquc --qcis program.qcis --calibration cal.json` compiles a line-oriented
QCIS v1 program (`X`/`Y`/`X2P`/`X2M`/`Y2P`/`Y2M`, virtual-Z, `CZ`, `CNOT`,
single-qubit `LRU`/`RST`/`ERST`, `I`, `B`, terminal `M`) against a strict calibration
JSON into the existing IR v1, then runs through the same engine. Reset
programs lower to the IR's Lindblad evolution and return density matrices
instead of kets; optional per-qubit `flux_modulation` calibration metadata
selects the full time-dependent `Ej(Phi(t))` transmon-resonator model while
leaving the default RWA model unchanged. `--frame rotating` (default) uses the rotating-wave lowering;
`--frame lab` samples the explicit carrier. In Python,
`suqu_experiment.run_qcis` wraps the same path. Syntax, calibration schema,
timing/virtual-Z semantics, frame choice, and non-goals are in `docs/qcis.md`.

### AshN front end

The separate AshN target (`suqu/lib/ashn`) accepts abstract `suqu-json`
programs or physical `ashn-json` programs and lowers calibrated B/SU(4) gates to
existing IR v1 evolution/pulse programs (no IR or engine changes):

```sh
suquc --format suqu-json --target ashn program.json --calibration ashn_cal.json -o program.ir.json
_build_cpp/suqu_engine program.ir.json
```

In Python, `suqu_experiment.suqu.run_program` provides clean format/target
selection and AshN program/calibration helpers; `run_qcis` remains compatible.
Calibration schema, effective Hamiltonian conventions, virtual-Z/terminal
measurement rules and explicit non-goals (including the pair-factorised 9/36
qubit benchmark scope) are in `docs/ashn.md`; the architecture is in
`docs/suqu-compilation-design.md`.

### Glue runner

```sh
python3 glue/run_suqu.py examples/single_qubit.json          # compile + execute, JSON to stdout
python3 glue/run_suqu.py examples/single_qubit.json --pretty -o results.json
python3 glue/run_suqu.py examples/grounded_transmon.json \
    --compiler-arg=--hamiltonian --compiler-arg=--spectrum --keep-ir prog.ir.json
```

Pass compiler options with repeated `--compiler-arg=OPTION` (the `=` form is
required when the option starts with `-`). See `glue/README.md`.

### Input formats

Five input files are accepted besides the circuit (the patch, sweep, drive,
gate, and QCIS/calibration inputs). All are shown below or in
`docs/qcis.md`; working copies of the JSON inputs live in `examples/`.

#### 1. Circuit specification (positional argument)

Every field is a matrix and must be square and `n×n`, where `n` is the number
of circuit nodes required by `structure_index`: each `1` is one grounded node,
each `2` is a floating pair (two nodes). `trunc_ener_level` has one entry per
retained eigen-mode (i.e. per `structure_index` entry).

```json
{ "structure_index": [1],
  "capacitance": [[80e-15]], "inductance": [[1e20]], "resistance": [[10000.0]],
  "flux": [[0.125]], "trunc_ener_level": [3], "junc_ratio": [[1.2]] }
```

Locations are matrix *entries*: a single grounded node uses `[[x]]`; a floating
pair uses off-diagonals for the junction (e.g. `resistance = [[1e20, 9500],
[9500, 1e20]]`). A large `1e20` inductance/resistance means "no element".

#### 2. `--patch changes.json` — parameter rebuild

Any subset of the six keys; omitted keys keep the base value. Keys are
`capac`, `induc`, `resis` (square matrices), `flux`, `junc_ratio` (square
matrix, or `[[x]]` for a scalar, or a single row of per-mode values), and
`charges` (one charge offset per mode). Unknown keys are rejected.

```json
{ "capac": [[70e-15]], "induc": [[1.5e-9]], "resis": [[12000.0]],
  "flux": [[0.2]], "junc_ratio": [[1.15]], "charges": [0.05] }
```

```sh
suquc examples/grounded_transmon.json --patch examples/changes.json -o p.ir.json
```

#### 3. `--sweep fluxes.json` — flux-only sweep

A JSON **array**; each entry must contain exactly `flux` (nothing else).
Output is `{"version":1,"programs":[ … one IR program per entry … ]}`.

```json
[ { "flux": [[0.0]] }, { "flux": [[0.125]] }, { "flux": [[0.25]] } ]
```

#### 4. `--drive drive.json` — driven evolution of one mode

Fields: `duration` (ns), `sample_dt` (ns), `shape` (`cosine`/`gaussian`/
`square`/`triangle`/`erf_flat_top`), `peak_amp`, optional `sigma` (gaussian;
default `duration/4`), required `rise_ns` for `erf_flat_top`
(`2*rise_ns < duration`), `drag_coeff`, `observable`
(`number`/`phase`/`charge`), and the carrier/frame fields below. `time_points` is generated as
`0, sample_dt, 2*sample_dt, …` up to `duration`.

| Field | Meaning |
|---|---|
| `carrier_ghz` | RF carrier, cyclic GHz; default `0` (baseband) |
| `phase` | RF/virtual-Z phase in radians; default `0` |
| `frame` | `lab` (default, exact carrier sampling) or `rotating` (RWA) |

```json
{ "duration": 20.0, "sample_dt": 0.01, "shape": "cosine",
  "peak_amp": 0.25, "carrier_ghz": 4.9295, "phase": 0.0,
  "frame": "lab", "observable": "number" }
```

In the **lab** frame the carrier is sampled as
`Re[z(t) * exp(i*(2*pi*carrier_ghz*t + phase))]` on the charge operator; the
compiler requires at least 20 samples per carrier period and rejects a coarser
`sample_dt`. The **rotating** frame emits the RWA eigenbasis program instead
(`diag(E) - omega*K`, nearest-level drive band, `1/2` rotating-wave factor,
`phase` as the virtual-Z drive-axis rotation) and requires a positive
`carrier_ghz`. Omitting the new fields reproduces the legacy baseband program
byte-for-byte. Lab is exact for the sampled IR but costs O(samples) more; see
`docs/known-differences.md` §7 and
`demo/suqu-experiment/benchmark/results/carrier-frame-cost-2026-12-16/`.

#### 5. `--gate gate.json` — gate fidelity of one mode

The `--drive` fields (minus `observable`, including `carrier_ghz`, `phase`
and `frame`) plus:

| Field | Meaning |
|---|---|
| `f01_ghz` | qubit frequency (GHz); used only for the legacy baseband `frame: "rotating"` phase shift |
| `target_unitary` | 2×2 target in the chosen frame's computational basis |
| `basis` | two kets (one per basis state), each of length `nlevel` |

```json
{ "duration": 20.0, "sample_dt": 0.1, "shape": "cosine", "peak_amp": 0.05,
  "f01_ghz": 4.762644, "frame": "rotating", "carrier_ghz": 4.9295,
  "phase": 0.4,
  "target_unitary": [[0, 1], [1, 0]], "basis": [[1, 0, 0], [0, 1, 0]] }
```

`basis` entries must match the truncated dimension (here 3 levels → length-3
kets); a mismatch is rejected at run time. With `frame: "lab"` (or a positive
`carrier_ghz` in `rotating`), `target_unitary`/`basis` are in the emitted
program's basis and `phase_shift_rad` is 0; the rotating frame rejects
`drag_coeff != 0` (complex quadrature). The old baseband `frame: "rotating"`
behavior (zero carrier) remains supported through the computed
`phase_shift_rad = 2*pi*f01_ghz*duration`. Output fields: `process_fidelity`,
`average_gate_fidelity`, `unitarity_error`, `average_leakage`,
`survival_probability`, `leakage0`, `leakage1`, `unitary`, `raw_unitary`.

#### 6. `--qcis program.qcis --calibration cal.json` — QCIS v1 program

QCIS text (one instruction per line, `#` comment lines) plus a strict
calibration JSON describing each qubit (`f01_ghz`, `anharmonicity_ghz`, `pi`
and `pi_half` pulse envelopes) and coupler (`target_mode`, `flux` envelope).
The calibration `frame` field (or `--frame`) selects `rotating` (default) or
`lab`. A positional circuit JSON supplies the device model; it is optional for
a single qubit and required for `CZ`.

```json
{
  "frame": "rotating",
  "qubits": {
    "Q01": {
      "mode": 0, "f01_ghz": 4.93, "anharmonicity_ghz": -0.25,
      "pi": { "shape": "cosine", "duration_ns": 200.0, "peak_amp": 0.0642 },
      "pi_half": { "shape": "cosine", "duration_ns": 200.0, "peak_amp": 0.0321 }
    }
  }
}
```

Result keys are `measurement_<Q>_<bit>` per measured outcome, plus
`qcis_evolution` (ket evolution for unitary programs, density evolution for
reset programs). In Python, `run_qcis` decodes both forms; reset results expose
`densities`, `final_density`, diagonal `populations`, and terminal `Tr(Πρ)`
measurement probabilities. Idle `I`, barrier `B`, virtual-Z phases, reset
calibration, the full calibration schema, and worked examples are in
`docs/qcis.md`.

## Layout

```text
suqu/lib/      OCaml compiler library: compiler/ (common mixed-circuit model,
               target interface, pipeline, KAK, suqu-json, scheduling core),
               qcis/ (QCIS format/ISA/calibration/lowering), ashn/ (AshN
               model/ISA/calibration/scheduler/B-pass/single-qubit pass/lowering)
suqu/bin/      suquc
suqu/test/     OCaml unit tests + CLI tests
cpp/src/       suqu_engine (engine.cpp = numerics, main.cpp = CLI)
cpp/cuda/      suqu_engine_cuda (optional CUDA backend for the same IR)
cpp/tests/     C++ unit tests + Python-driven parity tests
cpp/include/   engine API + JSON parser
tests/         fixture-driven OCaml tests + tests/fixtures/*.json
scripts/       fixture exporters and fixture audit
glue/          compiler -> engine runner
demo/          suqu-experiment: Python experiments on top of the pipeline
docs/          IR schema, testing guide, known differences
```

## Documentation

- `docs/ir-schema.md` — IR v1 numerical contract (units, operators, tensor
  order, truncation, dimension limits).
- `docs/qcis.md` — QCIS v1 compile-time subset (syntax, barrier/idle timing,
  virtual-Z phase, calibration schema, rotating/lab frames, terminal
  measurements, CLI examples, and explicit non-goals); it is lowered to the
  existing IR v1 and the numerical engine is unchanged.
- `docs/ashn.md` — AshN effective model, calibration/workflow, formats/targets,
  Python `suqu` namespace, and non-goals.
- `docs/suqu-compilation-design.md` — shared compilation architecture: formats
  vs instruction sets, targets, pass model and target directories.
- `docs/testing.md` — test coverage map and how each target runs.
- `docs/known-differences.md` — supported models, conventions, and deliberate
  divergences from [`pysuqu`](https://github.com/znb888/pysuqu).
- `demo/suqu-experiment/README.md` — the Python experiment package: model,
  fitters, units, and limitations.

## License

AGPL-3.0-or-later (declared in `dune-project`/`suqu.opam`).
