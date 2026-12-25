# suqu-experiment

Describe transmon calibration experiments in Python, compile them to
[Suqu](../..) IR, run the Suqu engine, and fit/plot the results.

Dependencies: **numpy, scipy, matplotlib** only (pytest for the tests).

## Quickstart

```python
import suqu_experiment as sx

device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
print(device.f01.ghz)                       # 4.9295 GHz

result = sx.Rabi(device, amplitudes=sx.linspace(0.05, 0.9, 25), duration=100.0).run()
result.populations[:, 1]                    # P(|1>) per sweep point
result.fit(1)["period"]                     # fitted Rabi period
result.plot(level=1, fit=True)
```

One `run()` is **one engine call**: the whole amplitude sweep is compiled into a
single IR program.

## Compiler drive path (carrier and frame)

`suquc --drive` accepts `carrier_ghz` (cyclic GHz), `phase` (radians) and
`frame` (`"lab"` or `"rotating"`). `run_compiled_drive` emits that spec and runs
the emitted IR, selecting the frame in one argument:

```python
drive = sx.run_compiled_drive(
    device,
    frame="rotating",       # or "lab"; the compiler samples the RF carrier
    duration=20.0,
    shape="cosine",
    peak_amp=0.25,
    phase=0.7,
)
drive.final_populations     # populated in the program's frame
drive.program               # the IR emitted by suquc --drive
```

`carrier_ghz` defaults to the device's `f01` (add `detuning_ghz=` to shift it),
and `sample_dt` defaults to a grid that resolves at least 20 samples per carrier
period in the lab frame. In the lab frame the compiler samples the exact real
carrier into one drive series and evolves the Fock-basis Hamiltonian; in the
rotating frame it emits the RWA eigenbasis program with `-omega*K`, the
nearest-level drive band, the `1/2` rotating-wave factor, and `phase` as the
virtual-Z drive-axis rotation (DRAG's imaginary envelope uses the quadrature
partner). The lab frame is exact for the sampled table but costs more time
points; the rotating frame is the fast approximate alternative (see
`docs/known-differences.md` §7 and `benchmark/results/carrier-frame-cost-2026-12-16/`).
`build_drive_spec(...)` returns just the JSON spec if you only want to call
`suquc --drive` yourself. The hand-built `Experiment` classes below use the
same two frames for sweeps.

## QCIS front end

`sx.run_qcis` drives the OCaml `suquc --qcis --calibration` path. Emit QCIS v1
text with a string, a list of lines, or `sx.QcisProgram` (`gate`, `cz`,
`cnot`, `lru`, `rst`, `erst`, `barrier`, `idle`, `measure`, `text`). `gate` accepts every implemented
single-qubit opcode from `sx.QCIS_GATES` (fixed `X`/`Y`/`X2P`/`X2M`/`Y2P`/`Y2M`,
azimuth-bearing `XY`/`XY2P`/`XY2M`, virtual-Z `Z`/`S`/`SD`/`T`/`TD`/`RZ`, and
rotation macros `H`/`RX`/`RY`/`RXY`) with its required angle/azimuth arguments
in radians; `cnot(control, target)` emits `CNOT`; and
`measure(*qubits, opcode="MEASURE")` can emit the exact `MEASURE` alias for
`M`, while `lru(qubit)`, `rst(qubit)`, and `erst(qubit)` emit the single-qubit
reset instructions (`ERST` uses the `rst.e_rst` descriptor alone). Python line validation mirrors the compiler's messages, including
explicit rejections for deferred opcodes (`SET`/`CMT`, `SWP`/`ISWP`/`SISWP`/
`FSIM`, `CP`, `X12`/`X23`, `AXY`/`DTN`/`PLS`/`PLSXY`, and readout `R`). Build
the matching calibration JSON from
demo device parameters with `sx.build_qcis_calibration(device)` (or a mapping
`{"Q01": d0, "Q02": d1}` plus `couplers=[sx.QcisCoupler(...)]`; optional
`resonators=`, `lru=`, and `rst=` mappings attach reset-sideband metadata to
the matching qubit); then compile and run in one call:

```python
device = sx.Transmon(ec=sx.Frequency(0.22), ej=sx.Frequency(15.0), levels=3)
cal = sx.build_qcis_calibration(device)
result = sx.run_qcis(
    "X Q01\nB Q01\nM Q01\n",
    calibration=cal,
    circuit=sx.circuit_from_terms(0.22, 15.0, 1e-6),
)
excited = result.measurements["measurement_Q01_1"]
```

Without `circuit=`, the compiler synthesizes a transmon from the calibration's
`f01_ghz` and `anharmonicity_ghz`; pass the circuit spec when the demo device
parameters (`Ec`/`Ej`/`El`) must define the Hamiltonian exactly. The default
calibrated envelope is a 200 ns cosine (peak scaled from the device's drive
coupling); override `pi`/`pi_half` or `default_duration_ns` for other pulse
shapes. Because the model is truncated, level-2 population shows up as
`measurement_..._0 + ..._1 < 1`; `result.populations` holds the full
eigenbasis probability vector.

Reset programs (`LRU`/`RST`/`ERST` before a terminal `M`, no ordinary gates)
lower to one Lindblad evolution on the ordered qutrit⊗resonator product space
of the reset qubits (up to four qubits, dimension 256, explicit per-qubit
resonator truncation); calibration must include `resonators` and `lru` (or
`rst`; `ERST` uses `rst.e_rst`) metadata. `build_qcis_calibration(..., flux_modulations={"Q01": {...}})`
attaches explicit per-qubit `flux_modulation` metadata (`ec_ghz`, `ej0_ghz`,
`flux_bias_phi0`, `modulation_amplitude_phi0`) to select the full
time-dependent `Ej(Phi(t))` model for that qubit instead of the default RWA
model. For example:

```python
device = sx.Transmon(ec=sx.Frequency(0.22), ej=sx.Frequency(15.0),
                     el=sx.Frequency(1e-6), levels=3)
cal = sx.build_qcis_calibration(
    device,
    resonators={"Q01": {"levels": 3, "frequency_ghz": 6.5,
                        "coupling_ghz": 0.02, "kappa_per_ns": 0.05}},
    rst={"Q01": {
        "f_lru": {"frequency_ghz": 1.82, "effective_coupling_ghz": 0.03,
                  "duration_ns": 100.0, "padding_ns": 5.0,
                  "shape": "erf_flat_top", "rise_ns": 10.0},
        "e_rst": {"frequency_ghz": 1.57, "effective_coupling_ghz": 0.03,
                  "duration_ns": 100.0, "padding_ns": 5.0,
                  "shape": "erf_flat_top", "rise_ns": 10.0},
    }},
)
result = sx.run_qcis(
    "RST Q01\nB Q01\nM Q01\n",
    calibration=cal,
    circuit=sx.circuit_from_terms(0.22, 15.0, 1e-6),
)
print(result.final_density.shape)             # (9, 9): 3 qutrit × 3 resonator
print(result.measurements)                    # Tr(Π_0 ρ), Tr(Π_1 ρ)

# Standalone e-RST with the same rst.e_rst entry:
result = sx.run_qcis("ERST Q01\nB Q01\nM Q01\n", calibration=cal,
                     circuit=sx.circuit_from_terms(0.22, 15.0, 1e-6))
```

For density evolutions, `run_qcis` validates and exposes `result.densities`,
`result.final_density` (Hermitian, trace 1), `result.populations` (diagonal of
the final density), and terminal `M` probabilities as `Tr(Πρ)` over the
measured qubit computational subspace; unitary programs keep the ket fields.

`run_qcis` accepts rotating (default) or `frame="lab"`, returns final
measurement outcome probabilities keyed like `measurement_Q01_1` (joint labels
for multi-qubit `M`), and decodes the stored evolution into `time_points`,
`states`, `final_state`, and `populations` when the compiled program includes
it. For a two-qubit `CZ`, pass the coupled circuit spec as `circuit=`; the
calibration coupler entry maps `G0102` to its qubit pair, target mode and flux
envelope (`peak_amp` in GHz of `Ej` modulation). Coupler flux envelopes may use
the flux-only sampled shapes `sx.make_envelope("table", ..., points=[[t_ns,
amplitude], ...])` and `sx.make_envelope("slepian", ..., time_bandwidth=...,
terms=...)`; optional `qubit_phases_rad=(left, right)` emits calibrated
residual local Z phases as virtual-Z after each CZ (default `(0.0, 0.0)`).
The offline CZ calibration helper `sx.sweep_cz_calibration` /
`demo/suqu-experiment/scripts/calibrate_qcis_cz.py` (also
`scripts/calibrate_qcis_cz.py` at the repository root) sweeps coupler
`peak_amp` and `duration_ns`, reports conditional phase and `|2>` leakage from
the existing engine, and emits a coupler entry plus `qubit_phases_rad`.
All coupler values are user inputs; the helper does not embed Zuchongzhi
constants and makes no Zuchongzhi fidelity claim. See `docs/qcis.md` for a
guessed/placeholder coupler entry.
See [docs/qcis.md](../../docs/qcis.md) for the accepted subset,
barrier-vs-idle timing, virtual-Z bookkeeping, calibration schema, CLI usage,
and worked examples.

## AshN and the `suqu` namespace

The generic `sx.suqu` namespace selects a format and target explicitly:
formats are `qcis`, `suqu-json` (abstract gates) and `ashn-json` (physical
AshN instructions); targets are `qcis` and `ashn`. `sx.suqu.compile_program`
compiles without running, and `sx.suqu.run_program` compiles through
`suquc --format ... --target ashn`, executes `suqu_engine`, and decodes
measurements, measurement traces, `time_points`, `states`, `populations`, and
`final_state`:

```python
device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
ashn_cal = sx.build_ashn_calibration({"Q01": device, "Q02": device})

# abstract suqu-json program -> AshN target (KAK + two-B + PMW-4 + IR lowering)
abstract = sx.AbstractProgram().b("Q01", "Q02").barrier("Q01", "Q02").measure("Q01", "Q02")
result = sx.suqu.run_program(abstract, target="ashn", calibration=ashn_cal)
print(result.format, result.target, result.measurements)

# AshN-native physical program
native = sx.AshnProgram().pi_half("Q01", 0.0).pi("Q01", 0.0).barrier("Q01").measure("Q01")
result = sx.suqu.run_program(native, target="ashn", calibration=ashn_cal)
```

`run_qcis` and `QcisResult` remain backward compatible; generic results add
`format`/`target` fields and a `source` property. AshN calibration schema,
effective Hamiltonian conventions (`2π·GHz`, B point `Ω1/g=2.238`,
`gτ=π/2`), virtual-Z/B rules, format matrix and non-goals are documented in
[docs/ashn.md](../../docs/ashn.md). The 9/36-qubit pair-factorised benchmark is
in `benchmark/results/ashn-compilation-2026-12-21/ashn_compilation.md`.

## Experiments

| Class | Sweep | Signal you fit |
|---|---|---|
| `Rabi` | drive amplitude | oscillation period |
| `Ramsey` | delay τ (with `detuning=`) | fringe period `1/Δf`, T2 envelope |
| `T1` | delay τ | exponential decay `e^{−τ/T1}` |
| `Echo` | delay τ (`n_pulses=N` for CPMG) | coherence refocused vs `Ramsey` |
| `Spectroscopy` | drive frequency | resonance at `f01` |

Fitters live in `suqu_experiment.results` and are re-exported:
`fit_sinusoid`, `fit_rabi_period`, `fit_ramsey_frequency`, `fit_t2_envelope`,
`fit_exponential`, `fit_gaussian_decay`. Each returns the parameters **and**
their standard errors. Plot helpers are in `suqu_experiment.plotting`.

## Units

Frequencies are `sx.Frequency` (canonical internal form `2*pi*GHz`, the IR's
native unit) and times are `sx.Time` (nanoseconds). Plain floats are accepted
and mean 2π·GHz / ns.

> **Always build device parameters with `sx.ghz()` / `sx.mhz()` / `sx.hz()`**,
> never `sx.Frequency(...)` directly. `sx.Frequency(x)` stores `x` in 2π·GHz,
> whereas `sx.ghz(x)` stores `2π·x` — they differ by 2π. `Frequency(0.22)`
> builds a 0.78 GHz transmon, not a 4.93 GHz one.
> `suquc`'s `circuit_from_terms(...)` *is* in 2π·GHz, which is why the compiler
> cross-check in `tests/test_parameter_sweep.py` uses `Frequency`.

Mixing units silently produces near-zero response; the helpers raise
`UnitMismatch` for a `Frequency` in a duration slot or a seconds-scale float
where nanoseconds are expected.

## Locating the Suqu binaries

This package shells out to two executables. `find_engine()` / `find_compiler()`
resolve them in this order, and every step is overridable:

| Order | Source | Notes |
|---|---|---|
| 1 | `engine=` / `compiler=` argument | explicit path passed to an experiment |
| 2 | `$SUQU_ENGINE` / `$SUQU_COMPILER` | environment override |
| 3 | **project build tree** | `_build_cpp/suqu_engine`, `_build/default/suqu/bin/suquc.exe` — preferred so the demo tracks the checkout |
| 4 | `PATH` | installed copies (`scripts/install.sh` or `dune install`) |

```python
from suqu_experiment.run import find_engine, find_compiler
print(find_engine(), find_compiler())
```

Failures are typed: `EngineNotFound` (nothing found), `SuquEngineError` (the
engine exited non-zero — carries its stderr), `SuquInvalidProgram` (the
compiler or IR was rejected).

When the engine supports `--serve` (such as `suqu_engine_cuda`), `Engine`
instances in the same process share one reference-counted persistent worker per
`(binary, CUDA_VISIBLE_DEVICES)`, so repeated `.run()` calls reuse a single CUDA
context instead of paying startup on every call (or exhausting GPU memory with
one context per `Engine`). Call `engine.close()` to release its reference; the
worker shuts down when the last reference is released or the interpreter exits.

## Testing

One command runs the whole package:

```sh
cd demo/suqu-experiment
python -m pytest -q            # ~3.5 min; skips cleanly without the binaries
python -m pytest --slow -q     # also executes every notebook
```

`--slow` (or `-m slow`) opts into the notebook tests; the default run skips
them so the suite stays fast. Tests require the Suqu binaries (see table above)
and skip with a clear message if they cannot be found.

## Notebooks

| Notebook | Runtime | Shows |
|---|---|---|
| `01_rabi.ipynb` | 4 s | Rabi period, rotating vs lab frame |
| `02_ramsey_t2.ipynb` | 17 s | fringe period vs detuning, T2, Gaussian dephasing |
| `03_t1_echo.ipynb` | 3 s | T1 decay, echo vs Ramsey under quasi-static noise |
| `04_spectroscopy.ipynb` | 1 s | resonance lineshape peaked at `f01` |

Each states its units, computes in one engine call, and prints fits with
standard errors.

## Scripts

Runnable demos that answer one calibration question each and save a PNG in
`imgs/`. Run them from the repository root; they need the Suqu binaries exactly
as the tests do, and print a one-line hint if they cannot be found.

```sh
python3 demo/suqu-experiment/scripts/find_pi_amplitude_by_rabi.py
python3 demo/suqu-experiment/scripts/ramsey_scan.py --points 200 \
    --out /tmp/figs
```

| Script | Answers |
|---|---|
| `find_pi_amplitude_by_rabi.py` | π-pulse amplitude from the Rabi period: `A_π = period/2 = π/(|X01|·T)` |
| `ramsey_scan.py` | a detuning from the fringe period (`1e3/period` MHz) and T2 from the envelope |
| `dispersive_shift.py` | χ vs qubit–resonator detuning, against `g²α/(Δ(Δ+α))` |
| `ac_stark_shift.py` | AC Stark shift vs drive amplitude, against second-order theory |
| `zuchongzhi_fig2.py` | Zuchongzhi Fig. 2(a)/(b): f-LRU and e-RST flux-modulation resonance maps, quadratic ac-Stark fits, fine sweeps |

Each takes `--points` (sweep size; defaults 25, 41, 21 and 15) and `--out`
(default `imgs/`). The Rabi and Ramsey figures are real engine runs; the
dispersive and Stark figures diagonalise a two-mode / RWA model in numpy built
from the package's own device energies, so they need no binaries.
`tests/test_scripts.py` re-runs all four at reduced point counts and checks the
headline numbers.

### Zuchongzhi Fig. 2 (`zuchongzhi_fig2.py`)

`scripts/zuchongzhi_fig2.py` runs panels (a) f-LRU and (b) e-RST of Fig. 2 in
`.ref/rqkg-dw31.pdf` from an explicit JSON profile. It requires the Suqu
binaries and takes `--profile`, `--out` (default `imgs/`), `--panels a,b`
(or `f_lru,e_rst`), `--coarse-only`, `--write-data`, `--compiler`,
`--engine` and `--quiet`:

```sh
python3 demo/suqu-experiment/scripts/zuchongzhi_fig2.py \
  --profile tests/fixtures/p142_zuchongzhi_fig2.json --out /tmp/fig2
```

The JSON profile has explicit `qubit`, `transmon`, `resonator`, `pi`,
`pi_half`, `f_lru`, `e_rst`, `flux_bias_phi0`, `panel_a` and `panel_b` fields,
plus optional `ancilla_f_lru` (a second sideband descriptor used for the RST
lowering when it differs from the data-qubit f-LRU; see
`suqu_experiment/zuchongzhi/fig2.py`; a fixture wrapper containing a `profile`
key is also accepted). `f_lru`/`e_rst` are sideband descriptors in the QCIS
calibration schema; `panel_a`/`panel_b` each carry `coarse_frequencies_ghz`,
`coarse_amplitudes_phi0` and `fine_amplitudes_phi0` linear grids (`start`,
`stop`, `count`). No Zuchongzhi constants are embedded in the library or
script: the paper's reference profile
(`profiles/zuchongzhi_fig2_paper.json`) is an input with transmon maximum
frequency 5 GHz, anharmonicity −250 MHz, flux bias 0.125 Φ₀ and 0.034 Φ₀ in
the amplitude sweep, matching the printed Fig. 2 frequency windows
(1.75–1.85 GHz for f-LRU and 1.47–1.68 GHz for e-RST) and amplitude axis
(41 frequency × 41 amplitude coarse points and a 41-point fine sweep). Its
data f-LRU is the paper's 496 ns pulse in a 544 ns window (24 ns padding each
side, 16 ns erf flat-top rise/fall); the ancilla f-LRU and e-RST are 44 ns
pulses in 48 ns windows (2 ns padding each side, 4 ns erf rise/fall) whose
96 ns RST window includes the paper's 4 ns sequence padding. The supplement's
simulation example targets a 1 GHz sideband transition with a 5 GHz qubit and
−250 MHz anharmonicity; the measured Fig. 2 panels sweep the sideband drive
near 1.8 GHz (f-LRU) and 1.55 GHz (e-RST) as printed.

Conventions: frequencies are cyclic GHz, drive amplitudes and flux bias are
Φ₀, and `flux_modulation` (`ec_ghz`, `ej0_ghz`, `flux_bias_phi0`,
`modulation_amplitude_phi0`) selects the full time-dependent `Ej(Φ(t))`
Lindblad model; the default RWA model is not used by this script. Panel (a)
prepares |f,0> and sweeps `LRU Q01` (f-LRU), plotting and fitting the residual
`P_f`; panel (b) prepares |e,0> and sweeps `ERST Q01` (e-RST), plotting and
fitting `P_e`. The initial state is injected by patching the compiled
`evolve` op's `initial_state` through a deep-copied IR program, using the
ordered qutrit⊗resonator index `level*resonator.levels + resonator_level`.
Both `P_g`, `P_e` and `P_f` are saved; the supplement's Fig. S6 caption
mentions |f⟩ depletion while the panel (b) procedure mirrors with |e⟩, so
both populations are exposed and the signal is `P_e`. Row resonances are the
discrete argmin with deterministic tie breaking and out-of-window flags
(linear interpolation is deliberately not used); `ω*(A) = ω₀ + c A²` is a
least-squares fit to those resonance frequencies, and the fine sweep samples
the fitted resonance. The engine evolves 200 RK4 substeps per interval and
takes about 0.6 s per 44 ns point (≈0.008 s compile + ≈0.62 s engine) and
about 7 s per 496 ns point sequentially, so a 30×30 ancilla-scale map is
≈10 min and a 30×30 data-scale map is ≈1.5 h plus the fine sweep.

The paper-resolution profile `profiles/zuchongzhi_fig2_paper.json` (41×41
coarse grids and 41-point fine sweeps per panel, 1681+41 points per panel) was
run end to end; measured active runtime was `15341.1 s` (≈4.3 h, 1681+41
points per panel) and it wrote only the three PNGs to `imgs/`. Measured fit summary:

| panel | signal | ω₀ (GHz) | c (GHz/Φ₀²) | RMS residual (GHz) | best fine amplitude (Φ₀) | best fine signal |
| --- | --- | --- | --- | --- | --- | --- |
| a (f-LRU) | P_f | 1.8019 | 6.73063 | 0.000682056 | 0.061 | 0.0372098 |
| b (e-RST) | P_e | 1.5569 | 5.95292 | 0.00200733 | 0.061 | 0.924999 |

By default `--out` receives only PNG figures: `zuchongzhi_fig2.png` (combined
panels) and per-panel `zuchongzhi_fig2_panel_a.png`/`_panel_b.png`. Pass
`--write-data` to additionally write `zuchongzhi_fig2_results.npz`
(coarse/fine arrays, populations, resonances, fit parameters),
`zuchongzhi_fig2_panel_{a,b}_coarse.csv`, `_resonances.csv`, `_fine.csv`, and
`zuchongzhi_fig2_summary.json`. The returned summary dict always contains the
panel data, and the printed summary table is unchanged either way.

## Known limitations

- **Noise is modelled by shot-averaging in Python** (a Gaussian offset per
  shot, `shots=`/`quasi_static_ghz=`), plus Lindblad `collapse_operators` for
  T1/T2. There is no true 1/f spectrum, so CPMG's frequency-filtering advantage
  is not demonstrated — only its non-inferiority.
- **The Gaussian dephasing width is ~10 % below the analytic
  `1/(√2·π·σ)`**, from shot noise plus the finite pulse bandwidth;
  `02_ramsey_t2.ipynb` prints the measured agreement rather than hiding it.
- **`Echo` P(|1⟩) is degenerate** (π/2–π–π/2 returns to |0⟩ whatever phase
  accumulated), so refocusing is read by *comparison with Ramsey*, not from the
  echo alone.
- Golden values are validated against analytic formulas and independent
  NumPy/SciPy. Real QuTiP 5.3.1 **is** runnable in the development sandbox
  (`/home/le/miniconda3/bin/python3.13` plus the cached wheel on `PYTHONPATH`),
  but no golden value is generated from it yet.
- **IQ readout is a configured data model, not simulated physics.**
  `suqu_experiment.readout` models an acquisition the way a readout calibration
  reports it — three IQ centres, per-quadrature widths, a confusion matrix — and
  makes two modelling choices worth knowing: a second measurement re-applies the
  confusion matrix to an already-confused diagonal (so acquisition 2 is not
  statistically identical to acquisition 1), and backaction is the ensemble
  `diag(p)` rather than the sampled outcome (a recorded result does not collapse
  the state).
  Results derived from it should be labelled
  `sampling_budget_kind="nominal-model"`, so a consumer can tell a
  configuration-driven number from a physics-derived one.
- Only single-mode transmon circuits are invertible to circuit JSON
  (`circuit_from_terms`); multi-qubit circuits have no inverse mapping.

## Layout

```
suqu_experiment/
  units.py       Frequency/Time types, unit validation
  device.py      Device, TwoLevel, Transmon (Hamiltonian, drive, collapse ops)
  pulse.py       envelopes + PulseSequence sampling
  ir.py          Program builder (Suqu IR JSON)
  run.py         binary discovery + engine invocation + typed errors
  experiment.py  Experiment base, Rabi, Ramsey, T1, Echo, Spectroscopy
  results.py     ExperimentResult, fitters
  measure.py     populations / expectation values (ket or density matrix)
  plotting.py    plotting helpers
  circuit.py     circuit JSON + compiler-derived Hamiltonian
tests/           pytest suite (notebooks behind --slow)
notebooks/       four worked examples
data/            saved run outputs
```
