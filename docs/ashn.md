# AshN instruction set and compilation path

AshN is a second compilation target in Suqu, independent of the QCIS
instruction set and calibration table.  It follows the effective exchange/drive
model and B-gate construction of the AshN paper
(`.ref/s41567-025-02990-x.pdf`) and lowers to the existing IR v1 without adding
IR operations or engine features.

The architectural split is:

- **Formats** are syntax only: `qcis` (line-oriented), `suqu-json` (abstract
  gates, target-independent), and `ashn-json` (physical AshN instructions).
- **Targets** own an instruction set, calibration, passes and lowering:
  `qcis` and `ashn`.
- The `suqu` namespace in the OCaml library (`suqu/lib/compiler`,
  `suqu/lib/qcis`, `suqu/lib/ashn`) and in the Python demo package
  (`suqu_experiment.suqu`) exposes the common selection and dispatch.

See [`docs/suqu-compilation-design.md`](suqu-compilation-design.md) for the
full design and [`docs/qcis.md`](qcis.md) for the QCIS layer.

## Effective model and conventions

The calibrated AshN pair model is the four-state computational subspace in
`2π·GHz` units (time in ns):

```
H = Δ (ZI + IZ)/2 + g (XX + YY)/2 + Ω1(t) XI/2 + Ω2(t) IX/2
```

- qubit 0 is the left tensor factor, qubit 1 the right factor;
- physical evolution is `U = exp(-i H τ)`;
- Weyl canonical gates use `U_W(a,b,c) = exp(+i(a XX + b YY + c ZZ))` with the
  KAK chamber of [`suqu/lib/compiler/kak.ml`](../suqu/lib/compiler/kak.ml);
- the calibrated B point is `Ω1/g = 2.238`, `Ω2 = Δ = 0`, `g τ = π/2`,
  targeting Weyl coordinates `(π/4, π/8, 0)`;
- the lab frame adds the carrier term `ω_c/2 (ZI + IZ)` and rotates the local
  drive quadratures; rotating frame is the default and lab is the explicit
  exact-frame choice.

The effective model is truncated to two levels per qubit (`levels = [2, 2]`);
three- or six-level transmon leakage is outside this model and is rejected by
calibration validation.  The independent model and B-propagator reference is
`tests/fixtures/ashn_v1.json` (`scripts/export_ashn_fixtures.py`,
`test_p106_ashn_model.exe`).

## AshN calibration schema

A calibration file is strict JSON; unknown or misspelled fields are rejected.

```json
{
  "frame": "rotating",
  "levels": [2, 2],
  "qubits": {
    "Q01": {
      "mode": 0,
      "frequency_ghz": 4.93,
      "pi_half": { "shape": "cosine", "duration_ns": 20.0, "peak_amp": 0.025 },
      "pi":      { "shape": "cosine", "duration_ns": 40.0, "peak_amp": 0.025 }
    }
  },
  "pairs": {
    "P0102": {
      "qubits": ["Q01", "Q02"],
      "resonance_ghz": 4.93,
      "exchange_over_2pi_ghz": 0.00625,
      "b": {
        "omega1_over_2pi_ghz": 0.0139875,
        "omega2_over_2pi_ghz": 0.0,
        "detuning_over_2pi_ghz": 0.0,
        "duration_ns": 40.0
      }
    }
  }
}
```

Rules enforced by `suqu/lib/ashn/ashn_calibration.ml`:

- `frame` is `rotating` (default) or `lab`; `levels` must be `[2, 2]`.
- qubit names are non-empty identifiers, mode indices are unique and dense;
  `frequency_ghz` is the qubit resonance; `pi_half`/`pi` envelopes are required
  drive envelopes (DRAG is allowed on drives only, not on pair flux controls).
- pairs name two **ordered** qubits (`q0` left, `q1` right), their common
  `resonance_ghz` must match both qubit frequencies within tolerance,
  `exchange_over_2pi_ghz` is `g/2π` in GHz, and `b` is validated against the
  effective-model B point.
- an optional `ashn` object gives a calibrated default pulse for parameterized
  `AshN` instructions; otherwise controls must be supplied explicitly.

## Instructions and formats

Physical AshN JSON (`--format ashn-json --target ashn`) operations:

| Operation | Fields |
| --- | --- |
| `Ashn.B` | `qubits: [q0, q1]` — calibrated B gate from the pair's `b` profile |
| `Ashn.AshN` | `qubits: [q0, q1]`, `omega1_over_2pi_ghz`, `omega2_over_2pi_ghz`, `detuning_over_2pi_ghz`, `duration_ns` |
| `Ashn.PiHalf` | `qubits: [q]`, `phase_rad` |
| `Ashn.Pi` | `qubits: [q]`, `phase_rad` |
| `Ashn.Idle` | `qubits: [q]`, `duration_ns` |
| `Ashn.Barrier` | `qubits: [...]` |
| `Ashn.Measure` | `qubits: [...]` (terminal measurement) |

The abstract `suqu-json` format (`Abstract.U3`, `Abstract.SU2`,
`Abstract.Weil`, `Abstract.Kak`, `Abstract.Matrix4`, `Abstract.Measure`,
`Abstract.Barrier`, `Abstract.Idle`, and named aliases) is accepted by both
targets.  The AshN target compiles abstract two-qubit gates through the KAK/B
pass (`suqu/lib/ashn/ashn_b_synth.ml`) into exactly two physical `Ashn.B`
gates plus abstract single-qubit gates; named paper gates (`sqrt_iSWAP`,
`iSWAP`, `SWAP1/4`, `sqrtSWAP`, `SWAP`, `CV`, `CNOT`, `B`, `ECP†`, `QFT`) are
available through the AshN synthesis table.  The single-qubit pass
(`ashn_single_qubit.ml`) decomposes arbitrary abstract `SU(2)`/`U3` via the
PMW-4 four-π/2-pulse scheme, merges adjacent same-qubit operations, and resolves
virtual-Z/phase bookkeeping across B gates.  A remaining abstract or foreign
operation is always an error.

Scheduling (`suqu/lib/ashn/ashn_schedule.ml`) synchronizes local qubit drive
channels with pair exchange/detuning channels, enforces block/overlap rules and
terminal measurement legality, and accumulates virtual-Z phases.  Lowering to
IR v1 (`suqu/lib/ashn/ashn_compile.ml`) emits one existing `Evolve` operation
with six drive channels (`X0,Y0,X1,Y1,exchange,detuning`), literal Hamiltonian
operators, sampled controls on a shared time grid, and one `Expectation`
projector per measurement bitstring; results are `ashn_evolution` and
`measurement_*`.  No IR schema or engine change is required.

## CLI workflow

```bash
# compile an abstract program to a fully physical AshN IR program
suquc --format suqu-json --target ashn program.json \
      --calibration ashn_cal.json -o program.ir.json
_build_cpp/suqu_engine program.ir.json

# compile an AshN-native program directly
suquc --format ashn-json --target ashn native.json \
      --calibration ashn_cal.json -o native.ir.json
_build_cpp/suqu_engine native.ir.json

# QCIS remains the QCIS target
suquc --format qcis --target qcis program.qcis \
      --calibration qcis_cal.json -o program.ir.json
```

`--format suqu-json --target qcis` is also supported (the existing QCIS
synthesis/lowering path).  `--qcis` remains an alias for the QCIS target path.

## Python workflow (`suqu_experiment.suqu`)

```python
import suqu_experiment as sx

device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
cal = sx.build_ashn_calibration({"Q01": device, "Q02": device})

# abstract / suqu-json program -> target ashn
abstract = sx.AbstractProgram().b("Q01", "Q02").barrier("Q01", "Q02").measure("Q01", "Q02")
result = sx.suqu.run_program(abstract, target="ashn", calibration=cal)
print(result.format, result.target, result.measurements)

# AshN-native program -> target ashn
native = sx.AshnProgram().pi_half("Q01", 0.0).barrier("Q01").measure("Q01")
result = sx.suqu.run_program(native, target="ashn", calibration=cal)
```

- Supported formats/targets are exposed by `sx.SUPPORTED_FORMATS`,
  `sx.SUPPORTED_TARGETS`, `sx.allowed_targets(format)`, and
  `sx.validate_selection(format, target)`; `format=None` infers
  `qcis`/`suqu-json`/`ashn-json` from the program object or JSON operations.
- `sx.suqu.compile_program(...)` compiles without executing and returns a
  `CompiledProgram` (IR JSON, source, command, format, target, compile time).
- `sx.suqu.run_program(...)` compiles, runs `suqu_engine`, and decodes
  `measurements`, `measurement_traces`, `time_points`, `states`, `populations`,
  and `final_state`; `evolution_key` is `ashn_evolution` or `qcis_evolution`.
  The result keeps the historical `QcisResult` fields (`qcis`, `program`,
  `calibration`, `frame`, ...) and adds `format`, `target`, and a `source`
  property; `sx.run_qcis` remains fully compatible.
- `sx.build_ashn_calibration(devices, pairs=..., frame=..., ...)` builds the
  strict AshN calibration JSON from demo devices.

## Non-goals

- **No multi-pair entangled Hilbert simulation in P110.**  The AshN IR lowering
  models one calibrated effective pair (4×4).  The 9- and 36-qubit benchmark is
  a pair-factorized workload (disjoint calibrated pairs / single block) and
  does not claim a dense `2^36` statevector.
- **No leakage levels in the AshN effective model.**  Truncation is `[2, 2]`;
  three- or six-level transmon calibration entries are rejected.  Leakage
  beyond the computational subspace is not modelled here.
- **No automatic synthesis across unequal qubit frequencies or virtual-Z
  crossing a B gate.**  These are rejected rather than silently approximated;
  the effective model assumes resonant pairs and phase bookkeeping reset at B.
- **No automatic calibration fitting or hardware calibration extraction.**  The
  calibration file supplies measured/assumed numbers; `build_ashn_calibration`
  only formats them.
- **No new IR schema/engine operations.**  AshN uses existing `Evolve`,
  `Expectation`, `StoreResult` and literal matrix operations.
- **No QCIS instruction-set or QCIS calibration changes.**  AshN is a separate
  target/directory and never reuses QCIS calibration semantics.
- **No flux DRAG, arbitrary pair pulse waveform fitting, mid-circuit
  measurement/feedforward, or readout-pulse simulation.**
- **No hardware-control waveform output.**  The emitted IR is a simulated
  control/state evolution, not a DAC/FPGA instruction stream.

## Validation

- `tests/test_p106_ashn_model.exe` — effective model, units, B point and
  lab/rotating agreement (`tests/fixtures/ashn_v1.json`).
- `tests/test_p107_ashn_isa.exe` — independent ISA, strict calibration schema,
  scheduler, virtual-Z and rejection rules.
- `tests/test_p108_ashn_b_pass.exe` — two-B SU(4)/named-gate synthesis.
- `tests/test_p109_ashn_single_qubit.exe` — PMW-4, merging, phase across B.
- `tests/test_p110_ashn_lowering.exe` and CTest `ashn_lowering_validation` —
  independent NumPy/SciPy DOP853 end-to-end rotating/lab validation
  (`tests/fixtures/p110_ashn_lowering.json`).
- Python `demo/suqu-experiment/tests/test_suqu_ashn.py` and
  `test_qcis.py` — namespace, format/target dispatch, AshN calibration and
  decoding, QCIS compatibility.
- Benchmark record:
  [`benchmark/results/ashn-compilation-2026-12-21/ashn_compilation.md`](../demo/suqu-experiment/benchmark/results/ashn-compilation-2026-12-21/ashn_compilation.md).
