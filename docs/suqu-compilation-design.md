# Suqu compilation model: formats, abstract gates, instruction sets, and targets

This document is the design contract for how Suqu turns input programs into
IR v1. It separates **input formats**, **abstract gates**, **instruction
sets**, **calibration tables**, and **compilation passes**, and it places the
QCIS and AshN implementations inside that structure.

It is a design document, not a description of code that already exists. Today
the QCIS implementation is a single vertical slice (`qcis.ml`,
`calibration.ml`, `pulse_schedule.ml`, `qcis_compile.ml`, `qcis_multi.ml`,
`suquc --qcis`). That slice is the first target of this model and must migrate
to it without changing the numerical contract or the IR v1 engine.

## 1. Normative rules

These rules define correctness for the architecture:

1. **A format is syntax, not physics.** A parser turns text or JSON into named
   operations with line/source locations and parameters. It enforces the
   grammar of that format, but it does not decide whether a gate is physically
   realizable, what its pulse duration is, or which channels it occupies.
2. **An instruction set belongs to a physical implementation family.** It
   defines native operation names and their physical meaning, legality rules,
   calibration schema, frame/virtual-Z conventions, scheduling channels, and
   lowering to IR v1. QCIS belongs to the USTC/Zuchongzhi-style family; AshN
   belongs to the AshN family. Neither extends the other.
3. **Abstract gates live above instruction sets.** They specify exact
   unitaries (or abstract measurement/barrier operations) without assuming a
   physical realization. An abstract `X` is a unitary; it is not a QCIS `X`
   pulse and not an AshN pulse.
4. **Compilation is a sequence of passes over a mixed circuit.** A pass rewrites
   some operations into physical operations of the target instruction set and
   may leave other operations abstract. Compilation is complete only when no
   abstract gates remain and every remaining physical operation belongs to the
   requested target instruction set.
5. **Unfinished compilation never reaches IR or the scheduler.** If an abstract
   gate remains, or a physical gate belongs to another instruction set and no
   pass can lift or decompose it, compilation fails and names the offending
   operations. It must not emit a program the engine cannot interpret.
6. **Names are scoped.** A bare `B` is ambiguous: it is a QCIS barrier and an
   AshN two-qubit gate. Operations are qualified as, for example,
   `Qcis.Barrier` and `Ashn.B`.
7. **Calibration is per instruction set and per device instance.** Shared
   envelope/waveform primitives may be reused, but QCIS fields (`pi`,
   `pi_half`, coupler flux) are not AshN fields (`g`, B pulse controls, AshN
   single-qubit pulses), and one table cannot pretend to describe both.
8. **No IR v1 or engine change is required for this model.** QCIS already
   lowers to existing IR v1 operations; AshN lowering must do the same (for
   example `Hamiltonian.build`, literal matrices, `KroneckerProduct`,
   `Evolve`, `ApplyMatrix`, `Expectation`, `StoreResult`).
9. **Numerical correctness is checked against independent references.** Golden
   values in this layer come from independent NumPy/SciPy programs, never from
   QuTiP or pysuqu, and never from the engine being tested.

### 1.1 Source layout

The OCaml library is grouped by ownership so a module's directory tells which
layer it belongs to:

- `suqu/lib/compiler/` — shared compilation model and infrastructure:
  `Compilation` (mixed operations, passes, completion checks), `Target` and
  `Pipeline` (the common target interface and registry), `Linalg` (shared
  exact complex/real matrix and SU(2) arithmetic), `Kak` (the shared
  two-qubit KAK/Weyl canonicalizer used by every target), `Json_schema`
  (strict shared JSON field parsing), `Ir_emit` (shared IR v1 builders and
  labels), `Calibration_common`, `Pulse_schedule_core`, and `Suqu_json`.
- `suqu/lib/qcis/` — everything QCIS-owned: `Qcis`, `Qcis_format`,
  `Calibration`, `Pulse_schedule`, `Qcis_lowering`, `Qcis_compile`,
  `Qcis_multi`, `Qcis_synth`, and `Qcis_target` (the `Target.S` adapter).
- `suqu/lib/ashn/` — everything AshN-owned: `Ashn`, `Ashn_model`,
  `Ashn_calibration`, `Ashn_schedule`, and `Ashn_target` (the `Target.S`
  adapter).

Each target directory exposes a small adapter satisfying `Target.S`
(`id`, `description`, `passes`, `resolve`, `target`), so `Pipeline` and
`suquc` treat QCIS and AshN uniformly through the same interface.

## 2. The `suqu` namespace

`suqu` is the umbrella namespace for the compiler front end. It contains
multiple formats, instruction sets, abstract operations, and passes. QCIS and
AshN are siblings in that namespace; neither is the namespace root.

Examples of qualified names:

| Layer | Qualified name | Meaning |
| --- | --- | --- |
| Abstract | `Abstract.U3(theta, phi, lambda)` | exact single-qubit SU(2) unitary |
| Abstract | `Abstract.Weil(a, b, c)` | exact two-qubit Weyl-chamber unitary |
| Abstract | `Abstract.Measure(qubits)` | measurement obligation |
| QCIS target | `Qcis.X2P`, `Qcis.CZ`, `Qcis.Barrier`, `Qcis.Measure` | QCIS physical operations |
| AshN target | `Ashn.B`, `Ashn.PiHalf(phase)`, `Ashn.AshN(...)` | AshN physical operations |

At the OCaml level this is an umbrella module/library namespace whose
children implement the shared model and the individual formats and instruction
sets. At the CLI level, format and target are separate choices:

```text
suquc --format qcis --target qcis --calibration qcis.json program.qcis
suquc --format suqu-json --target ashn --calibration ashn.json program.json
```

The existing `--qcis` switch is a compatibility alias for
`--format qcis --target qcis`. It must not remain the only way to select
either side. Calibration files are target-specific; a target that does not
need a calibration table is allowed, but a target that does must reject a
missing or foreign table.

## 3. Layers and data flow

```text
input text/JSON
      │  format parser (syntax only)
      ▼
named program  ──resolve──►  mixed circuit
                                  │
                     pass 1 (target synthesis rules)
                                  │   physical + abstract
                                  ▼
                     pass 2 ... other target/abstract passes
                                  │
                                  ▼
                     target physical circuit
                       (no abstract ops, one target ISA)
                                  │  target scheduler
                                  ▼
                     timed physical operations
                                  │  target IR lowering
                                  ▼
                       IR v1 JSON program
                                  │
                                  ▼
                         C++ numerical engine
```

Each boundary has one owner:

- **Format** owns grammar, tokenization, comments, line numbers, and the
  syntactic shape of operations. It may preserve unknown gate names as named
  operations so that resolution can produce a useful instruction-set error.
- **Resolver** maps a named operation to an abstract operation or to a
  physical operation of a named instruction set. It is the only place where a
  name such as `CZ` acquires semantics.
- **Pass** owns rewriting and synthesis. It matches operations it knows and
  emits physical target operations plus, where its design requires it,
  remaining abstract operations.
- **Instruction set** owns physical operation semantics, calibration
  validation, legality, channel/timing model, and IR lowering.
- **Scheduler** runs only on a completed target-physical circuit. It computes
  durations, blocks, channel occupancy, drive phases/frames, and virtual-Z
  bookkeeping.
- **IR lowering** emits only existing IR v1 operations and existing result
  envelopes.

## 4. Formats

A format is one accepted input language. It is not an instruction set. Two
formats may be used with any target if their gates can be resolved to abstract
operations or to physical operations that a pass can handle.

The QCIS text format is the existing line-oriented syntax (`gate=...` in the
broader QCIS family, and the current subset `X`, `Y`, `X2P`, `X2M`, `Y2P`,
`Y2M`, `CZ`, `I`, `B`, `M` in this project). Its grammar includes structural
constructs that are specific to the format, such as the `B` barrier line and
terminal `M` line. Those are syntax; whether a program is legal for the QCIS
*instruction set* (for example, that measurement is terminal and isolated in
its block) is a QCIS-target legality rule. A future format may allow
mid-circuit measurement or a different barrier spelling and still target the
QCIS instruction set only if the QCIS lowering supports that program; if it
does not, the target reports the unsupported construct rather than the parser
pretending it is a syntax error.

A format may be target-specific in vocabulary. The QCIS text format cannot
spell an AshN `B` gate because in that grammar `B` is a barrier; that is a
property of the format, not a restriction on the AshN instruction set.
Conversely, a QCIS-format program containing a `CZ` can be compiled either to
target `qcis` (native) or to target `ashn` (decomposed through its abstract
semantics), because the format does not choose the target.

To compile arbitrary abstract gates through the CLI, at least one
abstract-capable format is needed. The selected minimal format is a
`suqu-json` document whose operations use qualified abstract names
(`Abstract.U3`, `Abstract.Weil`, `Abstract.Measure`, `Abstract.Barrier`) and
which is parsed by a format module with no target knowledge. It is a future
format, not a replacement for QCIS syntax.

## 5. Abstract gate layer

Abstract operations have exact semantics and no calibration, duration, or
pulse shape. They are the shared vocabulary that passes consume and produce.

### 5.1 Single-qubit abstract operations

The canonical single-qubit operation is `U3(theta, phi, lambda)` (or an
equivalent explicit `SU2` matrix operation with a determinant-one convention).
Named gates (`X`, `Y`, `Z`, `H`, `S`, `T`, `RX(angle)`, `RY(angle)`,
`RZ(angle)`) are exact aliases with fixed matrices. Only the canonical
representation is required in the internal mixed circuit; aliases are resolved
at the format/materialization boundary.

Global phase is tracked as an explicit convention or discarded consistently:
two unitaries that differ only by a global phase implement the same quantum
operation for measurement probabilities and process fidelities. Any pass that
emits a literal matrix must document whether it preserves or ignores that
phase; unitary equivalence tests compare up to global phase unless they
explicitly test a phase-sensitive construction.

### 5.2 Two-qubit abstract operations

The canonical two-qubit representation is the KAK/Weyl coordinate form

```text
U = λ (K1 ⊗ K2) U_W(a, b, c) (K3 ⊗ K4),   λ ∈ {1, i}
U_W(a, b, c) = exp[i (a XX + b YY + c ZZ)]
```

with `K_i ∈ SU(2)` and `(a, b, c)` in the Weyl chamber. An abstract operation
may be supplied as a raw `SU4` matrix, as `Weil(a, b, c)`, or as a named gate
(`CZ`, `iSWAP`, `SWAP`, `CNOT`, `B`, etc.). Raw matrices are canonicalized by
the KAK library before target synthesis; named gates are exact aliases. The
Weyl-chamber convention, Pauli sign, global phase, and chamber boundary rules
are pinned by independent fixtures before any synthesis logic depends on
them.

This form is also the bridge between target passes: a QCIS-native two-qubit
gate such as `CZ` has a known abstract unitary, so target `ashn` can compile
it by lifting to the same canonical form and decomposing it; target `qcis`
can keep it native.

### 5.3 Non-unitary abstract operations

`Abstract.Measure`, `Abstract.Barrier`, and `Abstract.Idle` carry the
non-unitary compilation obligations. In the first version, measurement is
terminal for the targets that require it; an abstract mid-circuit measurement
may be parsed by a future format, but a target that cannot implement or defer
it must reject it rather than silently move it. Reset and classical
feed-forward are outside this layer's first version.

## 6. Instruction sets

An instruction set (ISA) is not a file format and not merely a list of gate
names. It is a target profile with all of the following:

- an identifier and the physical implementation family it describes;
- its native physical operation vocabulary, including parameter names, units,
  frame conventions, and allowed ranges;
- a strict calibration table schema and validation rules for a concrete
  device instance;
- physical legality rules (terminal measurement, pair support, channel
  conflicts, truncation/leakage assumptions);
- a scheduling model: channel kinds, block/barrier semantics, pulse
  durations, local synchronization, drive phases and virtual-Z conventions;
- the lowering from its physical operations to existing IR v1 operations.

The ISA describes a family of devices, not one chip. The calibration table
selects a concrete device (qubit names, mode indices, pair couplings, pulse
calibrations). "QCIS on Zuchongzhi-style hardware" is one ISA; a different
chip with the same native operations and calibration schema uses the same ISA
with another calibration table.

### 6.1 QCIS instruction set

The QCIS target stays faithful to the USTC/Zuchongzhi instruction model
already implemented in this project. Its native operation vocabulary is the
v1 subset: single-qubit calibrated pulses `X`, `Y`, `X2P`, `X2M`, `Y2P`,
`Y2M`, two-qubit `CZ` on calibrated couplers, `Idle`, `Barrier`, and terminal
`Measure`. Its calibration fields are the existing qubit fields (`mode`,
`f01_ghz`, `anharmonicity_ghz`, `pi`, `pi_half`), coupler fields (`qubits`,
`target_mode`, `flux`), and readout metadata.

QCIS is not extended with AshN gates, AshN `B`, or AshN calibration fields.
If an abstract program targets QCIS, the QCIS target pass must decompose
abstract single-qubit SU(2) into the QCIS pulse alphabet plus the ISA's
virtual-Z convention, and decompose abstract two-qubit unitaries into QCIS
native `CZ` plus single-qubit operations. Any abstract operation that cannot
be realized within this model is rejected as untargetable with a specific
reason.

Virtual-Z remains instruction-set bookkeeping, not a physical pulse and not an
IR operation. The existing QCIS phase conventions and P96 numerical fixtures
are the regression contract during the refactor.

### 6.2 AshN instruction set

AshN is the second target and the reason for separating this model from QCIS.
Its physical model is the paper's two-qubit rotating-frame Hamiltonian
(`Nature Physics` 21, 1489–1496 (2025), equation (1)):

```text
H = Δ (ZI + IZ)/2 + g (XX + YY)/2 + Ω1 XI/2 + Ω2 IX/2
```

with tunable exchange coupling `g(ωc)`, local drive amplitudes `Ω1,2` and
detuning `Δ`. The native two-qubit family is the AshN gate: evolve under
`H` for a calibrated duration `τ` with controls `(Ω1, Ω2, Δ)`, producing a
unitary locally equivalent to `U_W(a, b, c)`. The paper's B gate is the
specific native point at `(a, b, c) = (π/4, π/8, 0)`, generated with one
qubit driven (`Ω1 ≈ 2.238 g`, `Ω2 = 0`, `Δ = 0`, `g = π/(2τ)`); the paper's
reference calibration has `g/2π = 6.25 MHz` and `τ = 40 ns` for B, with
Table 1 spanning `τ = 20–70 ns`. These are physical-model conventions, not
abstract-gate definitions, and are pinned by independent fixtures.

AshN also needs a physical single-qubit layer. The paper uses PMW-4 (four
`π/2` microwave pulses with analytically chosen phases, reducible to three
with a `π` pulse) when a phase gate must act in the presence of general
two-qubit evolution, because ordinary virtual-Z does not propagate through an
arbitrary two-qubit gate. In this compilation model, an AshN pass may leave
abstract single-qubit `SU2` operations in its hybrid output; a subsequent
single-qubit pass lowers them to AshN physical pulses (or to another declared
single-qubit implementation when the target supports it). Naive virtual-Z
rotation must not be silently moved across an AshN two-qubit pulse; if the
target cannot lower such a placement with physical phases, compilation must
reject it.

### 6.3 Calibration split

`Calibration` is split into shared envelope primitives (shape, duration,
peak amplitude, sigma, DRAG) and target-specific tables/validators:

- a QCIS calibration table describes qubits, couplers, readout, and QCIS
  pulse envelopes;
- an AshN calibration table describes qubit/pair physical parameters,
  exchange coupling `g`, resonant conditions, B/AshN pulse calibration, and
  AshN single-qubit pulse calibration.

An AshN calibration file must not be accepted by the QCIS target, and vice
versa. Common validation errors (wrong shape, non-finite values, duplicate
names, unknown references) may share helpers, but the schemas and semantics
remain distinct.

## 7. Mixed circuits and compilation passes

The compiler's internal circuit represents each operation as one of:

```text
Abstract of abstract_op
Physical of isa_id * physical_op
```

The program also retains source locations and enough structural information
for scheduling (barriers, measurement, idle/delay). A **mixed circuit** may
contain both variants.

A **compilation pass** is a named rewrite step tagged with the target ISA it
belongs to, or untagged for a shared/abstract pass. Its contract is a rewrite
relation:

- it rewrites the operations it owns (abstract gates, or physical operations
  of a source ISA when it is a lifting pass);
- it emits physical operations of its target ISA and/or abstract operations
  that a later pass must rewrite;
- it never changes the meaning of operations it does not own;
- it must terminate: each pass either reduces a well-founded measure (for
  example the set/number of abstract gates it consumes) or declares that its
  rules are one-shot and cannot be re-run infinitely.

Because a pass can produce physical plus abstract operations, the expected
AshN output of an arbitrary `SU(4)` is a hybrid: two physical `Ashn.B` gates
(with explicit `Ashn` convention) plus abstract single-qubit `SU2` operations
sandwiched between them. The following single-qubit pass turns those
abstract operations into physical AshN pulses (or, if the target's single
qubit layer is provided by another implementation, into that implementation).
At no point is the intermediate hybrid program handed to the scheduler or the
engine.

Compilation completes when:

1. every operation is `Physical` (no `Abstract` remains);
2. every physical operation belongs to the requested target ISA;
3. the target ISA's legality checks pass (for example terminal measurement,
   supported pair/coupler, no crossing virtual-Z, calibration entries exist).

If a rule has no applicable decomposition, the compiler reports the abstract
operation (or foreign physical operation), its location, the requested
target, and the passes/ISA rules that were tried. It does not guess a nearby
gate or emit an abstract placeholder into IR.

Pass ordering is explicit and fixed per target: `Target.S.passes` is the
authoritative ordered list, and `Pipeline` runs exactly that list in order
(filtering only passes tagged for another ISA). There is no dependency
inference or hidden global schedule; a shared abstract pass (for example
SU(4) to KAK form) is listed explicitly before target synthesis in the
target's pass list. Adding a target adds its pass list without modifying
unrelated formats or targets.

## 8. AshN compilation strategy

The first AshN implementation is deliberately B-gate based. This follows the
paper's observation that the single calibrated B gate is a uniform, simpler
native primitive and that any `SU(4)` needs only two applications of B plus
single-qubit operations, while native arbitrary AshN calibration is
expensive and paper Table 1 already shows its control parameters vary across
the chamber.

### 8.1 B-gate path (first)

1. **Canonicalize** an abstract single-qubit operation to SU(2) and an
   abstract two-qubit operation to KAK/Weyl form.
2. **Synthesize** arbitrary `SU(4)` as two physical B gates with local
   single-qubit operations using exact synthesis rules (the paper's Fig. 4b
   and its references), leaving those local single-qubit operations abstract
   in the hybrid result.
3. **Lower single-qubit SU(2)** to AshN physical single-qubit pulses using
   the calibrated PMW-4/π-pulse decomposition, respecting the no-naive-
   virtual-Z-crossing rule.
4. **Lower physical AshN operations** to IR v1 using the calibrated AshN
   physical model. The first model is the effective pair model of equation
   (1), with the pair's calibrated `g`, drive amplitudes, detuning, and pulse
   duration; a later physical model may use the tunable-coupler transmon
   Hamiltonian to include flux tuning and leakage explicitly. The effective
   model must state its truncation/leakage assumptions, and separate fixtures
   must check truncation and rotating/lab agreement.

The B gate is a calibrated physical instruction (`Ashn.B`), not an abstract
gate. Its calibration entry supplies the calibrated `g`, `τ`, `Ω1`, `Ω2`,
`Δ`, envelope/timing and phase convention for that device pair. The compiler
verifies calibration consistency against the AshN model (including the
characteristic relation for the B point) rather than silently accepting
arbitrary labels.

### 8.2 Native arbitrary AshN (later)

A parameterized native AshN instruction may be added later as
`Ashn.AshN` with control parameters `(Ω1, Ω2, Δ, τ)` and a calibrated `g`.
Using it for arbitrary abstract Weyl coordinates requires the paper's
control-synthesis rule (Weyl coordinates to controls for fixed `g`), which
must be implemented independently and validated against equation (1) before
it becomes a target pass. The B-gate path does not depend on that solver and
is therefore the first deliverable.

The effective pair model is also the first validation model; a tuned-coupler
physical model using transmon modes, flux-tuned resonance, and leakage is a
later extension, not a prerequisite for the B-gate compilation contract.

## 9. Validation and fixtures

Validation is numerical and independent at every layer:

- **Abstract/KAK:** random SU(4) and named gates reconstruct to the original
  unitary up to global phase to machine-precision tolerance; Weyl chamber
  boundaries and degenerate local gates have a documented tolerance policy.
- **AshN equation (1):** independent NumPy/SciPy matrix exponentials or
  high-accuracy ODE integration (`rtol=1e-12`, `atol=1e-14`) generate the
  reference unitary for the B point, random controls, and Table 1-like
  parameter sets. The engine/compiler is compared by state propagation and
  4×4 propagators assembled from four basis-state runs, residuals, and
  orthogonality checks.
- **B synthesis:** two-B decompositions of random SU(4) and the paper's
  representative gates reconstruct to tolerance; the hybrid result contains
  no abstract gate only after the single-qubit pass.
- **Scheduling/frames:** lab and rotating frames agree within a stated
  tolerance for the AshN model, just as the QCIS coupled lab/rotating test
  does; truncation/leakage tests state how levels are truncated and what
  probabilities can deviate from one.
- **QCIS regression:** existing P96 fixtures and `--qcis` outputs remain the
  contract during the split; any changed error text must still be
  line-numbered and tested, and numerical results must not move.
- **Test registration:** every new fixture is generated by a checked-in
  script under `scripts/`, validated by `scripts/audit_fixtures.py`, and
  exercised by OCaml tests and/or a CTest entry. Docs are updated in the same
  change as the behavior they describe.

## 10. Migration of the current QCIS code

The existing code stays correct while it is split:

1. Introduce the shared compilation types and pass interface in the `suqu`
   namespace.
2. Split `qcis.ml` into the QCIS text format parser and the QCIS instruction
   set/resolver (gate names, phases, legality). The format returns named
   operations; the instruction set supplies semantics.
3. Split `calibration.ml` into shared envelope primitives and the QCIS
   calibration table; keep the existing JSON accepted and validated exactly.
4. Generalize `pulse_schedule.ml` so the block/channel/duration engine is
   shared, while QCIS supplies gate phases, durations, coupler handling, and
   measurement legality.
5. Route the existing `--qcis` path through the new target pipeline as
   `format=qcis, target=qcis`; retain `--qcis` as an alias. Compare against
   all P96 QCIS fixtures before and after the migration.
6. Only then add `suqu-json` (abstract input), AshN calibration/ISA/passes,
   and the AshN IR lowering.

No step in the migration requires a new IR v1 operation or an engine change.
If a proposed lowering cannot express a physical operation with existing IR
operations, the design must be revisited before adding an operation, rather
than leaking an abstract gate into the engine.

## 11. Non-goals and open questions

Non-goals for this design's first implementation:

- mid-circuit measurement, classical feed-forward, reset, and control flow;
- extending the QCIS instruction set with non-QCIS gates;
- native arbitrary AshN control synthesis in the first B-gate pass;
- a full flux-tuned tunable-coupler calibration and leakage model in the
  first AshN effective-model lowering;
- compiler optimization beyond exact decomposition, scheduling, and frame
  conversion;
- changing the numerical engine or IR v1.

Open questions to resolve during implementation:

- the exact canonical internal single-qubit parameterization (`U3` angles
  versus an explicit `SU2` matrix) and where global phase is represented;
- which concrete AshN single-qubit pulse names/parameters form the native
  AshN ISA surface, and whether PMW-4 is a pass detail or part of the
  instruction vocabulary;
- the first `suqu-json` schema and whether it uses abstract gate names only
  or also explicit physical target operations;
- whether target selection can be automatic when a program has no target
  preference and multiple ISAs can realize it (the initial design requires an
  explicit target or a documented default).
