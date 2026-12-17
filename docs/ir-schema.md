# Suqu Numerical IR Contract (version 1)

The OCaml `suquc` compiler emits a JSON program for the C++20 numerical
engine. This document defines the **target contract** for that interface.
Unless a milestone is explicitly marked implemented in `ROADMAP.md`, an
operation may be defined here before the C++ engine supports it. The engine
must reject an unsupported operation with a nonzero exit status and a clear
error; it must not silently ignore it.

## 1. Top-level object and operation indices

```json
{
  "version": 1,
  "operations": [ ... ]
}
```

- `version` must be the integer `1`.
- `operations` is an ordered array of operation objects.
- Every operation has an `index` equal to its zero-based array position.
- Every operation produces one value in its slot, including `store_result`.
- An operand index must refer to an earlier operation. Self references,
  forward references, negative indices, and out-of-range indices are invalid.
- Unless stated otherwise, operations do not mutate their operands.

The IR is a sequence of pure numerical instructions, not a Python object
serialization or an arbitrary expression language.

## 2. Complex values and arrays

A complex scalar is encoded as an object:

```json
{ "re": 0.0, "im": -1.0 }
```

A real JSON number is shorthand for `{ "re": number, "im": 0 }`. The compiler
uses this shorthand when the imaginary part is zero and the explicit object
form for non-real values. `re` and `im` must be finite JSON numbers; integer
JSON numbers are accepted. NaN and infinity are not valid IR scalars.

A complex matrix is an array of row arrays of complex scalars:

```json
[
  [ { "re": 1, "im": 0 }, { "re": 0, "im": 0.5 } ],
  [ 0, 2 ]
]
```

All rows must have equal length. The empty matrix `[]` has shape `0 x 0`.
Matrices use row-major JSON order. A complex vector is an array of complex
scalars; it is a one-dimensional ket, not an `N x 1` matrix. Vectors are not
accepted where the contract requires a matrix. No sparse encoding is defined
in version 1.

Unless stated otherwise, matrix addition and multiplication require matching
inner dimensions, and no broadcasting is performed.

## 3. Units and numerical conventions

The compiler currently constructs circuit energies \(E_C\), \(E_L\), and
\(E_J\) in `2*pi*GHz`. This is the unit convention of the `pysuqu` model:
angular-frequency coefficients divided by `1e9`, not bare GHz. Thus, for an
energy coefficient \(E\) in `2*pi*GHz`, a transition frequency in GHz is
obtained from an energy difference \(\Delta E\) by:

```text
frequency_GHz = (E1 - E0) / (2*pi)
anharmonicity_GHz = (E2 - E0) / (2*pi) - 2 * f01_GHz
```

`diagonalize` returns the input matrix's coefficients without rescaling or
subtracting its ground-state value. Higher-level compiler operations or
fixtures that need relative levels or GHz must apply those conversions
explicitly. The IR does not attach hidden units to individual matrices; all
matrices within one Hamiltonian calculation must use the same convention.

Time points are in nanoseconds for the time-evolution contract. A Hamiltonian
in `2*pi*GHz` therefore produces phases with the conversion
`2*pi*GHz * ns = dimensionless radians`. Dynamics fixtures must state this
explicitly; no implicit Hz/radian conversion is permitted.

Operator coefficients and matrix entries are dimensionless unless their
containing Hamiltonian uses the energy convention above.

## 4. Single-mode operators and tensor order

A Fock mode of dimension `d` has basis `|0>, ..., |d-1>` and the following
operators:

```text
annihilation[a]:  a[n-1,n] = sqrt(n),             1 <= n < d
creation[a_dag]:  a_dag[n,n-1] = sqrt(n),         1 <= n < d
number:           number[n,n] = n,                0 <= n < d
phase:            a + a_dag
charge:           -i * (a - a_dag) / 2
identity:         identity[n,n] = 1
```

`number` means occupation \(a^\dagger a\); `charge` means the normalized
cooper-pair charge used by `pysuqu`, not occupation. `phase` is the normalized
phase \(a+a^\dagger\); additional model-specific phase/charge scale factors
must be represented by `scale` operations. The truncated Fock operators are
not assumed to satisfy the infinite-dimensional commutation relation at the
boundary.

`build_operator` takes `nlevel`, an array of **positive** mode dimensions, and
a zero-based `qubit_index` (more precisely, the mode index). It returns an
operator in the full tensor-product space:

```text
I(d0) ⊗ ... ⊗ I(d[index-1]) ⊗ A(d[index]) ⊗ ... ⊗ I(d[last])
```

For example, the normalized `charge` operator in dimension 2 is:

```json
[[0, { "re": 0, "im": 0.5 }],
 [{ "re": 0, "im": -0.5 }, 0]]
```

The full dimension is the product of all `nlevel` entries. A mode's local
basis is contiguous only after identities have been inserted by this rule.
The order is **leftmost/slowest varying**: subsystem 0 is the leftmost tensor
factor. The basis index for local occupations `(n0, ..., nk)` is:

```text
linear_index = sum_i n_i * product_{j=i+1..k} d_j
```

Equivalently, the last subsystem is fastest varying, matching NumPy/QuTiP's
left-to-right Kronecker convention. A single `build_operator` with
`nlevel: [d0, d1]` does not truncate its local operator to a different
post-product dimension; `truncate` performs that separately.

### Example: two-mode number operator

```json
{
  "op": "build_operator",
  "index": 0,
  "kind": "number",
  "nlevel": [2, 3],
  "qubit_index": 0
}
```

The result is `number(2) ⊗ identity(3)`, of shape `6 x 6`, with diagonal
entries `[0, 0, 0, 1, 1, 1]`.

## 5. Operation definitions

The following operations are part of the version 1 contract. `matrix` fields
use the encoding in section 2. `nlevel` and `new_nlevel` contain positive
integers and their product must be representable by the engine.

### `diagonalize`

```json
{ "op": "diagonalize", "index": 0,
  "matrix": [[1, 0], [0, 2]] }
```

Requires a square, finite, Hermitian complex matrix within the engine's stated
numerical tolerance. Eigenvalues are real and sorted in nondecreasing order.
Eigenvectors are returned as matrix columns; each column has unit Euclidean
norm. Degenerate eigenvectors are not uniquely defined. Eigenvector phases
are deterministic within a run but are not a cross-library golden-value
contract: tests must compare projectors, expectations, or align phases before
comparing eigenvectors. No ground-state subtraction or frequency conversion
is applied.

Result: `spectrum` with real `eigenvalues` and complex `eigenvectors`.

### `diagonalize_operand`

```json
{ "op": "diagonalize_operand", "index": 1, "matrix": 0 }
```

References an earlier complex matrix value instead of embedding a literal
matrix. It has exactly the same Hermitian validation, sorting, normalization,
and result semantics as `diagonalize`. This is how a constructed/truncated
Hamiltonian is diagonalized without duplicating its matrix in the IR.

### `eigenvectors` and `eigenvalues`

```json
{ "op": "eigenvectors", "index": 2, "spectrum": 0 }
{ "op": "eigenvalues", "index": 3, "spectrum": 0 }
```

Both consume an earlier `spectrum` value and return a dense complex matrix.
`eigenvectors` returns the eigenvectors as columns (the same matrix as the
spectrum's `eigenvectors` field), so a rotating-frame program can refer to the
eigenbasis without a branching construct. `eigenvalues` returns a square
diagonal matrix whose diagonal entries are the real sorted eigenvalues. A
non-spectrum operand is rejected.

### `adjoint`

```json
{ "op": "adjoint", "index": 4, "operand": 2 }
```

References an earlier matrix value (dense or sparse) and returns its dense
conjugate transpose. A non-matrix operand is rejected.

### `band`

```json
{ "op": "band", "index": 5, "operand": 3, "offset": 1 }
```

References an earlier matrix value and returns a dense matrix of the same
shape that keeps only the entries with `column - row == offset` and zeroes the
rest. `offset = 0` is the diagonal, positive offsets are superdiagonals and
negative offsets are subdiagonals. An offset outside
`[-(rows - 1), columns - 1]` is rejected. This is the projection that keeps
the resonant rotating-wave terms of a drive in the eigenbasis.

### `apply_matrix`

```json
{ "op": "apply_matrix", "index": 6, "operator": 0, "vector": [1, 0] }
```

References an earlier matrix value (`operator`) and a literal complex vector
(`vector`) and returns the vector `operator * vector`. The vector length must
equal the operator column count; a mismatch or a non-matrix operator is
rejected. The result is a `vector` value and may be consumed by
`evolve.initial_state_operand` or `gate_fidelity.basis_operands`.

### `analyze_spectrum`

```json
{ "op": "analyze_spectrum", "index": 2, "spectrum": 1 }
```

Requires a spectrum with at least three levels. For this single-transmon
workflow, the compiler requires one circuit mode and `trunc_ener_level >= 3`.
The result has `kind: "analysis"` and contains:

- `absolute_eigenvalues`: unchanged sorted spectrum coefficients in `2*pi*GHz`.
- `relative_eigenvalues`: each eigenvalue minus the ground-state eigenvalue.
- `f01_GHz`: `relative_eigenvalues[1] / (2*pi)`.
- `anharmonicity_GHz`: `(relative_eigenvalues[2] - 2*relative_eigenvalues[1]) / (2*pi)`.
- `eigenvectors`: the normalized complex eigenvectors in columns.

### `build_operator`

```json
{ "op": "build_operator", "index": 1,
  "kind": "charge", "nlevel": [5], "qubit_index": 0 }
```

`kind` is one of `number`, `phase`, `charge`, `creation`, `annihilation`, or
`identity`. See section 4 for exact definitions and tensor ordering.

Result: complex matrix.

### `identity`

```json
{ "op": "identity", "index": 2, "nlevel": [2, 3] }
```

Returns the identity on the full tensor-product space. `nlevel` must be
nonempty; its product determines the dimension.

Result: complex matrix.

### `kronecker_product`

```json
{ "op": "kronecker_product", "index": 3, "operands": [0, 1] }
```

Requires at least one matrix operand and returns their left-associative
Kronecker product in the given order. The operation is generic: it does not
infer or reorder subsystem labels. Use `build_operator` or `identity` when
constructing operators on named subsystems.

Result: complex matrix.

### `matmul`

```json
{ "op": "matmul", "index": 4, "operands": [2, 3] }
```

Requires at least one matrix operand. With one operand, returns a copy. With
multiple operands, returns the left-associative matrix product
`((A0 * A1) * A2) ...`. All adjacent dimensions must agree.

Result: complex matrix.

### `scale`

```json
{ "op": "scale", "index": 5,
  "operand": 4, "factor": { "re": 0, "im": -0.5 } }
```

Multiplies a matrix or vector by a complex scalar. `factor` accepts the real
number shorthand as well as the explicit complex encoding.

Result: same shape and value category as its operand.

### `add`

```json
{ "op": "add", "index": 6, "operands": [2, 3] }
```

Requires at least one operand. All operands must have the same category and
shape (all matrices or all vectors). With one operand, returns a copy. No
broadcasting is performed.

Result: same shape and value category as its operands.

### `truncate`

```json
{ "op": "truncate", "index": 7,
  "operand": 6,
  "old_nlevel": [10, 11],
  "new_nlevel": [3, 4] }
```

`old_nlevel` and `new_nlevel` must have equal, nonzero lengths and describe
the same subsystem order. Every `new_nlevel[i]` must satisfy
`1 <= new_nlevel[i] <= old_nlevel[i]`. For a matrix operand, its shape must
be `prod(old_nlevel) x prod(old_nlevel)`. For a vector operand, its length
must be `prod(old_nlevel)`.

Keep the Cartesian product of local indices
`0 <= n_i < new_nlevel[i]`, interpreted using the tensor order in section 4.
For a matrix, select both rows and columns with this index list, preserving
order. For a vector, select its entries. This is the leading-rectangular
subspace of the tensor-product basis, **not** an energy-based truncation.
Truncation happens after constructing products in the old space; it is not a
request to silently reduce the dimensions used by earlier operations.

Result: complex matrix or vector of the corresponding new dimensions.

### `coupling_metrics`

```json
{
  "op": "coupling_metrics", "index": 3,
  "spectrum": 1, "hamiltonian": 2,
  "nlevel": [3, 2, 3],
  "mode_labels": [[0,0,0],[0,0,1],[1,0,0],[0,1,0],[1,0,1],[0,0,2],[2,0,0]],
  "qc_labels": [[0,0,1],[0,1,0],[1,0,0]],
  "qq_labels": [[0,0,1],[1,0,0]]
}
```

Computes three-mode coupler metrics from a spectrum (operand) and the truncated
Hamiltonian matrix (operand). State identification finds, for each product-basis
label, the eigenvector with maximal `|overlap|^2` over the leading
`min(4*num_modes, num_levels)` eigenvectors; the overlap of a tensor-product
basis state `|label>` with eigenvector `i` is `|eigenvector[basis_index(label), i]|^2`.
Frequencies/anharmonicities use ground-relative eigenvalues divided by `2*pi`
(GHz). Couplings `qc_g`/`qq_g` use truncated-Hamiltonian matrix elements between
the tensor-basis states (divided by `2*pi`), and `qq_geff` uses the dispersive
formula. Result has `kind: "coupling_metrics"`, a `state_index` array, and a
`values` object. Mode labels follow the FGF1V1 convention (subsystem 0 leftmost).

### `evolve`

```json
{
  "op": "evolve", "index": 8,
  "static_hamiltonian": [[...]],
  "drive_operators": [[[...]]],
  "drive_samples": [[0, 0.1], [0, 0.2]],
  "time_points": [0, 10],
  "initial_state": null
}
```

Closed-system Schrödinger evolution `d|psi>/dt = -i H(t) |psi>` (implemented in
P5). The Hamiltonian and drive operators must be square matrices of equal
dimension. `drive_samples[i][j]` is the complex coefficient of
`drive_operators[i]` at `time_points[j]` (sample count and operator count must
match). Time points must be strictly increasing nanoseconds. `initial_state` is
a complex ket or `null`, where `null` means the lowest-eigenvalue eigenvector
of the static Hamiltonian. `initial_state_operand` is an optional reference to
an earlier `vector` value (for example the result of `apply_matrix`); it is
mutually exclusive with a literal `initial_state` and must have the dimension
of the static Hamiltonian. Drives are **sampled values linearly interpolated
in time** — arbitrary strings or code expressions are never evaluated.

The engine integrates with classic 4th-order Runge-Kutta, subdividing each
output interval into a fixed number of steps (currently 200), evaluating H(t)
by linear interpolation of the drive samples at each sub-step, and
renormalizing the ket at each output point to suppress drift. The result has
`kind: "evolution"` with `time_points` and `states` (an array of kets, one per
time point); it is not interchangeable with a matrix or spectrum operand.

### Compiler carrier/frame lowering (`suquc --drive`/`--gate`)

IR v1 has no carrier, frequency, or frame field: `drive_samples` are sampled
complex coefficients of the `drive_operators`/`drive_operands`, linearly
interpolated between time points. The `suquc --drive` and `--gate` input specs
add `carrier_ghz` (cyclic GHz, default `0` = baseband), `phase` (radians,
default `0`), and `frame` (`"lab"` default, or `"rotating"`). How they are
lowered to this IR:

- **Lab frame.** The compiler samples
  `Re[z(t) * exp(i*(2*pi*carrier_ghz*t + phase))]` on the waveform grid and
  emits one real `drive_samples` series on the charge operator. This is exact
  for the sampled-table IR, but a linear interpolant of the carrier requires
  at least **20 samples per carrier period**; the compiler rejects a coarser
  `sample_dt` and suggests the required `sample_dt` or `frame "rotating"`.
  Omitting the new fields reproduces the legacy complex baseband samples
  byte-for-byte.
- **Rotating frame.** The compiler emits the eigenbasis dataflow
  (`diagonalize_operand`, `eigenvalues`, `eigenvectors`, `adjoint`, `band`,
  `matmul`) to form `diag(E) - omega*K` (with `omega = 2*pi*carrier_ghz` and
  `K = 0..nlevel-1` in the single-mode eigenbasis), transforms the charge
  operator as `V^dag Q V`, keeps the nearest-level band (`band` offset `+1`
  and its adjoint), and emits a Hermitian `X/Y` quadrature pair driven by
  `0.5 * (I cos(phase) - D sin(phase))` and
  `-0.5 * (I sin(phase) + D cos(phase))` for a complex envelope `I + i D`.
  `phase` is therefore the virtual-Z rotation of the drive axis; the `0.5`
  is the rotating-wave factor. The program starts in the rotating-frame
  `|0>` and transforms the observable with the same eigenbasis. This is an
  RWA program: the neglected counter-rotating terms are
  `O(Omega / omega)`, while the lab frame above is exact. `frame "rotating"`
  requires a positive `carrier_ghz`. `--gate` rejects DRAG quadrature
  (`drag_coeff != 0`) in the rotating frame because its drive series is real.

For both frames `phase` shifts the RF phase/virtual-Z axis; in the lab frame
it is the carrier phase, and in the rotating frame it rotates the quadrature
coefficients of the envelope. Flux/baseband pulses with no carrier use the
lab sampled table directly and pay no carrier sampling cost.

**Open-system (Lindblad) evolution.** When `collapse_operators` (literal
matrices) and/or `collapse_operands` (references to earlier matrices) are
present, the engine integrates the Lindblad master equation
`d rho/dt = -i[H(t), rho] + sum_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho})`
from `rho0 = |psi0><psi0|` (the `initial_state` ket) with the same RK4 scheme,
projecting to Hermitian unit-trace density matrices each step. The result has
`kind: "density_evolution"` with `time_points` and `densities` (one complex
density matrix, as a matrix of scalars, per time point).

### `gate_fidelity`

```json
{
  "op": "gate_fidelity", "index": 9,
  "static_hamiltonian_operand": 0,
  "drive_operand": 1,
  "drive_samples": [0.0, 0.0],
  "time_points": [0, 10],
  "basis": [[1, 0], [0, 1]],
  "target_unitary": [[1, 0], [0, 1]],
  "phase_shift_rad": 0.0
}
```

Evolves the two computational basis kets under the static Hamiltonian and
drive and projects onto the 2-dimensional basis to report a `gate_metrics`
result (`process_fidelity`, `average_gate_fidelity`, `unitarity_error`,
`average_leakage`, `survival_probability`, leakage terms). `drive_samples` is
a flat list with one coefficient per time point. `basis` holds two literal
complex 2-dimensional kets; `basis_operands` is an optional list of exactly two
references to earlier `vector` values instead, and the two forms are mutually
exclusive. `phase_shift_rad` is an explicit diagonal phase shift in radians
applied to the projected block: after evolving the two basis kets and
projecting onto the 2-dimensional basis, the engine multiplies `raw[0][0]` and
`raw[1][1]` by `exp(i*phase_shift_rad)` before computing the metrics. The
engine has no frame or frequency interpretation; the compiler computes this
field.

`--gate` frame conventions:

- `frame: "lab"` (the default): `target_unitary` and the basis kets are in the
  static truncated basis of the emitted Hamiltonian, and the compiler sets
  `phase_shift_rad` to 0.
- `frame: "rotating"` with a positive `carrier_ghz`: the compiler shifts the
  static Hamiltonian to `H0 - omega*K` in its eigenbasis, transforms the drive
  into the nearest-level quadrature band and transforms the basis kets with
  the eigenbasis; `phase_shift_rad` is 0. `target_unitary` is the target
  expressed in the same computational basis (the two basis kets) evaluated in
  the rotating frame.
- legacy baseband `frame: "rotating"` (zero `carrier_ghz`): no rotating-frame
  program is built; the compiler sets
  `phase_shift_rad = 2*pi*f01_ghz*duration`, reproducing the historical
  free-precession diagonal correction. `f01_ghz` is a `--gate` input field,
  not an IR field.

### `expectation`

```json
{ "op": "expectation", "index": 9,
  "state": 8, "operator": 4 }
```

Computes `state^dagger * operator * state` with the complex inner product. For a
ket `state` the result is a complex scalar. For an `evolution` state the result
is a complex vector giving `<psi(t)| operator |psi(t)>` at each time point. The
state and operator dimensions must agree. A Hermitian `operator` yields a
negligible imaginary part but is not silently coerced to real.

Result: complex scalar (ket) or complex vector (evolution).

### `store_result`

```json
{ "op": "store_result", "index": 10,
  "label": "f01_GHz", "operand": 9 }
```

Stores a deep value copy/reference with value semantics under `label` in the
JSON result object. The operation's own slot contains the same value, so it
can be used by later operations. Labels must be unique within a program and
are JSON strings (the engine must escape them correctly). The compiler should
choose labels that state units, such as `f01_GHz` or `levels_2pi_GHz`.

Result: unchanged operand value; also emitted in the final result object.

## 6. Result encoding

Every stored result is a JSON object with a `kind` field:

```json
{ "kind": "matrix", "data": [[...]] }
{ "kind": "vector", "data": [...] }
{ "kind": "scalar", "data": { "re": 0.25, "im": 0 } }
{
  "kind": "spectrum",
  "eigenvalues": [0, 1],
  "eigenvectors": [[1, 0], [0, 1]]
}
```

`eigenvalues` are real numbers in nondecreasing order. `eigenvectors` uses
matrix encoding, with eigenvectors in columns. `matrix` and `vector` use the
complex scalar encoding from section 2. The `kind` field prevents a spectrum
from being mistaken for a matrix or a vector for a scalar.

The current P1/P2 implementation retains the legacy unwrapped result shape
while it is being migrated. This typed envelope is the contract to implement
before publishing IR results as stable API; it is not yet emitted by the
current C++ engine.

## 7. Validation and numerical comparison

The compiler validates structural IR invariants before serialization where
possible. The engine must validate all invariants again, including version,
indices, matrix shapes, tensor dimensions, finite scalars, and supported
operations. Invalid input is an error, never an implicit zero, identity, or
truncation.

Reference comparisons must state absolute and relative tolerances appropriate
to the scale of the values. Eigenvalues are compared after sorting;
eigenvectors are compared only after phase alignment or through projectors.
Complex values compare real and imaginary parts. Tests must not use the
Python repository's QuTiP stub to generate golden numerical outputs.

## 9. Scalability and Hilbert-space dimension limits

The engine uses two matrix representations. Intermediate operator terms
(`build_operator`, and the `scale`/`add`/`matmul`/`kronecker_product` chains
that form Hamiltonian powers) are **sparse**: phase, charge, creation,
annihilation, number, and identity operators are banded (O(d) nonzeros for a
d-mode subsystem, and O(d^k) for a k-th power, independent of the full d²
dense size). Stored results, the truncated Hamiltonian, the eigensolver input,
and `coupling_metrics` are **dense**.

Practical limits (measured on the reference machine, dense `SelfAdjointEigenSolver`):

| Truncated dimension `prod(nlevel)` | Representative system | Status |
|---|---|---|
| ≤ 18 (3-mode `[3,2,3]`) | F-G-F coupler, single/dual transmon | Fully supported; Hamiltonian + spectrum + coupling in ~1 s |
| ≤ ~1000 | 2-3 qubits, moderate truncation | Supported; eigensolver O(d³) dominates |
| ~1000–8000 | 3-4 qubits | Eigensolver-feasible but slow; workspace arithmetic stays sparse |
| > ~8000 | 4+ qubits, `[3,3,3,3]` → truncated 81 | Workspace arithmetic is sparse (fine), but the dense eigensolver and dense truncated Hamiltonian become the bottleneck. Not currently supported; a sparse/iterative eigensolver is future work. |

The workspace dimension `prod(nlevel[i] + 8)` is not a limit for operator
arithmetic (sparse), but the **truncated** dimension `prod(nlevel[i])` bounds
the dense eigensolver and the dense truncated-Hamiltonian memory (16·d² bytes).
Beyond truncated dimension ~8000 the dense eigensolver is impractical; beyond
~46000 it exceeds typical memory. These are guidance, not hard caps — the
engine validates only that dimensions are positive and products fit the
native index type.

A sparse-operator performance regression test (`sparse_operator_performance`)
asserts a three-mode `[11,10,11]`-workspace phase-power + eigensolver completes
well under the dense cost, guarding against accidental regression to dense
operator arithmetic.

## 10. `pysuqu` internal workspace and truncation

In `pysuqu` Eigen mode, the requested model truncation `nlevel` is not always
the dimension used to construct intermediate operators. For each mode, the
internal workspace is:

```text
workspace_nlevel[i] = nlevel[i] + 8
```

The Python model builds normalized operators and Hamiltonian terms in this
larger space, forms products and cosine-expansion terms there, and then calls
`truncate_hilbert_space` with the requested `nlevel`. Thus, for a requested
single-mode truncation of 3, the intermediate mode dimension is 11 before
truncation to 3. For multiple modes, every mode has its own `+8` workspace,
so the intermediate full dimension is the product of all `nlevel[i] + 8`.

The compiler must make this policy explicit: either construct the required
operators with workspace dimensions in `build_operator` and then emit
`truncate`, or use a documented higher-level operation with identical
semantics. Do not equate `build_operator.nlevel` with the final model
truncation. The IR's `old_nlevel` and `new_nlevel` fields record the exact
before/after dimensions; no implicit `+8` is performed by the engine.

This workspace policy applies to the Eigen-mode Hamiltonian assembly where
`pysuqu` uses it. Charge mode uses its own charge-basis construction and must
not be assigned the Eigen-mode workspace by assumption.

## 11. Compatibility and versioning

Version 1 is currently an internal, evolving contract while the roadmap is in
P1/P2. Changes to this document and the OCaml serialization must be made
together, with round-trip and negative tests. Once external consumers are
published, breaking changes to scalar encoding, operation meaning, operand
order, units, or result shape require a new IR version and an explicit
migration path. Unsupported versions and operations must fail cleanly.
