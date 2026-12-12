(** Circuit topology helpers: element matrices -> energy matrices.

    This is the OCaml side of the P1 port of [pysuqu]/circuit.py.  It takes the
    classical element matrices of a {!Ast.circuit_spec} — capacitance,
    inductance and resistance in SI units, as real [float array array] over the
    circuit's nodes (a handful of them) — and produces [E_C], [E_L] and
    [E_J^{(0)}] on the retained nodes, together with the projected flux and
    junction-asymmetry inputs.

    Nothing here is on the numerical hot path: these matrices become literal
    operands in the emitted IR, and the quantum operators built from them are
    evaluated by the C++ engine.  The dense real matrix routines used for the
    conversion are helper functions of
    {!convert_elements_to_energy_matrices} and stay private to this module. *)

val build_retain_nodes : int list -> int list
(** [build_retain_nodes struct_] is one retained node index per structure
    element, in structure order: a grounded element ([1]) keeps its single
    node, a floating element ([2]) keeps the first node of its pair. *)

val assemble_s_matrix : int list -> float array array
(** [assemble_s_matrix struct_] is the block-diagonal congruence matrix [S] of
    the structure, with [[1]] -> [[1]] and [[2]] -> [[1; -1]; [1; 1]] blocks. *)

(** Flux / junction-ratio input that preserves the scalar/vector/matrix
    distinction made by the Python helpers. *)
type transformed_input =
  | Scalar of float
  | Vector of float array
  | Matrix of float array array

val project_transformed_flux :
  transformed_input -> int array -> int list -> transformed_input
(** Project a flux input onto the retained nodes: a scalar broadcasts to a
    vector, a vector is copied, and a matrix keeps one entry per retained
    node - its diagonal entry for a grounded element, the neighbouring
    off-diagonal entry [(row, row + 1)] for a floating pair - as a diagonal
    matrix in retained-node order. *)

val project_transformed_junction_ratio :
  transformed_input -> int array -> int list -> transformed_input
(** As {!project_transformed_flux}, except that a scalar or vector passes
    through unchanged. *)

val transformed_input_of_spec :
  structure:int array -> float array array -> transformed_input
(** Convert the matrix-only [circuit_spec] representation to a transformed
    input: an empty input ([||] or [[|[||]|]]) is the empty vector, [[x]] is a
    scalar, and one row with one entry per structure element is a vector;
    anything else stays a {!Matrix}.  Callers holding a one-row full matrix
    must construct {!Matrix} directly, since JSON alone cannot distinguish it
    from those conventions. *)

val convert_resistance_to_ej0 : float -> float
(** [convert_resistance_to_ej0 resis] is the Josephson energy, in joules, of
    the junction whose normal-state resistance is [resis] ohms. *)

val convert_elements_to_energy_matrices :
  float array array ->
  float array array ->
  float array array ->
  float array array ->
  int list ->
  int array ->
  Ast.maxwell_matrices * float array array * float array array * float array array
(** [convert_elements_to_energy_matrices capac induc resis s_matrix
    retain_nodes struct_] returns [(maxwell, ec, el, ej0)]: the Maxwell
    capacitance and inductance matrices ([maxwell.capac] is [-C] with the row
    sums on the diagonal, [maxwell.induc] likewise for [-1/L]), and the
    charging, inductive and Josephson energy matrices on the retained nodes
    after the congruence transforms [S Ec S^T] and
    [(S^-1)^T El S^-1].  The energy matrices are in the engine's [2*pi*GHz]
    units ([E / hbar / 1e9]), which is what the IR operands carry. *)

val transmon_effective_capacitance_from_ec : float array array -> float
(** The transmon's total capacitance [e^2 / (2 Ec hbar 1e9)] in farads, from
    the [(0, 0)] entry of its charging-energy matrix in the engine's
    [2*pi*GHz] units; [Ec] must be positive and finite. *)

(** A drive-line coupling: one scalar term, or an inductive and a capacitive
    term together ([None] meaning "absent", not zero-invalid). *)
type drive_coupling =
  | Coupling of float option
  | Coupling_pair of float option * float option

val _normalize_drive_couplings : drive_coupling -> string -> float * float
(** [(inductive_h, capacitive_f)] in SI units for a coupling and a
    [couple_type] string ([induc], [capac], [inducap], [capinduc], …,
    case-insensitive and tolerant of [_], [-] and [+]).  Raises
    [Invalid_argument] when the coupling shape does not fit the type name. *)

val estimate_drive_line_t1_ns :
  qubit_frequency_ghz:float ->
  couple_term:drive_coupling ->
  couple_type:string ->
  ?ec:float array array ->
  ?effective_capacitance_f:float option ->
  ?line_impedance_ohm:float ->
  unit ->
  float
(** [estimate_drive_line_t1_ns ~qubit_frequency_ghz ~couple_term ~couple_type
    ?ec ?effective_capacitance_f ?line_impedance_ohm ()] is the drive-line
    limited [T1] in nanoseconds, combining the inductive and capacitive
    Purcell rates of the coupling; [infinity] when neither term is present.
    One of [ec] or [effective_capacitance_f] is required, the impedance
    defaults to [50.0] ohms, and the frequency and impedance must be positive.
*)
