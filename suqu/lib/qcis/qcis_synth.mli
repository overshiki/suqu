(** QCIS target compilation: exact synthesis of abstract circuits into
    QCIS native pulses, native CZ, and virtual-Z phase bookkeeping.

    Ideal QCIS native pulse convention used throughout the synthesis
    fixtures: a pulse of area [alpha] rad and drive phase [phi] is
    [exp(+i alpha/2 (sin phi X + cos phi Y))]. [X]/[Y] have [alpha=pi],
    [X2P]/[X2M]/[Y2P]/[Y2M] have [alpha=pi/2] and base phases
    [0, pi, pi/2, -pi/2] respectively (native [Y] uses pi/2). Native [CZ] is
    [diag(1,1,1,-1)] (global phase irrelevant). Global phases
    are unobservable and ignored. *)

type pulse = {
  gate : Qcis.gate;
  phase_rad : float;
}

val native_pulse_matrix : Qcis.gate -> phase_rad:float -> Compilation.matrix
(** Ideal matrix of one native QCIS pulse with the supplied total drive phase. *)

val pulses_of_unitary : Compilation.matrix -> pulse list
(** Exact three-pulse [X2P, X, X2P] synthesis of a single-qubit unitary
    (up to global phase). Raises [Compilation.Invalid_unitary] for a
    non-unitary or non-2x2 matrix. *)

val pass : Compilation.pass
(** Rewrite every abstract operation in a mixed program into physical
    [qcis] operations. Produces native gates with a
    [drive_phase_rad] parameter, pair-targeted [CZ] physical operations,
    and explicit barrier separation. Already-physical programs are returned
    unchanged. Raises [Frontend.Input_error] when the QCIS model cannot
    realize an abstract operation. *)

val of_compilation_program :
  ?find_coupler:(string -> string -> string option) ->
  Compilation.program ->
  Qcis.program * Pulse_schedule.virtual_z_op list
(** Convert a completed physical QCIS program to a resolved [Qcis.program]
    plus the virtual-Z sequence that realizes synthesized drive phases.
    A physical [CZ] with two qubit targets is resolved through
    [find_coupler]; a physical [CZ] with one coupler target is kept. *)

val synthesize_single : Compilation.single_qubit -> pulse list
val synthesize_two_qubit :
  left:string -> right:string -> Compilation.two_qubit -> Compilation.physical_op list
(** Low-level helpers exposed for tests and later passes. *)
