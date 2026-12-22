(** QCIS target compilation: exact synthesis of abstract circuits into
    QCIS native pulses, native CZ, and virtual-Z phase bookkeeping.

    Logical QCIS native pulse convention used throughout the synthesis
    fixtures: a pulse of area [alpha] rad and logical drive phase [phi] is
    [exp(-i alpha/2 (cos phi X + sin phi Y))], so phase 0 is X and pi/2 is
    Y. [X]/[Y] have [alpha=pi], [X2P]/[X2M]/[Y2P]/[Y2M] have [alpha=pi/2]
    and base phases [0, pi, pi/2, -pi/2] respectively (native [Y] uses pi/2).
    The physical rotating/lab lowerer applies a drive phase p as
    [exp(+i alpha/2 (sin p X + cos p Y))] in the computational basis, which
    coincides with the logical matrix at [p = -phi - pi/2]. Native [CZ] is
    [diag(1,1,1,-1)] (global phase irrelevant). Global phases
    are unobservable and ignored. *)

type pulse = {
  gate : Qcis.Gate.t;
  phase_rad : float;
}

val native_pulse_matrix : Qcis.Gate.t -> phase_rad:float -> Linalg.matrix
(** Logical matrix of one native QCIS pulse with the supplied logical drive
    phase (phase 0 is X, pi/2 is Y). *)

val pulses_of_unitary : Linalg.matrix -> pulse list
(** Exact three-pulse [X2P, X, X2P] synthesis of a single-qubit unitary
    (up to global phase). Raises [Linalg.Invalid_unitary] for a
    non-unitary or non-2x2 matrix. *)

val rotation_matrix : Qcis.Rotation.t -> Linalg.matrix
val native_pulses_of_rotation : Qcis.Rotation.t -> pulse list
val expand_rotations : Qcis.program -> Qcis.program * int array
(** Lower textual H/RX/RY/RXY instructions to calibrated native pulses with
    explicit barriers.  The returned array maps original instruction-boundary
    indices to expanded-program indices for virtual-Z remapping. *)

val resolve_cnot_coupler :
  Calibration.Table.t -> line:int -> control:string -> target:string -> Calibration.coupler
(** Resolve the unique calibrated coupler connecting a CNOT qubit pair;
    returns a line-qualified [Frontend.Input_error] when missing or ambiguous. *)

val expand_cnots :
  Calibration.Table.t -> Qcis.program -> Qcis.program * int array
(** Lower textual CNOT instructions to H(target)-CZ(coupler)-H(target), with
    virtual-Z cancellation of calibrated residual CZ phases.  The returned
    array maps original instruction-boundary indices to expanded-program
    indices. *)

val expand_program :
  Calibration.Table.t -> Qcis.program -> Qcis.program * int array
(** Expand CNOTs and then H/RX/RY/RXY rotations, composing their instruction
    boundary maps. *)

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
    Logical [drive_phase_rad] parameters are converted to the physical drive
    phase [p = -phi - pi/2] expected by the QCIS lowerer before taking
    virtual-Z differences. A physical [CZ] with two qubit targets is resolved
    through [find_coupler]; a physical [CZ] with one coupler target is kept. *)

val synthesize_single : Linalg.single_qubit -> pulse list
val synthesize_two_qubit :
  left:string -> right:string -> Linalg.two_qubit -> Compilation.Physical_op.t list
(** Low-level helpers exposed for tests and later passes. *)
