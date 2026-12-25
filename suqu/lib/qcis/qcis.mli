(** QCIS v1 instruction set, resolver, and resolved AST.

    The textual [QCIS] format is parsed by {!Qcis_format} into named
    operations without instruction-set semantics. This module owns the QCIS
    instruction set and resolves those operations:

    - single-qubit native gates [X Y X2P X2M Y2P Y2M] and azimuth-bearing
      [XY Q<string> <azimuth>], [XY2P], [XY2M] on a [Q<string>] qubit;
    - virtual-Z phase gates [Z S SD T TD] and [RZ Q<string> <radians>];
    - rotation macros [H], [RX Q<string> <radians>], [RY ...] and
      [RXY Q<string> <azimuth> <radians>];
    - [CZ G<string>] on a coupler and [CNOT Q<control> Q<target>];
    - terminal [M Q...] measurement over one or more qubits ([MEASURE] is an
      exact textual alias and lowers to the same [M] operation);
    - [B <targets>] barrier/moment boundary with no physical duration;
    - [I Q<string> <ns>] explicit idle time in nanoseconds.

    It also owns QCIS gate phases and virtual-Z conventions: a gate's drive
    phase is its base phase plus accumulated virtual-Z angle, and the
    accumulated angle is recorded as the measurement basis phase. Unsupported
    opcodes (including the explicitly deferred SET/CMT, SWP/ISWP/SISWP/FSIM,
    CP, X12/X23, AXY/DTN/PLS/PLSXY and readout R), malformed targets, bad
    arity, non-positive or non-finite idle durations, duplicate targets,
    barrier legality, and terminal-measurement legality are rejected here with
    line-numbered errors.  LRU, RST and ERST are one-target reset instructions
    with calibration-owned durations.

    Couplers map to qubit pairs through calibration, never by parsing names. *)

module Gate : sig
  type t =
    | X
    | Y
    | X2P
    | X2M
    | Y2P
    | Y2M
    | XY of float
    | XY2P of float
    | XY2M of float

  val name : t -> string
  val of_string : string -> t option

  (** Fixed drive phases: X/X2P = 0, Y/Y2P = pi/2, X2M = pi, Y2M = -pi/2;
      [XY az] and [XY2P az] return [az], while [XY2M az] returns [az -. pi].
      The legacy labels are aliases of the corresponding XY forms at azimuth
      0 (X/X2P/X2M) or pi/2 (Y/Y2P/Y2M). *)
  val phase_rad : t -> float
  val drive_phase_rad : t -> virtual_z_rad:float -> float
end

module Phase_gate : sig
  type t = Z | S | SD | T | TD | RZ of float

  val name : t -> string
  val radians : t -> float
  (** Fixed radians under [RZ(theta) = exp(-i theta sigma_z / 2)]:
      Z=pi, S=pi/2, SD=-pi/2, T=pi/4, TD=-pi/4; [RZ angle] returns
      [angle]. *)
end

module Rotation : sig
  type t =
    | H
    | RX of float
    | RY of float
    | RXY of { azimuth_rad : float; angle_rad : float }
end

type barrier = {
  line : int;
  targets : string list;
}

type instruction =
  | Gate of { line : int; gate : Gate.t; qubit : string }
  | Rotation of { line : int; qubit : string; rotation : Rotation.t }
  | Virtual_z of { line : int; qubit : string; phase : Phase_gate.t }
  | Cz of { line : int; coupler : string }
  | Cnot of { line : int; control : string; target : string }
  | Idle of { line : int; qubit : string; duration_ns : float }
  | Lru of { line : int; qubit : string }
      (** One f-LRU sideband reset pulse on [qubit]. *)
  | Rst of { line : int; qubit : string }
      (** Sequential f-LRU then e-RST reset pulse on [qubit]. *)
  | Erst of { line : int; qubit : string }
      (** Standalone e-RST sideband reset pulse on [qubit]. *)
  | Measure of { line : int; qubits : string list }
  | Barrier of barrier

type block = {
  instructions : instruction list; (** non-barrier instructions in order *)
  barrier : barrier option;        (** closing [B] line, if any *)
}

type program = {
  instructions : instruction list; (** all instructions in source order *)
  blocks : block list;             (** parallel blocks split at [B] lines *)
}
val measurement_basis_rad : virtual_z_rad:float -> float
val is_qubit : string -> bool
val is_coupler : string -> bool
val is_readout : string -> bool

val resolve : Qcis_format.program -> program
(** Resolve syntax-only QCIS operations into the QCIS instruction set and
    enforce QCIS instruction/barrier/terminal-measurement legality.
    Raises {!Frontend.Input_error} with a line-numbered message. *)

val validate_program : program -> unit
(** Re-check a resolved or manually constructed program's instruction,
    barrier, and terminal-measurement legality. *)

val parse : string -> program
(** [resolve (Qcis_format.parse text)]. *)

val parse_file : string -> program
(** [resolve (Qcis_format.parse_file path)]. *)

val to_compilation_program : program -> Compilation.program
(** Lower the resolved QCIS AST to the shared compilation model: every
    instruction becomes a physical operation in the [qcis] instruction set,
    preserving line numbers as source locations. *)

val of_instructions : instruction list -> program
(** Build a validated program from typed instructions and compute its blocks. *)

val of_compilation_program : Compilation.program -> program
(** Reconstruct a QCIS program from a completed compilation program. Raises
    {!Compilation.Incomplete_compilation} if abstract or foreign physical
    operations remain, and rejects unknown physical operations in the [qcis]
    set with a line-numbered input error. *)
