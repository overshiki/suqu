(** QCIS v1 instruction set, resolver, and resolved AST.

    The textual [QCIS] format is parsed by {!Qcis_format} into named
    operations without instruction-set semantics. This module owns the QCIS
    instruction set and resolves those operations:

    - single-qubit gates [X Y X2P X2M Y2P Y2M] on a [Q<string>] qubit;
    - [CZ G<string>] on a coupler;
    - terminal [M Q...] measurement over one or more qubits;
    - [B <targets>] barrier/moment boundary with no physical duration;
    - [I Q<string> <ns>] explicit idle time in nanoseconds.

    It also owns QCIS gate phases and virtual-Z conventions: a gate's drive
    phase is its base phase plus accumulated virtual-Z angle, and the
    accumulated angle is recorded as the measurement basis phase. Unsupported
    opcodes, malformed targets, bad arity, non-positive or non-finite idle
    durations, duplicate targets, barrier legality, and terminal-measurement
    legality are rejected here with line-numbered errors.

    Couplers map to qubit pairs through calibration, never by parsing names. *)

type gate = X | Y | X2P | X2M | Y2P | Y2M

type barrier = {
  line : int;
  targets : string list;
}

type instruction =
  | Gate of { line : int; gate : gate; qubit : string }
  | Cz of { line : int; coupler : string }
  | Idle of { line : int; qubit : string; duration_ns : float }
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

val gate_name : gate -> string
val gate_of_string : string -> gate option
val gate_phase_rad : gate -> float
val drive_phase_rad : gate -> virtual_z_rad:float -> float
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

val of_compilation_program : Compilation.program -> program
(** Reconstruct a QCIS program from a completed compilation program. Raises
    {!Compilation.Incomplete_compilation} if abstract or foreign physical
    operations remain, and rejects unknown physical operations in the [qcis]
    set with a line-numbered input error. *)
