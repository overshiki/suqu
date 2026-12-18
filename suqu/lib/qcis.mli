(** QCIS v1 textual subset parser and AST.

    The accepted syntax is a line-oriented, whitespace-separated subset of
    QCIS as emitted and consumed by Qciscirq:

    - single-qubit gates [X Y X2P X2M Y2P Y2M] on a [Q<string>] qubit;
    - [CZ G<string>] on a coupler;
    - terminal [M Q...] measurement over one or more qubits;
    - [B <targets>] barrier/moment boundary with no physical duration;
    - [I Q<string> <ns>] explicit idle time in nanoseconds;
    - full-line [#] comments, including Qciscirq's CIRQ_CONTEXT and DD
      annotation comments, which are accepted as ignored metadata.

    Couplers map to qubit pairs through calibration, never by parsing names.
    Unsupported opcodes, malformed targets, bad arity, non-positive or
    non-finite idle durations, and duplicate targets are rejected with
    line-numbered errors. *)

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
val is_qubit : string -> bool
val is_coupler : string -> bool
val is_readout : string -> bool
val parse : string -> program
val parse_file : string -> program
