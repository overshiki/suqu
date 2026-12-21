(** Syntax-only parser for the QCIS v1 line-oriented text format.

    This module knows only the textual grammar:

    - lines are whitespace-separated tokens;
    - blank lines and full-line [#] comments (including Qciscirq context and
      DD annotation comments) are ignored;
    - the first token of a line is the operation name and the remaining
      tokens are its raw arguments.

    It deliberately does not know the QCIS instruction set: unknown operation
    names and names that are not in the QCIS ISA are preserved as ordinary
    [operation] records, and instruction arity, target validity, gate phases,
    virtual-Z conventions, barrier rules, and terminal-measurement legality
    belong to {!Qcis}. *)

type operation = {
  line : int;                    (** 1-based source line number *)
  name : string;                 (** operation/gate name as written *)
  arguments : string list;       (** raw whitespace-separated arguments *)
}

type program = {
  operations : operation list;   (** operations in source order *)
}

val is_qubit : string -> bool
val is_coupler : string -> bool
val is_readout : string -> bool
val is_agent : string -> bool

val parse : string -> program
val parse_file : string -> program
