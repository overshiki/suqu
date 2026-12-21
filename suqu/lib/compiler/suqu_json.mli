(** Minimal target-independent JSON format for abstract programs.

    The document contains an operation list. Every operation carries a
    qualified abstract operation name ([Abstract.U3], [Abstract.SU2],
    [Abstract.Weil], a named two-qubit alias, [Abstract.Measure],
    [Abstract.Barrier], or [Abstract.Idle]) and explicit qubit references.
    This module only parses and validates the source syntax and the
    device-independent abstract program; it has no instruction-set or
    device-table knowledge. *)

val parse_string : string -> Compilation.program
(** Parse a document from a string. Raises [Frontend.Input_error] with an
    indexed source path such as [operations[2].matrix] on invalid input. *)

val parse_file : string -> Compilation.program
(** Parse a document from a file. *)

val parse_json : Yojson.Safe.t -> Compilation.program
(** Parse an already decoded JSON value. *)
