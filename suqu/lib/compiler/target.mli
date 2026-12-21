(** Common compilation-target interface.

    A target owns one physical instruction set (for example QCIS or AshN). It
    declares:
    - a stable [id] used in [Compilation.isa_id] tags and CLI selection;
    - a short [description] for diagnostics;
    - [resolve], which turns a format-level [named_program] into operations in
      the shared {!Compilation} mixed-circuit model;
    - [passes], the authoritative ordered compilation pass schedule for this
      target. Shared abstract passes are listed explicitly before target
      synthesis; the pipeline does not infer ordering.

    Formats stay syntax-only and target-independent. The compiler drives every
    target through this same small record/interface. *)

type named_operation = {
  location : Compilation.location option;
  name : string;
  arguments : string list;
}
(** A format-level operation before instruction-set resolution. *)

type named_program = { operations : named_operation list }

type t = {
  target_id : Compilation.isa_id;
  description : string;
  passes : Compilation.pass list;
  resolve : named_program -> Compilation.program;
}

val make :
  id:string ->
  description:string ->
  passes:Compilation.pass list ->
  resolve:(named_program -> Compilation.program) ->
  t

val id_to_string : t -> string

module type S = sig
  val id : string
  val description : string
  val passes : Compilation.pass list
  val resolve : named_program -> Compilation.program
  val target : t
end
