(** Target pipeline: format registry, instruction-set registry, resolution,
    pass execution, and completion checks.

    Formats are syntax only; an instruction set resolves named operations into
    the shared {!Compilation} model and owns its pass list. Running the
    pipeline resolves first, executes target passes, and rejects any remaining
    abstract or foreign physical operations before scheduling or IR emission. *)

type format_id = string

type named_operation = Target.named_operation = {
  location : Compilation.location option;
  name : string;
  arguments : string list;
}
(** A format-level operation before instruction-set resolution. The first
    argument of the format (for example a QCIS line parser) supplies raw
    whitespace-separated arguments; structured formats can encode parameters
    in their arguments and let the target resolver interpret them. *)

type named_program = Target.named_program = { operations : named_operation list }

val named_program_of_qcis_format : Qcis_format.program -> named_program
(** Adapt the syntax-only QCIS AST to the generic named-operation program. *)

val qcis_format_of_named_program : named_program -> Qcis_format.program
(** Adapt a generic named-operation program back to the QCIS syntax AST for
    the QCIS instruction-set resolver. Missing locations use line 1. *)

type format = {
  format_id : format_id;
  description : string;
  parse_string : string -> named_program;
  parse_file : string -> named_program;
}

val qcis_format : format

type program_format = {
  program_format_id : format_id;
  description : string;
  parse_program_string : string -> Compilation.program;
  parse_program_file : string -> Compilation.program;
}
(** A format that parses directly into a resolved mixed circuit whose
    operations are target-independent abstract operations. It is used by
    abstract-property formats such as [suqu-json]. *)

val suqu_json_format : program_format
val ashn_json_format : program_format
(** Physical AshN JSON format (AshN-owned; emits [ashn] physical operations). *)

type target = Target.t

val qcis_target : target
val ashn_target : target
val resolve_named : target -> named_program -> Compilation.program

type registry = {
  formats : format list;
  program_formats : program_format list;
  targets : target list;
}

val empty_registry : registry
val default_registry : registry
val add_format : registry -> format -> registry
val add_program_format : registry -> program_format -> registry
val add_target : registry -> target -> registry
val find_format : ?registry:registry -> string -> format option
val find_program_format : ?registry:registry -> string -> program_format option
val find_target : ?registry:registry -> string -> target option
val format_ids : registry -> string list
val program_format_ids : registry -> string list
val target_ids : registry -> string list

val compile_named :
  ?registry:registry ->
  format:string ->
  target:string ->
  named_program ->
  Compilation.program
(** Resolve named operations for the selected target, run that target's
    ordered pass list, and require completion. Raises
    {!Compilation.Incomplete_compilation} when abstract or foreign physical
    operations remain. *)

val compile_string :
  ?registry:registry ->
  format:string ->
  target:string ->
  string ->
  Compilation.program
(** Parse [string] with the selected format, then compile through the target
    pipeline. *)

val compile_file :
  ?registry:registry ->
  format:string ->
  target:string ->
  string ->
  Compilation.program
(** Parse the file with the selected format, then compile through the target
    pipeline. *)
