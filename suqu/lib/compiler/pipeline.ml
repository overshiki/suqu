(** Target pipeline: format registry, instruction-set registry, resolution,
    pass execution, and completion checks. *)

open Frontend

type format_id = string

type named_operation = Target.named_operation = {
  location : Compilation.location option;
  name : string;
  arguments : string list;
}

type named_program = Target.named_program = { operations : named_operation list }

let named_program_of_qcis_format = Qcis_target.named_program_of_qcis_format
let qcis_format_of_named_program = Qcis_target.qcis_format_of_named_program

type format = {
  format_id : format_id;
  description : string;
  parse_string : string -> named_program;
  parse_file : string -> named_program;
}

(* Built-in syntax-only format: QCIS v1 text parser. *)
let qcis_format =
  {
    format_id = "qcis";
    description = "QCIS v1 line-oriented text format";
    parse_string =
      (fun text -> named_program_of_qcis_format (Qcis_format.parse text));
    parse_file =
      (fun path -> named_program_of_qcis_format (Qcis_format.parse_file path));
  }

type program_format = {
  program_format_id : format_id;
  description : string;
  parse_program_string : string -> Compilation.program;
  parse_program_file : string -> Compilation.program;
}

(* Built-in abstract program format: target-independent suqu-json.  Its
   operations are already Compilation.Abstract_op.t values with no ISA tag. *)
let suqu_json_format =
  {
    program_format_id = "suqu-json";
    description = "Target-independent abstract JSON format";
    parse_program_string = Suqu_json.parse_string;
    parse_program_file = Suqu_json.parse_file;
  }

(* Target-specific physical format: AshN JSON.  Operations are already
   physical [ashn] operations; target passes must be idempotent on them. *)
let ashn_json_format =
  {
    program_format_id = "ashn-json";
    description = "Physical AshN JSON format";
    parse_program_string = Ashn_json.parse_string;
    parse_program_file = Ashn_json.parse_file;
  }

type target = Target.t

(* Built-in targets are small adapters to the common [Target.S] interface. *)
let qcis_target = Qcis_target.target
let ashn_target = Ashn_target.target

let resolve_named (target : target) named = target.resolve named

type registry = {
  formats : format list;
  program_formats : program_format list;
  targets : target list;
}

let empty_registry = { formats = []; program_formats = []; targets = [] }

(* Registry updates are pure and duplicate-safe: re-registering an id raises
   [Invalid_argument] instead of shadowing an existing implementation. *)
let register_format (registry : registry) (format : format) =
  if
    List.exists
      (fun (existing : format) -> existing.format_id = format.format_id)
      registry.formats
  then invalid_arg ("duplicate format " ^ format.format_id);
  { registry with formats = registry.formats @ [ format ] }

let register_program_format (registry : registry) (format : program_format) =
  if
    List.exists
      (fun (existing : program_format) ->
        existing.program_format_id = format.program_format_id)
      registry.program_formats
  then invalid_arg ("duplicate format " ^ format.program_format_id);
  { registry with program_formats = registry.program_formats @ [ format ] }

let register_target (registry : registry) (target : target) =
  let target_name = Compilation.isa_id_to_string target.target_id in
  if
    List.exists
      (fun (existing : target) ->
        Compilation.isa_id_to_string existing.target_id = target_name)
      registry.targets
  then invalid_arg ("duplicate target " ^ target_name);
  { registry with targets = registry.targets @ [ target ] }

(* Formats and targets are intentionally separate registries: a format only
   parses syntax; a target owns the instruction set and its passes. *)
let default_registry =
  empty_registry
  |> fun registry -> register_format registry qcis_format
  |> fun registry -> register_program_format registry suqu_json_format
  |> fun registry -> register_program_format registry ashn_json_format
  |> fun registry -> register_target registry qcis_target
  |> fun registry -> register_target registry ashn_target

let add_format = register_format
let add_program_format = register_program_format
let add_target = register_target

let find_format ?(registry = default_registry) format_id =
  List.find_opt
    (fun (format : format) -> format.format_id = format_id)
    registry.formats

let find_program_format ?(registry = default_registry) format_id =
  List.find_opt
    (fun (format : program_format) -> format.program_format_id = format_id)
    registry.program_formats

let find_target ?(registry = default_registry) target_id =
  List.find_opt
    (fun (target : target) ->
      Compilation.isa_id_to_string target.target_id = target_id)
    registry.targets

let format_ids (registry : registry) =
  List.map (fun (format : format) -> format.format_id) registry.formats

let program_format_ids (registry : registry) =
  List.map
    (fun (format : program_format) -> format.program_format_id)
    registry.program_formats

let target_ids (registry : registry) =
  List.map
    (fun (target : target) -> Compilation.isa_id_to_string target.target_id)
    registry.targets

let unknown_format ?(registry = default_registry) format_id =
  let available =
    format_ids registry @ program_format_ids registry
  in
  let suffix =
    match available with
    | [] -> "no formats are registered"
    | ids -> "available formats: " ^ String.concat ", " ids
  in
  input_error "unknown format %S (%s)" format_id suffix

let unknown_target ?(registry = default_registry) target_id =
  let available = target_ids registry in
  let suffix =
    match available with
    | [] -> "no targets are registered"
    | ids -> "available targets: " ^ String.concat ", " ids
  in
  input_error "unknown target %S (%s)" target_id suffix

let require_format ?(registry = default_registry) format_id =
  match find_format ~registry format_id with
  | Some format -> format
  | None -> unknown_format ~registry format_id

let require_target ?(registry = default_registry) target_id =
  match find_target ~registry target_id with
  | Some target -> target
  | None -> unknown_target ~registry target_id

let run_target_passes (target : target) program =
  Compilation.run_passes
    ~target:(Compilation.isa_id_to_string target.target_id)
    ~passes:target.passes program

(* Compile from an already-parsed named program, or from text/file in either
   a named format (QCIS syntax) or an abstract program format (suqu-json).
   Resolution is target-owned; completion is checked after the target's
   passes, so any remaining abstract/foreign op is an error. *)
let compile_named ?(registry = default_registry) ~format ~target named =
  let _format = require_format ~registry format in
  let target = require_target ~registry target in
  let resolved = resolve_named target named in
  run_target_passes target resolved

let compile_string ?(registry = default_registry) ~format ~target source =
  match find_format ~registry format with
  | Some format ->
      let target = require_target ~registry target in
      let named = format.parse_string source in
      let resolved = resolve_named target named in
      run_target_passes target resolved
  | None -> (
      match find_program_format ~registry format with
      | Some format ->
          let target = require_target ~registry target in
          let resolved = format.parse_program_string source in
          run_target_passes target resolved
      | None -> unknown_format ~registry format)

let compile_file ?(registry = default_registry) ~format ~target path =
  match find_format ~registry format with
  | Some format ->
      let target = require_target ~registry target in
      let named = format.parse_file path in
      let resolved = resolve_named target named in
      run_target_passes target resolved
  | None -> (
      match find_program_format ~registry format with
      | Some format ->
          let target = require_target ~registry target in
          let resolved = format.parse_program_file path in
          run_target_passes target resolved
      | None -> unknown_format ~registry format)
