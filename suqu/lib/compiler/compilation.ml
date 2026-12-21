(* Shared compilation model for every `suqu` format and target.
   A program is a mixed circuit of located operations:
   - [Abstract] operations (SU(2)/U3, Weyl/Kak/4x4 two-qubit gates, measure,
     barrier, idle) are device independent.
   - [Physical] operations carry an instruction-set id ("qcis", later "ashn")
     and target names/parameters.
   Passes rewrite the circuit toward one target ISA; a program is compiled
   only when no abstract operation and no foreign-ISA physical operation
   remains.  Names are qualified ([Abstract.U3], [Qcis.X2P]) so the same
   short gate name under different ISAs never collides. *)

type isa_id = string

exception Invalid_name of string
exception Invalid_operation of string

let invalid_name message = raise (Invalid_name message)
let invalid_operation message = raise (Invalid_operation message)

let is_identifier_char = function
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' | '-' -> true
  | _ -> false

let valid_isa_id value =
  let length = String.length value in
  length > 0
  && (match value.[0] with 'a' .. 'z' -> true | _ -> false)
  && String.for_all is_identifier_char value

(* ISA ids are normalized to lower-case identifiers; all physical-op
   comparisons go through this normalization. *)
let isa_id_of_string value =
  let normalized = String.lowercase_ascii (String.trim value) in
  if not (valid_isa_id normalized) then
    invalid_name
      (Printf.sprintf "invalid instruction-set id %S (expected a lower-case identifier)" value);
  normalized

let isa_id_to_string value = isa_id_of_string value

type namespace = Abstract | Isa of isa_id

type qualified_name = {
  namespace : namespace;
  name : string;
}

let valid_operation_name name =
  let length = String.length name in
  length > 0
  && (match name.[0] with 'a' .. 'z' | 'A' .. 'Z' | '_' -> true | _ -> false)
  && String.for_all
       (function
         | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' | '-' | '+' -> true
         | _ -> false)
       name

let qualify_namespace = function
  | Abstract -> Abstract
  | Isa id -> Isa (isa_id_of_string id)

let make_qualified_name namespace name =
  let namespace = qualify_namespace namespace in
  if not (valid_operation_name name) then
    invalid_name (Printf.sprintf "invalid operation name %S" name);
  { namespace; name }

(* Parse "Namespace.Name": Abstract is format/ISA-independent; any other
   prefix names an instruction set and is normalized as an isa_id. *)
let qualified_name_of_string text =
  match String.index_opt text '.' with
  | None ->
      invalid_name
        (Printf.sprintf "operation name %S must be qualified (for example Abstract.U3 or Qcis.X2P)"
           text)
  | Some index ->
      let prefix = String.sub text 0 index in
      let name = String.sub text (index + 1) (String.length text - index - 1) in
      if prefix = "" || name = "" || String.contains name '.' then
        invalid_name (Printf.sprintf "invalid qualified operation name %S" text);
      let namespace =
        match String.lowercase_ascii prefix with
        | "abstract" -> Abstract
        | _ -> Isa (isa_id_of_string prefix)
      in
      make_qualified_name namespace name

let namespace_to_string = function
  | Abstract -> "Abstract"
  | Isa id -> String.capitalize_ascii (isa_id_of_string id)

let qualified_name_to_string name =
  namespace_to_string name.namespace ^ "." ^ name.name

let equal_qualified_name left right =
  match (left.namespace, right.namespace) with
  | Abstract, Abstract -> String.equal left.name right.name
  | Isa left_id, Isa right_id ->
      String.equal (isa_id_of_string left_id) (isa_id_of_string right_id)
      && String.equal left.name right.name
  | Abstract, Isa _ | Isa _, Abstract -> false

type location = {
  file : string option;
  line : int;
  column : int option;
}

let make_location ?file ?column line =
  if line < 1 then invalid_arg "make_location: line must be positive";
  (match column with
  | Some column when column < 1 -> invalid_arg "make_location: column must be positive"
  | _ -> ());
  { file; line; column }

let location_to_string location =
  match (location.file, location.column) with
  | None, None -> Printf.sprintf "line %d" location.line
  | None, Some column -> Printf.sprintf "line %d:%d" location.line column
  | Some file, None -> Printf.sprintf "%s:%d" file location.line
  | Some file, Some column -> Printf.sprintf "%s:%d:%d" file location.line column

let format_location = function
  | None -> ""
  | Some location -> " at " ^ location_to_string location

(* Exact complex-matrix, SU(2) and Weyl/KAK math is shared with the target
   libraries through [Linalg] and re-exported here. *)
include Linalg

type abstract_op =
  | Single_qubit of { qubit : string; gate : single_qubit }
  | Two_qubit of { qubits : string * string; gate : two_qubit }
  | Measure of { qubits : string list }
  | Barrier of { qubits : string list }
  | Idle of { qubit : string; duration_ns : float }

let require_qubit_name name =
  if String.trim name = "" then invalid_operation "qubit name must not be empty"

let require_qubit_list ?(allow_empty = false) qubits =
  if (not allow_empty) && qubits = [] then
    invalid_operation "operation requires at least one qubit";
  List.iter require_qubit_name qubits;
  let seen = Hashtbl.create (List.length qubits) in
  List.iter
    (fun qubit ->
      if Hashtbl.mem seen qubit then
        invalid_operation (Printf.sprintf "duplicate qubit target %S" qubit);
      Hashtbl.add seen qubit ())
    qubits

let validate_single_qubit = function
  | U3 { theta; phi; lambda } -> ignore (make_u3 theta phi lambda)
  | SU2 matrix -> ignore (su2_to_matrix matrix)

let validate_two_qubit = function
  | Weil weyl -> ignore (make_weyl weyl.a weyl.b weyl.c)
  | Kak kak ->
      validate_single_qubit (SU2 kak.k1);
      validate_single_qubit (SU2 kak.k2);
      validate_single_qubit (SU2 kak.k3);
      validate_single_qubit (SU2 kak.k4);
      ignore (make_weyl kak.weyl.a kak.weyl.b kak.weyl.c)
  | Matrix4 matrix -> ignore (su4_of_matrix matrix)

(* Constructors for abstract operations validate target names and gate
   values immediately, so malformed IR cannot even be built. *)
let abstract_single_qubit qubit gate =
  require_qubit_name qubit;
  validate_single_qubit gate;
  Single_qubit { qubit; gate }

let abstract_two_qubit (left, right) gate =
  require_qubit_name left;
  require_qubit_name right;
  if String.equal left right then
    invalid_operation (Printf.sprintf "two-qubit operation targets %S twice" left);
  validate_two_qubit gate;
  Two_qubit { qubits = (left, right); gate }

let abstract_measure qubits =
  require_qubit_list qubits;
  Measure { qubits }

let abstract_barrier qubits =
  require_qubit_list ~allow_empty:true qubits;
  Barrier { qubits }

let abstract_idle qubit duration_ns =
  require_qubit_name qubit;
  if not (Float.is_finite duration_ns && duration_ns > 0.0) then
    invalid_operation "idle duration must be a positive finite number of nanoseconds";
  Idle { qubit; duration_ns }

let abstract_op_name = function
  | Single_qubit { gate = U3 _; _ } -> make_qualified_name Abstract "U3"
  | Single_qubit { gate = SU2 _; _ } -> make_qualified_name Abstract "SU2"
  | Two_qubit { gate = Weil _; _ } -> make_qualified_name Abstract "Weil"
  | Two_qubit { gate = Kak _; _ } -> make_qualified_name Abstract "Kak"
  | Two_qubit { gate = Matrix4 _; _ } -> make_qualified_name Abstract "Matrix4"
  | Measure _ -> make_qualified_name Abstract "Measure"
  | Barrier _ -> make_qualified_name Abstract "Barrier"
  | Idle _ -> make_qualified_name Abstract "Idle"

type parameter_value =
  | Float of float
  | Int of int
  | Bool of bool
  | String of string
  | Float_list of float list
  | String_list of string list

type physical_op = {
  isa : isa_id;
  name : string;
  targets : string list;
  parameters : (string * parameter_value) list;
}

let validate_parameter_value name = function
  | Float value ->
      if not (Float.is_finite value) then
        invalid_operation
          (Printf.sprintf "physical parameter %S must be finite" name)
  | Int _ | Bool _ | String _ -> ()
  | Float_list values ->
      if not (List.for_all Float.is_finite values) then
        invalid_operation
          (Printf.sprintf "physical parameter %S must contain finite floats" name)
  | String_list _ -> ()

(* Physical-op contract: non-empty ISA, valid name, at least one target
   (no duplicates), and unique finitely-valued parameters. *)
let validate_physical_op (op : physical_op) =
  let isa = isa_id_of_string op.isa in
  if not (valid_operation_name op.name) then
    invalid_operation (Printf.sprintf "invalid physical operation name %S" op.name);
  require_qubit_list op.targets;
  let seen = Hashtbl.create (List.length op.parameters) in
  List.iter
    (fun (parameter, value) ->
      if not (valid_operation_name parameter) then
        invalid_operation
          (Printf.sprintf "invalid physical parameter name %S" parameter);
      if Hashtbl.mem seen parameter then
        invalid_operation
          (Printf.sprintf "duplicate physical parameter %S" parameter);
      Hashtbl.add seen parameter ();
      validate_parameter_value parameter value)
    op.parameters;
  isa

let make_physical_op ~isa ~name ~targets ?(parameters = []) () =
  let isa = isa_id_of_string isa in
  let op = { isa; name; targets; parameters } in
  ignore (validate_physical_op op);
  op

let physical_op_name op =
  make_qualified_name (Isa op.isa) op.name

type operation =
  | Abstract of abstract_op
  | Physical of physical_op

type located_operation = {
  location : location option;
  operation : operation;
}

let located_abstract ?location operation = { location; operation = Abstract operation }
let located_physical ?location operation = { location; operation = Physical operation }

type program = { operations : located_operation list }

let empty_program = { operations = [] }

let validate_location = function
  | None -> ()
  | Some { file; line; column } ->
      ignore file;
      if line < 1 then invalid_operation "source location line must be positive";
      (match column with
      | Some column when column < 1 ->
          invalid_operation "source location column must be positive"
      | _ -> ())

(* Validate a mixed operation (abstract semantics or physical parameters). *)
let validate_operation (operation : operation) =
  match operation with
  | Abstract (abstract : abstract_op) ->
      (match abstract with
      | Single_qubit { qubit; gate } ->
          require_qubit_name qubit;
          validate_single_qubit gate
      | Two_qubit { qubits = left, right; gate } ->
          require_qubit_name left;
          require_qubit_name right;
          if String.equal left right then
            invalid_operation (Printf.sprintf "two-qubit operation targets %S twice" left);
          validate_two_qubit gate
      | Measure { qubits } -> require_qubit_list qubits
      | Barrier { qubits } -> require_qubit_list ~allow_empty:true qubits
      | Idle { qubit; duration_ns } ->
          require_qubit_name qubit;
          if not (Float.is_finite duration_ns && duration_ns > 0.0) then
            invalid_operation "idle duration must be a positive finite number of nanoseconds")
  | Physical (physical : physical_op) -> ignore (validate_physical_op physical)

let rec make_program operations =
  let program = { operations } in
  validate_program program;
  program

and validate_program (program : program) =
  List.iteri
    (fun index (located : located_operation) ->
      validate_location located.location;
      validate_operation located.operation;
      ignore index)
    program.operations

(* Qualified operation name, e.g. Abstract.U3 or Qcis.X2P. *)
let operation_name (operation : operation) =
  match operation with
  | Abstract (abstract : abstract_op) -> abstract_op_name abstract
  | Physical (physical : physical_op) -> physical_op_name physical

let operation_isa (operation : operation) =
  match operation with
  | Abstract _ -> None
  | Physical (physical : physical_op) -> Some physical.isa

type pass_result = {
  program : program;
  rewritten : int;
  notes : string list;
}

let make_pass_result ?(rewritten = 0) ?(notes = []) program =
  if rewritten < 0 then invalid_arg "make_pass_result: rewritten must be non-negative";
  validate_program program;
  { program; rewritten; notes }

type pass = {
  name : string;
  target : isa_id option;
  run : program -> pass_result;
}

let validate_pass (pass : pass) =
  if String.trim pass.name = "" then invalid_arg "pass name must not be empty";
  match pass.target with
  | None -> ()
  | Some target -> ignore (isa_id_to_string target)

let pass_applies_to_target (pass : pass) ~target =
  validate_pass pass;
  let target = isa_id_of_string target in
  match pass.target with
  | None -> true
  | Some pass_target -> String.equal (isa_id_of_string pass_target) target

(* Execute one pass for the given target, validating target applicability and
   the returned program.  Passes are purely functional: they return a new
   program plus a rewritten-operation count. *)
let run_pass (pass : pass) ~target (program : program) =
  validate_pass pass;
  validate_program program;
  let target = isa_id_of_string target in
  if not (pass_applies_to_target pass ~target) then
    invalid_arg
      (Printf.sprintf "pass %S targets %s, not %s" pass.name
         (match pass.target with Some id -> isa_id_to_string id | None -> "all targets")
         target);
  let result = pass.run program in
  if result.rewritten < 0 then
    invalid_operation (Printf.sprintf "pass %S returned a negative rewrite count" pass.name);
  validate_program result.program;
  result

type unresolved_reason = Remaining_abstract | Foreign_physical of isa_id

type unresolved = {
  operation : operation;
  location : location option;
  reason : unresolved_reason;
}

type incomplete = {
  target : isa_id;
  passes : string list;
  remaining : unresolved list;
}

exception Incomplete_compilation of incomplete

(* Completion check: every operation must be Physical with the target's ISA.
   Remaining abstract ops and physical ops from other ISAs are reported with
   locations instead of being silently accepted. *)
let check_complete ~target ?(passes = []) (program : program) =
  validate_program program;
  let target = isa_id_of_string target in
  let remaining : unresolved list =
    List.filter_map
      (fun (located : located_operation) ->
        match located.operation with
        | Abstract _ ->
            Some
              { operation = located.operation; location = located.location; reason = Remaining_abstract }
        | Physical (physical : physical_op) ->
            if String.equal (isa_id_of_string physical.isa) target then None
            else
              Some
                {
                  operation = located.operation;
                  location = located.location;
                  reason = Foreign_physical physical.isa;
                })
      program.operations
  in
  match remaining with
  | [] -> Ok program
  | _ -> Error { target; passes; remaining }

let incomplete_message (incomplete : incomplete) =
  let lines =
    List.map
      (fun (unresolved : unresolved) ->
        let name = qualified_name_to_string (operation_name unresolved.operation) in
        let reason =
          match unresolved.reason with
          | Remaining_abstract -> "abstract operation remains"
          | Foreign_physical isa ->
              Printf.sprintf "belongs to instruction set %s"
                (String.capitalize_ascii (isa_id_of_string isa))
        in
        Printf.sprintf "  %s%s: %s" name (format_location unresolved.location) reason)
      incomplete.remaining
  in
  let passes =
    match incomplete.passes with
    | [] -> ""
    | names -> Printf.sprintf " after passes [%s]" (String.concat ", " names)
  in
  Printf.sprintf "compilation to target %s is incomplete%s:\n%s"
    (String.capitalize_ascii (isa_id_of_string incomplete.target))
    passes (String.concat "\n" lines)

let require_complete ~target ?passes (program : program) =
  match check_complete ~target ?passes program with
  | Ok program -> program
  | Error incomplete -> raise (Incomplete_compilation incomplete)

(* Run target-compatible passes in the caller-supplied list order, then
   require complete compilation. Target pass lists are the explicit schedule:
   there is no inferred dependency ordering. *)
let run_passes ~target ~passes (program : program) =
  let target = isa_id_of_string target in
  validate_program program;
  let eligible =
    List.filter (fun (pass : pass) -> pass_applies_to_target pass ~target) passes
  in
  let current =
    List.fold_left
      (fun (program : program) (pass : pass) ->
        let result = run_pass pass ~target program in
        result.program)
      program eligible
  in
  require_complete ~target ~passes:(List.map (fun (pass : pass) -> pass.name) eligible)
    current
