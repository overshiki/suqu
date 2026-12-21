(** Minimal target-independent JSON format for abstract programs. *)

open Frontend

(* Target-independent abstract JSON format parser.  Errors are indexed by
   document path ([operations[3].qubits[0]], [qubits[2]], ...).  This module
   only builds [Compilation.abstract_op] values: it never knows about QCIS,
   calibration tables or any other instruction set. *)

let fail path format = Printf.ksprintf (fun message -> input_error "%s: %s" path message) format

let qualify path value = if path = "" then value else path ^ "." ^ value

let require_assoc path = function
  | `Assoc fields -> fields
  | _ -> fail path "expected an object"

let reject_unknown_fields path allowed fields =
  List.iter
    (fun (key, _) ->
      if not (List.mem key allowed) then fail (qualify path key) "unknown field")
    fields

let field_opt fields key = List.assoc_opt key fields

let require_field path fields key =
  match field_opt fields key with
  | Some value -> value
  | None -> fail (qualify path key) "required field is missing"

let as_string path = function
  | `String value -> value
  | _ -> fail path "expected a string"

let as_finite_float path = function
  | `Int value -> float_of_int value
  | `Intlit value -> (
      try
        let parsed = float_of_string value in
        if Float.is_finite parsed then parsed else fail path "expected a finite number"
      with Failure _ -> fail path "expected a finite number")
  | `Float value ->
      if Float.is_finite value then value else fail path "expected a finite number"
  | _ -> fail path "expected a number"

let as_positive_float path value =
  let number = as_finite_float path value in
  if number <= 0.0 then fail path "expected a positive number";
  number

let as_list path = function
  | `List items -> items
  | _ -> fail path "expected an array"

let as_qubit path value =
  let name = as_string path value in
  let trimmed = String.trim name in
  if trimmed = "" then fail path "qubit name must not be empty";
  if trimmed <> name then fail path "qubit name must not have surrounding whitespace";
  name

let qubits_of_operation path fields =
  let from_list value =
    List.mapi
      (fun index item -> as_qubit (Printf.sprintf "%s.qubits[%d]" path index) item)
      (as_list (qualify path "qubits") value)
  in
  match (field_opt fields "qubits", field_opt fields "qubit") with
  | Some value, None -> from_list value
  | None, Some value -> [ as_qubit (qualify path "qubit") value ]
  | Some _, Some _ ->
      fail (qualify path "qubits") "specify either qubits or qubit, not both"
  | None, None -> fail (qualify path "qubits") "required field is missing"

(* Complex scalars accept a real JSON number (imaginary part 0) or an object
   {"re": number, "im": number} (im optional, unknown keys rejected). *)
let complex_of_json path value =
  match value with
  | `Int _ | `Intlit _ | `Float _ -> Compilation.complex (as_finite_float path value) 0.0
  | `Assoc fields ->
      reject_unknown_fields path [ "re"; "im" ] fields;
      let re = as_finite_float (qualify path "re") (require_field path fields "re") in
      let im =
        match field_opt fields "im" with
        | Some value -> as_finite_float (qualify path "im") value
        | None -> 0.0
      in
      Compilation.complex re im
  | _ -> fail path "expected a real number or an object with re and im"

let matrix_of_json path value =
  let rows = as_list path value in
  Array.of_list
    (List.mapi
       (fun row_index row ->
         let row_path = Printf.sprintf "%s[%d]" path row_index in
         match row with
         | `List entries ->
             Array.of_list
               (List.mapi
                  (fun column_index entry ->
                    complex_of_json
                      (Printf.sprintf "%s[%d]" row_path column_index)
                      entry)
                  entries)
         | _ -> fail row_path "expected an array of complex entries")
       rows)

let require_matrix_shape path expected_rows expected_columns matrix =
  if Array.length matrix <> expected_rows then
    fail path "expected a %dx%d matrix, got %d row(s)" expected_rows expected_columns
      (Array.length matrix);
  Array.iteri
    (fun row_index row ->
      if Array.length row <> expected_columns then
        fail (Printf.sprintf "%s[%d]" path row_index)
          "expected a row of %d entries, got %d" expected_columns (Array.length row))
    matrix

(* Operation parameters may be written either as top-level fields or nested
   under "parameters": { ... }; both are flattened for lookup. *)
let parse_parameters path fields =
  match field_opt fields "parameters" with
  | None -> fields
  | Some (`Assoc parameters) ->
      let direct = List.filter (fun (key, _) -> key <> "parameters") fields in
      direct @ parameters
  | Some _ -> fail (qualify path "parameters") "expected an object"

let lookup_param path fields key =
  match field_opt fields key with
  | Some value -> value
  | None -> fail (qualify path key) "required field is missing"

(* Optional top-level "qubits" declaration; when present, every operation
   target must refer to one of the declared names. *)
let qubit_set_of_declaration fields =
  match field_opt fields "qubits" with
  | None -> None
  | Some value ->
      let names =
        List.mapi (fun index item -> as_qubit (Printf.sprintf "qubits[%d]" index) item)
          (as_list "qubits" value)
      in
      let seen = Hashtbl.create (List.length names) in
      List.iteri
        (fun index name ->
          match Hashtbl.find_opt seen name with
          | Some first_index ->
              fail (Printf.sprintf "qubits[%d]" index)
                "duplicate qubit declaration %S (first declared at qubits[%d])" name
                first_index
          | None -> Hashtbl.add seen name index)
        names;
      Some seen

let check_qubit_references path declaration qubits =
  match declaration with
  | None -> ()
  | Some declared ->
      List.iteri
        (fun index qubit ->
          if not (Hashtbl.mem declared qubit) then
            fail (Printf.sprintf "%s.qubits[%d]" path index)
              "unknown qubit %S (not declared in the top-level qubits list)" qubit)
        qubits

let require_qubits path declaration count qubits =
  if List.length qubits <> count then
    fail (qualify path "qubits") "expected %d qubit reference(s), got %d" count
      (List.length qubits);
  check_qubit_references path declaration qubits

let complex_matrix rows = Array.of_list (List.map Array.of_list rows)

let matrix4_cz () =
  complex_matrix
    [ [ Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_one; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero;
        Compilation.complex (-1.0) 0.0 ] ]

let matrix4_cnot () =
  complex_matrix
    [ [ Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_one ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_one; Compilation.complex_zero ] ]

let matrix4_iswap () =
  let i = Compilation.complex 0.0 1.0 in
  complex_matrix
    [ [ Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; i; Compilation.complex_zero ];
      [ Compilation.complex_zero; i; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_one ] ]

let matrix4_swap () =
  complex_matrix
    [ [ Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_one; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_one; Compilation.complex_zero; Compilation.complex_zero ];
      [ Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_zero; Compilation.complex_one ] ]

let guard path f =
  try f () with
  | Compilation.Invalid_unitary message -> fail path "%s" message
  | Compilation.Invalid_operation message -> fail path "%s" message
  | Compilation.Invalid_name message -> fail path "%s" message

(* Abstract two-qubit operation construction from named aliases (B, CZ, CNOT,
   iSWAP, SWAP), explicit Weyl coordinates, or a literal 4x4 unitary. *)
let parse_two_qubit path declaration qubits fields base =
  require_qubits path declaration 2 qubits;
  let pair =
    match qubits with
    | [ first; second ] -> (first, second)
    | _ -> fail (qualify path "qubits") "expected two qubit references"
  in
  let two_qubit =
    guard path (fun () ->
        match base with
        | "Weil" ->
            let params = parse_parameters path fields in
            let values =
              match field_opt params "values" with
              | Some value -> as_list (qualify path "values") value
              | None ->
                  [ lookup_param path params "a"; lookup_param path params "b";
                    lookup_param path params "c" ]
            in
            (match values with
            | [ a; b; c ] ->
                let a = as_finite_float (qualify path "a") a in
                let b = as_finite_float (qualify path "b") b in
                let c = as_finite_float (qualify path "c") c in
                Compilation.Weil (Compilation.make_weyl a b c)
            | _ -> fail (qualify path "values") "expected three numbers a, b, c")
        | "B" ->
            Compilation.Weil
              (Compilation.make_weyl (Float.pi /. 4.0) (Float.pi /. 8.0) 0.0)
        | "CZ" -> Compilation.make_two_qubit_matrix (matrix4_cz ())
        | "CNOT" | "CX" -> Compilation.make_two_qubit_matrix (matrix4_cnot ())
        | "iSWAP" | "ISWAP" -> Compilation.make_two_qubit_matrix (matrix4_iswap ())
        | "SWAP" -> Compilation.make_two_qubit_matrix (matrix4_swap ())
        | "Matrix4" | "SU4" ->
            let params = parse_parameters path fields in
            let matrix_value =
              match field_opt params "matrix" with
              | Some value -> value
              | None -> fail (qualify path "matrix") "required field is missing"
            in
            let matrix = matrix_of_json (qualify path "matrix") matrix_value in
            require_matrix_shape (qualify path "matrix") 4 4 matrix;
            Compilation.make_two_qubit_matrix matrix
        | _ -> fail (qualify path "op") "unknown abstract two-qubit operation %S" base)
  in
  Compilation.abstract_two_qubit pair two_qubit

(* Parse one operations[i] object.  Operation names must be qualified with
   the "Abstract." namespace; per-kind allowed fields are strict. *)
let parse_operation index declaration = function
  | `Assoc fields -> (
      let path = Printf.sprintf "operations[%d]" index in
      let name_key, name =
        match (field_opt fields "op", field_opt fields "name") with
        | Some value, None -> ("op", as_string (qualify path "op") value)
        | None, Some value -> ("name", as_string (qualify path "name") value)
        | Some _, Some _ -> fail (qualify path "op") "specify either op or name, not both"
        | None, None -> fail (qualify path "op") "required field is missing"
      in
      let prefix = "Abstract." in
      if not (String.starts_with ~prefix name) then
        fail (qualify path name_key) "expected a qualified name beginning with %S, got %S"
          prefix name;
      let base =
        String.sub name (String.length prefix) (String.length name - String.length prefix)
      in
      let params = parse_parameters path fields in
      let qubits = qubits_of_operation path fields in
      let abstract =
        match base with
        | "U3" ->
            reject_unknown_fields path
              [ "op"; "name"; "qubits"; "qubit"; "parameters"; "theta"; "phi";
                "lambda"; "angles"; "values" ]
              fields;
            require_qubits path declaration 1 qubits;
            let values =
              match field_opt params "angles" with
              | Some value -> as_list (qualify path "angles") value
              | None -> (
                  match field_opt params "values" with
                  | Some value -> as_list (qualify path "values") value
                  | None ->
                      [ lookup_param path params "theta";
                        lookup_param path params "phi";
                        lookup_param path params "lambda" ])
            in
            (match values with
            | [ theta; phi; lambda ] ->
                let theta = as_finite_float (qualify path "theta") theta in
                let phi = as_finite_float (qualify path "phi") phi in
                let lambda = as_finite_float (qualify path "lambda") lambda in
                guard path (fun () ->
                    Compilation.abstract_single_qubit (List.hd qubits)
                      (Compilation.make_u3 theta phi lambda))
            | _ -> fail (qualify path "angles") "expected three angles theta, phi, lambda")
        | "SU2" ->
            reject_unknown_fields path
              [ "op"; "name"; "qubits"; "qubit"; "parameters"; "matrix" ] fields;
            require_qubits path declaration 1 qubits;
            let matrix_value =
              match field_opt params "matrix" with
              | Some value -> value
              | None -> fail (qualify path "matrix") "required field is missing"
            in
            let matrix = matrix_of_json (qualify path "matrix") matrix_value in
            require_matrix_shape (qualify path "matrix") 2 2 matrix;
            let su2 =
              guard (qualify path "matrix") (fun () -> Compilation.su2_of_matrix matrix)
            in
            guard path (fun () ->
                Compilation.abstract_single_qubit (List.hd qubits)
                  (Compilation.single_qubit_of_su2 su2))
        | "Weil" | "CZ" | "CNOT" | "CX" | "iSWAP" | "ISWAP" | "SWAP" | "B"
        | "Matrix4" | "SU4" ->
            let allowed =
              [ "op"; "name"; "qubits"; "qubit"; "parameters"; "matrix"; "values";
                "a"; "b"; "c" ]
            in
            reject_unknown_fields path allowed fields;
            parse_two_qubit path declaration qubits fields base
        | "Measure" ->
            reject_unknown_fields path
              [ "op"; "name"; "qubits"; "qubit"; "parameters" ] fields;
            if qubits = [] then fail (qualify path "qubits") "expected at least one qubit";
            check_qubit_references path declaration qubits;
            guard path (fun () -> Compilation.abstract_measure qubits)
        | "Barrier" ->
            reject_unknown_fields path
              [ "op"; "name"; "qubits"; "qubit"; "parameters" ] fields;
            check_qubit_references path declaration qubits;
            guard path (fun () -> Compilation.abstract_barrier qubits)
        | "Idle" ->
            reject_unknown_fields path
              [ "op"; "name"; "qubits"; "qubit"; "parameters"; "duration_ns";
                "duration" ] fields;
            require_qubits path declaration 1 qubits;
            let duration_value =
              match field_opt params "duration_ns" with
              | Some value -> value
              | None -> (
                  match field_opt params "duration" with
                  | Some value -> value
                  | None -> fail (qualify path "duration_ns") "required field is missing")
            in
            let duration = as_positive_float (qualify path "duration_ns") duration_value in
            guard path (fun () -> Compilation.abstract_idle (List.hd qubits) duration)
        | _ -> fail (qualify path name_key) "unknown abstract operation %S" name
      in
      Compilation.located_abstract abstract)
  | _ -> fail (Printf.sprintf "operations[%d]" index) "expected an object"

(* Parse the whole document: optional version=1, optional qubit declarations,
   required operations array. *)
let parse_json value =
  let fields = require_assoc "document" value in
  reject_unknown_fields "document" [ "version"; "qubits"; "operations" ] fields;
  (match field_opt fields "version" with
  | None -> ()
  | Some (`Int 1) -> ()
  | Some _ -> fail "version" "expected version 1");
  let declaration = qubit_set_of_declaration fields in
  let operations_value =
    match field_opt fields "operations" with
    | Some value -> value
    | None -> fail "operations" "required field is missing"
  in
  let operations = as_list "operations" operations_value in
  let located =
    List.mapi (fun index item -> parse_operation index declaration item) operations
  in
  Compilation.make_program located

let parse_string source =
  let json =
    try Yojson.Safe.from_string source with
    | Yojson.Json_error message -> fail "document" "invalid JSON: %s" message
  in
  parse_json json

(* Read a suqu-json file and parse it; I/O and JSON syntax errors become
   [Input_error]. *)
let parse_file path =
  let input =
    try open_in_bin path with
    | Sys_error message -> input_error "%s" message
  in
  let source =
    try
      let length = in_channel_length input in
      let buffer = really_input_string input length in
      close_in input;
      buffer
    with exn ->
      close_in_noerr input;
      raise exn
  in
  parse_string source
