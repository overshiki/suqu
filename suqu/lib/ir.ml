(** Numerical instruction IR emitted by the OCaml compiler for the C++ engine.

    Schema version 1 is specified in [docs/ir-schema.md].  Real JSON numbers
    remain accepted as shorthand for real complex values so the existing
    circuit IR stays compatible while the numerical engine is migrated. *)

exception Parse_error of string

let version = 1

type complex = { re : float; im : float }
type scalar = complex
type matrix = scalar array array
type vector = scalar array

let real value = { re = value; im = 0.0 }
let imaginary value = { re = 0.0; im = value }
let complex re im = { re; im }
let real_matrix matrix = Array.map (Array.map real) matrix

type operator_kind = Number | Phase | Charge | Creation | Annihilation | Identity

type op =
  | Diagonalize of { matrix : matrix }
  | DiagonalizeOperand of { matrix : int }
  | LiteralMatrix of { matrix : matrix }
  | BuildOperator of {
      kind : operator_kind;
      nlevel : int list;
      qubit_index : int;
    }
  | Identity of { nlevel : int list }
  | KroneckerProduct of { operands : int list }
  | Matmul of { operands : int list }
  | Scale of { operand : int; factor : scalar }
  | Add of { operands : int list }
  | Truncate of {
      operand : int;
      old_nlevel : int list;
      new_nlevel : int list;
    }
  | Eigenvectors of { spectrum : int }
  | Eigenvalues of { spectrum : int }
  | Adjoint of { operand : int }
  | Band of { operand : int; offset : int }
  | ApplyMatrix of { operator : int; vector : vector }
  | Evolve of {
      static_hamiltonian : matrix option;
      static_hamiltonian_operand : int option;
      drive_operators : matrix list;
      drive_operands : int list;
      drive_samples : scalar list list;
      time_points : float array;
      initial_state : vector option;
      initial_state_operand : int option;
      collapse_operators : matrix list;
      collapse_operands : int list;
    }
  | AnalyzeSpectrum of { spectrum : int }
  | CouplingMetrics of {
      spectrum : int;
      hamiltonian : int;
      nlevel : int list;
      mode_labels : int list list;
      qc_labels : int list list;
      qq_labels : int list list;
    }
  | Expectation of {
      state : int;
      operator : int;
    }
  | GateFidelity of {
      static_hamiltonian_operand : int;
      drive_operand : int;
      drive_samples : scalar list;
      time_points : float array;
      basis : vector array;
      basis_operands : int list;
      target_unitary : matrix;
      phase_shift_rad : float;
    }
  | StoreResult of { label : string; operand : int }

type program = { ops : op list }

let raise_parse msg = raise (Parse_error msg)

let finite value =
  if not (Float.is_finite value) then raise_parse "IR scalars must be finite";
  value

(* Serialization convention: real complex numbers are emitted as plain JSON
   numbers (canonical form), complex ones as {"re":..,"im":..}; both forms are
   accepted on input so old real-only IR stays readable. *)
let scalar_to_json { re; im } =
  finite re |> ignore;
  finite im |> ignore;
  if im = 0.0 then `Float re else `Assoc [ ("re", `Float re); ("im", `Float im) ]

let number_of_json = function
  | `Float value -> finite value
  | `Int value -> float_of_int value
  | `Intlit value -> (
      match float_of_string_opt value with
      | Some value -> finite value
      | None -> raise_parse "numeric literal is outside the finite float range")
  | _ -> raise_parse "expected a finite real number"

let scalar_of_json = function
  | `Assoc fields -> (
      match (List.assoc_opt "re" fields, List.assoc_opt "im" fields) with
      | Some re, Some im -> { re = number_of_json re; im = number_of_json im }
      | _ -> raise_parse "complex scalar must contain re and im fields")
  | json -> { re = number_of_json json; im = 0.0 }

let matrix_to_json matrix =
  `List
    (Array.to_list
       (Array.map (fun row -> `List (Array.to_list (Array.map scalar_to_json row))) matrix))

(* Parse a square-ish nested list of scalars, rejecting jagged rows early
   (the engine assumes every matrix is rectangular). *)
let matrix_of_json = function
  | `List rows ->
      let matrix =
        Array.of_list
          (List.map
             (function
               | `List columns -> Array.of_list (List.map scalar_of_json columns)
               | _ -> raise_parse "matrix row must be a list")
             rows)
      in
      if Array.length matrix > 0 then (
        let columns = Array.length matrix.(0) in
        Array.iteri
          (fun index row ->
            if Array.length row <> columns then
              raise_parse (Printf.sprintf "ragged matrix at row %d" index))
          matrix);
      matrix
  | _ -> raise_parse "matrix must be a list of lists"

let vector_to_json vector = `List (Array.to_list (Array.map scalar_to_json vector))

let vector_of_json = function
  | `List values -> Array.of_list (List.map scalar_of_json values)
  | _ -> raise_parse "vector must be a list of complex scalars"

let operator_kind_to_json = function
  | Number -> `String "number"
  | Phase -> `String "phase"
  | Charge -> `String "charge"
  | Creation -> `String "creation"
  | Annihilation -> `String "annihilation"
  | Identity -> `String "identity"

let operator_kind_of_json = function
  | `String "number" -> Number
  | `String "phase" -> Phase
  | `String "charge" -> Charge
  | `String "creation" -> Creation
  | `String "annihilation" -> Annihilation
  | `String "identity" -> Identity
  | _ -> raise_parse "unknown operator kind"

let int_list_to_json values = `List (List.map (fun value -> `Int value) values)

let int_list_of_json = function
  | `List values ->
      List.map
        (function
          | `Int value -> value
          | _ -> raise_parse "expected integer list")
        values
  | _ -> raise_parse "expected list of integers"

let float_array_to_json values =
  `List (Array.to_list (Array.map (fun value -> `Float (finite value)) values))

let float_array_of_json = function
  | `List values -> Array.of_list (List.map number_of_json values)
  | _ -> raise_parse "expected list of finite numbers"

let optional_matrix_to_json = function
  | None -> `Null
  | Some matrix -> matrix_to_json matrix

let optional_matrix_of_json = function
  | `Null -> None
  | json -> Some (matrix_of_json json)

let optional_vector_to_json = function
  | None -> `Null
  | Some vector -> vector_to_json vector

let optional_vector_of_json = function
  | `Null -> None
  | json -> Some (vector_of_json json)

let samples_to_json samples =
  `List (List.map (fun sample -> `List (List.map scalar_to_json sample)) samples)

let samples_of_json json =
  match json with
  | `List samples ->
      List.map
        (function
          | `List values -> List.map scalar_of_json values
          | _ -> raise_parse "drive_samples must be a matrix of complex scalars")
        samples
  | _ -> raise_parse "drive_samples must be a matrix of complex scalars"

(* Emit one operation with its array position as "index"; operand fields are
   integer slot references into earlier elements of the same array. *)
let op_to_json idx op =
  let base = [ ("index", `Int idx) ] in
  match op with
  | Diagonalize { matrix } ->
      ("op", `String "diagonalize") :: ("matrix", matrix_to_json matrix) :: base
  | DiagonalizeOperand { matrix } ->
      ("op", `String "diagonalize_operand") :: ("matrix", `Int matrix) :: base
  | LiteralMatrix { matrix } ->
      ("op", `String "literal_matrix") :: ("matrix", matrix_to_json matrix) :: base
  | BuildOperator { kind; nlevel; qubit_index } ->
      ("op", `String "build_operator")
      :: ("kind", operator_kind_to_json kind)
      :: ("nlevel", int_list_to_json nlevel)
      :: ("qubit_index", `Int qubit_index)
      :: base
  | Identity { nlevel } ->
      ("op", `String "identity") :: ("nlevel", int_list_to_json nlevel) :: base
  | KroneckerProduct { operands } ->
      ("op", `String "kronecker_product") :: ("operands", int_list_to_json operands) :: base
  | Matmul { operands } ->
      ("op", `String "matmul") :: ("operands", int_list_to_json operands) :: base
  | Scale { operand; factor } ->
      ("op", `String "scale")
      :: ("operand", `Int operand)
      :: ("factor", scalar_to_json factor)
      :: base
  | Add { operands } ->
      ("op", `String "add") :: ("operands", int_list_to_json operands) :: base
  | Truncate { operand; old_nlevel; new_nlevel } ->
      ("op", `String "truncate")
      :: ("operand", `Int operand)
      :: ("old_nlevel", int_list_to_json old_nlevel)
      :: ("new_nlevel", int_list_to_json new_nlevel)
      :: base
  | Eigenvectors { spectrum } ->
      ("op", `String "eigenvectors") :: ("spectrum", `Int spectrum) :: base
  | Eigenvalues { spectrum } ->
      ("op", `String "eigenvalues") :: ("spectrum", `Int spectrum) :: base
  | Adjoint { operand } ->
      ("op", `String "adjoint") :: ("operand", `Int operand) :: base
  | Band { operand; offset } ->
      ("op", `String "band")
      :: ("operand", `Int operand)
      :: ("offset", `Int offset)
      :: base
  | ApplyMatrix { operator; vector } ->
      ("op", `String "apply_matrix")
      :: ("operator", `Int operator)
      :: ("vector", vector_to_json vector)
      :: base
  | Evolve { static_hamiltonian; static_hamiltonian_operand; drive_operators; drive_operands; drive_samples; time_points; initial_state; initial_state_operand; collapse_operators; collapse_operands } ->
      ("op", `String "evolve")
      :: ("static_hamiltonian", optional_matrix_to_json static_hamiltonian)
      :: ("static_hamiltonian_operand",
          (match static_hamiltonian_operand with Some i -> `Int i | None -> `Null))
      :: ("drive_operators", `List (List.map matrix_to_json drive_operators))
      :: ("drive_operands", `List (List.map (fun i -> `Int i) drive_operands))
      :: ("drive_samples", samples_to_json drive_samples)
      :: ("time_points", float_array_to_json time_points)
      :: ("initial_state", optional_vector_to_json initial_state)
      :: ("initial_state_operand",
          (match initial_state_operand with Some i -> `Int i | None -> `Null))
      :: ("collapse_operators", `List (List.map matrix_to_json collapse_operators))
      :: ("collapse_operands", `List (List.map (fun i -> `Int i) collapse_operands))
      :: base
  | AnalyzeSpectrum { spectrum } ->
      ("op", `String "analyze_spectrum") :: ("spectrum", `Int spectrum) :: base
  | CouplingMetrics { spectrum; hamiltonian; nlevel; mode_labels; qc_labels; qq_labels } ->
      let ll = List.map (fun l -> int_list_to_json l) in
      ("op", `String "coupling_metrics")
      :: ("spectrum", `Int spectrum)
      :: ("hamiltonian", `Int hamiltonian)
      :: ("nlevel", int_list_to_json nlevel)
      :: ("mode_labels", `List (ll mode_labels))
      :: ("qc_labels", `List (ll qc_labels))
      :: ("qq_labels", `List (ll qq_labels))
      :: base
  | Expectation { state; operator } ->
      ("op", `String "expectation")
      :: ("state", `Int state)
      :: ("operator", `Int operator)
      :: base
  | GateFidelity { static_hamiltonian_operand; drive_operand; drive_samples; time_points; basis; basis_operands; target_unitary; phase_shift_rad } ->
      ("op", `String "gate_fidelity")
      :: ("static_hamiltonian_operand", `Int static_hamiltonian_operand)
      :: ("drive_operand", `Int drive_operand)
      :: ("drive_samples", `List (List.map scalar_to_json drive_samples))
      :: ("time_points", float_array_to_json time_points)
      :: ("basis", `List (Array.to_list (Array.map vector_to_json basis)))
      :: ("basis_operands", `List (List.map (fun i -> `Int i) basis_operands))
      :: ("target_unitary", matrix_to_json target_unitary)
      :: ("phase_shift_rad", `Float phase_shift_rad)
      :: base
  | StoreResult { label; operand } ->
      ("op", `String "store_result")
      :: ("label", `String label)
      :: ("operand", `Int operand)
      :: base

(* Decode one operation and enforce the schema invariant that its "index"
   field equals its position in the operations array. *)
let op_of_json ~index assoc =
  let field key =
    match List.assoc_opt key assoc with
    | Some value -> value
    | None -> raise_parse (Printf.sprintf "missing field %S" key)
  in
  let find_string key =
    match field key with
    | `String value -> value
    | _ -> raise_parse (Printf.sprintf "missing or invalid string field %S" key)
  in
  let find_int key =
    match field key with
    | `Int value -> value
    | _ -> raise_parse (Printf.sprintf "missing or invalid int field %S" key)
  in
  let find_list key =
    match field key with
    | `List values -> values
    | _ -> raise_parse (Printf.sprintf "missing or invalid list field %S" key)
  in
  let check_index () =
    if find_int "index" <> index then
      raise_parse (Printf.sprintf "operation index must equal its array position %d" index)
  in
  let operation =
    match find_string "op" with
    | "diagonalize" -> Diagonalize { matrix = matrix_of_json (field "matrix") }
    | "diagonalize_operand" -> DiagonalizeOperand { matrix = find_int "matrix" }
    | "literal_matrix" -> LiteralMatrix { matrix = matrix_of_json (field "matrix") }
    | "build_operator" ->
        BuildOperator
          {
            kind = operator_kind_of_json (field "kind");
            nlevel = int_list_of_json (field "nlevel");
            qubit_index = find_int "qubit_index";
          }
    | "identity" -> Identity { nlevel = int_list_of_json (field "nlevel") }
    | "kronecker_product" ->
        KroneckerProduct { operands = int_list_of_json (field "operands") }
    | "matmul" -> Matmul { operands = int_list_of_json (field "operands") }
    | "scale" -> Scale { operand = find_int "operand"; factor = scalar_of_json (field "factor") }
    | "add" -> Add { operands = int_list_of_json (field "operands") }
    | "truncate" ->
        Truncate
          {
            operand = find_int "operand";
            old_nlevel = int_list_of_json (field "old_nlevel");
            new_nlevel = int_list_of_json (field "new_nlevel");
          }
    | "eigenvectors" -> Eigenvectors { spectrum = find_int "spectrum" }
    | "eigenvalues" -> Eigenvalues { spectrum = find_int "spectrum" }
    | "adjoint" -> Adjoint { operand = find_int "operand" }
    | "band" -> Band { operand = find_int "operand"; offset = find_int "offset" }
    | "apply_matrix" ->
        ApplyMatrix { operator = find_int "operator"; vector = vector_of_json (field "vector") }
    | "evolve" ->
        let optional_operand name =
          match List.assoc_opt name assoc with
          | Some (`Int i) -> Some i
          | _ -> None
        in
        Evolve
          {
            static_hamiltonian = optional_matrix_of_json (field "static_hamiltonian");
            static_hamiltonian_operand = optional_operand "static_hamiltonian_operand";
            drive_operators = List.map matrix_of_json (find_list "drive_operators");
            drive_operands =
              (match List.assoc_opt "drive_operands" assoc with
               | Some (`List values) -> List.map (function `Int i -> i | _ -> raise_parse "drive_operands must be ints") values
               | _ -> []);
            drive_samples = samples_of_json (field "drive_samples");
            time_points = float_array_of_json (field "time_points");
            initial_state = optional_vector_of_json (field "initial_state");
            initial_state_operand = optional_operand "initial_state_operand";
            collapse_operators =
              (match List.assoc_opt "collapse_operators" assoc with
               | Some (`List values) -> List.map matrix_of_json values
               | _ -> []);
            collapse_operands =
              (match List.assoc_opt "collapse_operands" assoc with
               | Some (`List values) -> List.map (function `Int i -> i | _ -> raise_parse "collapse_operands must be ints") values
               | _ -> []);
          }
    | "analyze_spectrum" -> AnalyzeSpectrum { spectrum = find_int "spectrum" }
    | "coupling_metrics" ->
        CouplingMetrics
          {
            spectrum = find_int "spectrum";
            hamiltonian = find_int "hamiltonian";
            nlevel = int_list_of_json (field "nlevel");
            mode_labels = List.map int_list_of_json (find_list "mode_labels");
            qc_labels = List.map int_list_of_json (find_list "qc_labels");
            qq_labels = List.map int_list_of_json (find_list "qq_labels");
          }
    | "expectation" -> Expectation { state = find_int "state"; operator = find_int "operator" }
    | "gate_fidelity" ->
        GateFidelity
          {
            static_hamiltonian_operand = find_int "static_hamiltonian_operand";
            drive_operand = find_int "drive_operand";
            drive_samples = List.map scalar_of_json (find_list "drive_samples");
            time_points = float_array_of_json (field "time_points");
            basis =
              (match List.assoc_opt "basis" assoc with
               | Some (`List values) -> Array.of_list (List.map vector_of_json values)
               | Some `Null | None -> [||]
               | Some _ -> raise_parse "missing or invalid list field \"basis\"");
            basis_operands =
              (match List.assoc_opt "basis_operands" assoc with
               | Some (`List values) -> List.map (function `Int i -> i | _ -> raise_parse "basis_operands must be ints") values
               | Some `Null | None -> []
               | Some _ -> raise_parse "missing or invalid list field \"basis_operands\"");
            target_unitary = matrix_of_json (field "target_unitary");
            phase_shift_rad = number_of_json (field "phase_shift_rad");
          }
    | "store_result" ->
        StoreResult { label = find_string "label"; operand = find_int "operand" }
    | operation -> raise_parse ("unknown op: " ^ operation)
  in
  check_index ();
  operation

(* Product of per-mode dimensions with explicit empty/positive/overflow
   checks, so Hilbert-space sizes can never silently wrap. *)
let product ?(field = "nlevel") = function
  | [] -> raise_parse (field ^ " must not be empty")
  | levels ->
      List.fold_left
        (fun total level ->
          if level <= 0 then raise_parse (field ^ " entries must be positive");
          if total > max_int / level then raise_parse (field ^ " product overflows");
          total * level)
        1 levels

(* IR programs are a topologically ordered dataflow: every operand must refer
   to an earlier slot (never forward, never itself). *)
let validate_operand ~index operand =
  if operand < 0 || operand >= index then
    raise_parse
      (Printf.sprintf "operation %d has invalid operand %d; operands must refer to earlier slots"
         index operand)

let validate_operands ~index operands =
  if operands = [] then raise_parse "operation requires at least one operand";
  List.iter (validate_operand ~index) operands

let validate_nlevels levels = ignore (product levels)

(* Per-operation structural validation: shapes, operand references, mode
   counts, truncation direction, evolve time grids, and gate-fidelity basis
   alternatives.  This is the compiler/engine contract checked on both sides. *)
let validate_op ~index = function
  | Diagonalize { matrix } ->
      let rows = Array.length matrix in
      if rows = 0 || Array.exists (fun row -> Array.length row <> rows) matrix then
        raise_parse "diagonalize requires a nonempty square matrix"
  | DiagonalizeOperand { matrix } -> validate_operand ~index matrix
  | LiteralMatrix { matrix = _ } -> ()
  | BuildOperator { nlevel; qubit_index; _ } ->
      validate_nlevels nlevel;
      if qubit_index < 0 || qubit_index >= List.length nlevel then
        raise_parse "build_operator qubit_index is outside nlevel"
  | Identity { nlevel } -> validate_nlevels nlevel
  | KroneckerProduct { operands } | Matmul { operands } | Add { operands } ->
      validate_operands ~index operands
  | Scale { operand; factor } ->
      validate_operand ~index operand;
      finite factor.re |> ignore;
      finite factor.im |> ignore
  | Truncate { operand; old_nlevel; new_nlevel } ->
      validate_operand ~index operand;
      let old_dimension = product ~field:"old_nlevel" old_nlevel in
      let new_dimension = product ~field:"new_nlevel" new_nlevel in
      if List.length old_nlevel <> List.length new_nlevel then
        raise_parse "truncate old_nlevel and new_nlevel must have equal lengths";
      List.iter2
        (fun old_level new_level ->
          if new_level > old_level then raise_parse "truncate cannot increase a mode dimension")
        old_nlevel new_nlevel;
      if new_dimension > old_dimension then raise_parse "truncate cannot increase dimension"
  | Eigenvectors { spectrum } | Eigenvalues { spectrum } -> validate_operand ~index spectrum
  | Adjoint { operand } -> validate_operand ~index operand
  | Band { operand; offset = _ } -> validate_operand ~index operand
  | ApplyMatrix { operator; vector } ->
      validate_operand ~index operator;
      if Array.length vector = 0 then raise_parse "apply_matrix vector must not be empty"
  | Evolve { static_hamiltonian; static_hamiltonian_operand; drive_operators; drive_operands; drive_samples; time_points; initial_state; initial_state_operand; collapse_operators; collapse_operands } ->
      let has_static = Option.is_some static_hamiltonian || Option.is_some static_hamiltonian_operand in
      if not has_static then raise_parse "evolve requires a static_hamiltonian";
      if Option.is_some initial_state && Option.is_some initial_state_operand then
        raise_parse "evolve cannot specify both initial_state and initial_state_operand";
      if List.length drive_operators + List.length drive_operands <> List.length drive_samples then
        raise_parse "evolve drive operator/sample counts differ";
      List.iter (validate_operand ~index) collapse_operands;
      ignore (List.length collapse_operators);
      (match static_hamiltonian_operand with
       | Some operand -> validate_operand ~index operand
       | None -> ());
      (match initial_state_operand with
       | Some operand -> validate_operand ~index operand
       | None -> ());
      List.iter (validate_operand ~index) drive_operands;
      let times = Array.length time_points in
      if times < 2 then raise_parse "evolve requires at least two time points";
      Array.iteri
        (fun index time ->
          if index > 0 && time <= time_points.(index - 1) then
            raise_parse "evolve time_points must be strictly increasing")
        time_points;
      List.iter
        (fun samples ->
          if List.length samples <> times then
            raise_parse "each drive_samples row must match time_points length")
        drive_samples
  | AnalyzeSpectrum { spectrum } -> validate_operand ~index spectrum
  | CouplingMetrics { spectrum; hamiltonian; nlevel = _; mode_labels; qc_labels; qq_labels } ->
      validate_operand ~index spectrum;
      validate_operand ~index hamiltonian;
      List.iter (fun l -> if l = [] then raise_parse "coupling_metrics labels must not be empty") (mode_labels @ qc_labels @ qq_labels)
  | Expectation { state; operator } ->
      validate_operand ~index state;
      validate_operand ~index operator
  | GateFidelity { static_hamiltonian_operand; drive_operand; drive_samples; time_points; basis; basis_operands; target_unitary; phase_shift_rad; _ } ->
      validate_operand ~index static_hamiltonian_operand;
      validate_operand ~index drive_operand;
      if Array.length basis > 0 && basis_operands <> [] then
        raise_parse "gate_fidelity cannot specify both basis and basis_operands";
      List.iter (validate_operand ~index) basis_operands;
      if basis_operands <> [] then (
        if List.length basis_operands <> 2 then
          raise_parse "gate_fidelity requires exactly two basis kets")
      else if Array.length basis <> 2 then
        raise_parse "gate_fidelity requires exactly two basis kets";
      if Array.length target_unitary <> 2 || Array.length target_unitary.(0) <> 2 then
        raise_parse "gate_fidelity target_unitary must be 2x2";
      if Float.is_nan phase_shift_rad || Float.is_infinite phase_shift_rad then
        raise_parse "gate_fidelity phase_shift_rad must be finite";
      if Array.length time_points < 2 then raise_parse "gate_fidelity requires at least two time points";
      if List.length drive_samples <> Array.length time_points then
        raise_parse "gate_fidelity drive_samples must match time_points length"
  | StoreResult { label = _; operand } -> validate_operand ~index operand

(* Validate every operation in order and require store labels to be unique. *)
let validate_program program =
  let labels = Hashtbl.create 16 in
  List.iteri
    (fun index operation ->
      validate_op ~index operation;
      match operation with
      | StoreResult { label; _ } ->
          if Hashtbl.mem labels label then raise_parse ("duplicate store_result label: " ^ label);
          Hashtbl.add labels label ()
      | _ -> ())
    program.ops;
  program

let program_to_json program =
  ignore (validate_program program);
  let operations = `List (List.mapi (fun index operation -> `Assoc (op_to_json index operation)) program.ops) in
  `Assoc [ ("version", `Int version); ("operations", operations) ]

let program_of_json = function
  | `Assoc fields ->
      let version_value =
        match List.assoc_opt "version" fields with
        | Some (`Int value) -> value
        | _ -> raise_parse "missing or invalid version"
      in
      if version_value <> version then
        raise_parse (Printf.sprintf "unsupported IR version %d" version_value);
      let operations =
        match List.assoc_opt "operations" fields with
        | Some (`List operations) ->
            List.mapi
              (fun index -> function
                | `Assoc assoc -> op_of_json ~index assoc
                | _ -> raise_parse "operation must be an object")
              operations
        | _ -> raise_parse "missing operations list"
      in
      validate_program { ops = operations }
  | _ -> raise_parse "program must be a JSON object"

let to_string program = Yojson.Safe.pretty_to_string (program_to_json program)

(* Parse JSON text into an IR program, wrapping JSON syntax errors as
   [Parse_error] alongside schema errors. *)
let of_string string =
  try program_of_json (Yojson.Safe.from_string string) with
  | Yojson.Json_error message -> raise_parse ("invalid IR JSON: " ^ message)
