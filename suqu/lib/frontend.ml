exception Input_error of string

let input_error fmt = Printf.ksprintf (fun message -> raise (Input_error message)) fmt

let required_field name json =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> input_error "missing required field %S" name)
  | _ -> input_error "circuit specification must be a JSON object"

let parse_float ~field json =
  let value =
    match json with
    | `Float value -> value
    | `Int value -> float_of_int value
    | `Intlit value -> (
        match float_of_string_opt value with
        | Some value -> value
        | None -> input_error "field %S contains an out-of-range number" field)
    | _ -> input_error "field %S must contain numbers" field
  in
  if not (Float.is_finite value) then
    input_error "field %S must contain finite numbers" field;
  value

let parse_float_matrix ~field json =
  match json with
  | `List rows ->
      Array.of_list
        (List.mapi
           (fun row_index -> function
             | `List columns ->
                 Array.of_list
                   (List.map (parse_float ~field:(Printf.sprintf "%s row %d" field row_index)) columns)
             | _ -> input_error "field %S row %d must be an array" field row_index)
           rows)
  | _ -> input_error "field %S must be an array of arrays" field

let parse_int_list ~field json =
  match json with
  | `List values ->
      List.map
        (function
          | `Int value -> value
          | _ -> input_error "field %S must contain only integers" field)
        values
  | _ -> input_error "field %S must be an array of integers" field

let parse_circuit_spec json =
  let field name = required_field name json in
  {
    Ast.structure_index = parse_int_list ~field:"structure_index" (field "structure_index");
    capacitance = parse_float_matrix ~field:"capacitance" (field "capacitance");
    inductance = parse_float_matrix ~field:"inductance" (field "inductance");
    resistance = parse_float_matrix ~field:"resistance" (field "resistance");
    flux = parse_float_matrix ~field:"flux" (field "flux");
    trunc_ener_level = parse_int_list ~field:"trunc_ener_level" (field "trunc_ener_level");
    junc_ratio = parse_float_matrix ~field:"junc_ratio" (field "junc_ratio");
  }

let parse_float_array ~field json =
  match json with
  | `List values -> Array.of_list (List.map (parse_float ~field) values)
  | _ -> input_error "field %S must be an array of numbers" field

let parse_parameter_patch json =
  let fields =
    match json with
    | `Assoc fields -> fields
    | _ -> input_error "parameter patch must be a JSON object"
  in
  let allowed = ["capac"; "induc"; "resis"; "flux"; "junc_ratio"; "charges"] in
  List.iter
    (fun (name, _) ->
      if not (List.mem name allowed) then input_error "Unknown parameter name: %s" name)
    fields;
  let optional name = List.assoc_opt name fields in
  let matrix name = Option.map (parse_float_matrix ~field:name) (optional name) in
  let transformed name =
    Option.map
      (fun json ->
        match json with
        | `List [`List []] -> Circuit.Vector [||]
        | `List [`List [value]] -> Circuit.Scalar (parse_float ~field:name value)
        | `List [`List values] -> Circuit.Vector (Array.of_list (List.map (parse_float ~field:name) values))
        | _ -> Circuit.Matrix (parse_float_matrix ~field:name json))
      (optional name)
  in
  {
    Parameterized.capac = matrix "capac";
    induc = matrix "induc";
    resis = matrix "resis";
    flux = transformed "flux";
    junc_ratio = transformed "junc_ratio";
    charges = Option.map (parse_float_array ~field:"charges") (optional "charges");
  }

let parse_sweep json =
  match json with
  | `List values ->
      List.map
        (fun json ->
          match json with
          | `Assoc fields ->
              let patch = parse_parameter_patch json in
              let flux = List.assoc_opt "flux" fields in
              if flux = None then input_error "each sweep entry must contain flux";
              let other_fields = List.filter (fun (name, _) -> name <> "flux") fields in
              if other_fields <> [] then
                input_error "sweep entries may only change flux; use --patch for element updates";
              (Option.get patch.Parameterized.flux)
          | _ -> input_error "sweep entries must be patch objects")
        values
  | _ -> input_error "sweep must be an array of flux patch objects"

let validate_rectangular_matrix ~field ~dimension matrix =
  if Array.length matrix <> dimension then
    input_error "field %S must have %d rows (found %d)" field dimension (Array.length matrix);
  Array.iteri
    (fun row_index row ->
      if Array.length row <> dimension then
        input_error "field %S row %d must have %d columns (found %d)"
          field row_index dimension (Array.length row))
    matrix

let validate_flux_or_ratio ~field ~structure ~node_count matrix =
  let retained_count = Array.length structure in
  match matrix with
  | [||] -> ()
  | [| [||] |] -> ()
  | [| [| _ |] |] when retained_count > 0 -> ()
  | [| vector |] when Array.length vector = retained_count -> ()
  | matrix -> validate_rectangular_matrix ~field ~dimension:node_count matrix

let validate_circuit_spec (spec : Ast.circuit_spec) =
  let structure = Array.of_list spec.structure_index in
  if Array.length structure = 0 then input_error "field %S must not be empty" "structure_index";
  Array.iteri
    (fun index value ->
      if value <> 1 && value <> 2 then
        input_error "field %S entry %d must be 1 (grounded) or 2 (floating), not %d"
          "structure_index" index value)
    structure;
  if List.length spec.trunc_ener_level <> Array.length structure then
    input_error "field %S must have one entry per structure element" "trunc_ener_level";
  List.iteri
    (fun index level ->
      if level < 1 then
        input_error "field %S entry %d must be positive" "trunc_ener_level" index)
    spec.trunc_ener_level;
  let node_count = Array.fold_left ( + ) 0 structure in
  validate_rectangular_matrix ~field:"capacitance" ~dimension:node_count spec.capacitance;
  validate_rectangular_matrix ~field:"inductance" ~dimension:node_count spec.inductance;
  validate_rectangular_matrix ~field:"resistance" ~dimension:node_count spec.resistance;
  Array.iteri
    (fun row _ ->
      Array.iteri
        (fun column value ->
          if value = 0.0 then
            input_error "field %S entry (%d,%d) must be nonzero" "inductance" row column)
        spec.inductance.(row))
    spec.inductance;
  Array.iteri
    (fun row _ ->
      Array.iteri
        (fun column value ->
          if value <= 0.0 then
            input_error "field %S entry (%d,%d) must be positive" "resistance" row column)
        spec.resistance.(row))
    spec.resistance;
  validate_flux_or_ratio ~field:"flux" ~structure ~node_count spec.flux;
  validate_flux_or_ratio ~field:"junc_ratio" ~structure ~node_count spec.junc_ratio

let energy_matrix spec =
  validate_circuit_spec spec;
  let s_matrix = Circuit.assemble_s_matrix spec.Ast.structure_index in
  let retain_nodes = Circuit.build_retain_nodes spec.Ast.structure_index in
  let _maxwell, ec, _el, _ej =
    Circuit.convert_elements_to_energy_matrices
      spec.Ast.capacitance
      spec.Ast.inductance
      spec.Ast.resistance
      s_matrix
      retain_nodes
      (Array.of_list spec.Ast.structure_index)
  in
  ec

let compile_ec_matrix ec =
  {
    Ir.ops =
      [
        Ir.Diagonalize { matrix = Ir.real_matrix ec };
        Ir.StoreResult { label = "ec_eigenvalues"; operand = 0 };
      ];
  }

let compile_ec spec = compile_ec_matrix (energy_matrix spec)

let compile_static_demo spec =
  let ec = energy_matrix spec in
  let nlevel = spec.Ast.trunc_ener_level in
  let workspace_nlevel = List.map (fun level -> level + 8) nlevel in
  let operations = ref [] in
  let add operation =
    let index = List.length !operations in
    operations := operation :: !operations;
    index
  in
  let store label operand = ignore (add (Ir.StoreResult { label; operand })) in
  let build kind qubit_index =
    add (Ir.BuildOperator { kind; nlevel = workspace_nlevel; qubit_index })
  in
  let spectrum = add (Ir.Diagonalize { matrix = Ir.real_matrix ec }) in
  store "ec_eigenvalues" spectrum;
  let charge = build Ir.Charge 0 in
  store "charge_workspace_mode_0" charge;
  let phase = build Ir.Phase (List.length nlevel - 1) in
  store "phase_workspace_last_mode" phase;
  let creation = build Ir.Creation 0 in
  let annihilation = build Ir.Annihilation 0 in
  let product = add (Ir.Matmul { operands = [ creation; annihilation ] }) in
  store "creation_annihilation_workspace" product;
  let truncated =
    add (Ir.Truncate { operand = product; old_nlevel = workspace_nlevel; new_nlevel = nlevel })
  in
  store "number_after_truncation" truncated;
  let truncated_charge =
    add (Ir.Truncate { operand = charge; old_nlevel = workspace_nlevel; new_nlevel = nlevel })
  in
  store "charge_after_truncation" truncated_charge;
  let scaled_number = add (Ir.Scale { operand = truncated; factor = Ir.real 0.25 }) in
  let scaled_charge =
    add (Ir.Scale { operand = truncated_charge; factor = Ir.complex 0.5 (-0.75) })
  in
  store "scaled_charge_after_truncation" scaled_charge;
  let scaled_phase =
    add (Ir.Truncate { operand = phase; old_nlevel = workspace_nlevel; new_nlevel = nlevel })
  in
  let static_combination =
    add (Ir.Add { operands = [ truncated; scaled_number; scaled_phase ] })
  in
  store "static_linear_combination" static_combination;
  let scaled_combination =
    add (Ir.Scale { operand = static_combination; factor = Ir.imaginary 0.5 })
  in
  store "complex_static_combination" scaled_combination;
  let identity = add (Ir.Identity { nlevel }) in
  let explicit_tensor = add (Ir.KroneckerProduct { operands = [ identity; truncated ] }) in
  store "identity_tensor_number" explicit_tensor;
  { Ir.ops = List.rev !operations }

let compile_hamiltonian_model ~structure ?(spectrum = false) ?(coupling = false)
    (model : Hamiltonian.t) =
  if spectrum && List.length structure <> 1 then
    input_error "--spectrum transmon metrics require exactly one circuit mode";
  if spectrum && List.hd model.nlevel < 3 then
    input_error "--spectrum requires trunc_ener_level of at least 3";
  if coupling && List.length structure <> 3 then
    input_error "--coupling metrics require exactly three circuit modes";
  (Hamiltonian.build ~store_intermediates:true ~spectrum ~coupling model).program

let compile_hamiltonian ?charge_offsets ?(spectrum = false) ?(coupling = false) spec =
  if spectrum && List.length spec.Ast.structure_index <> 1 then
    input_error "--spectrum transmon metrics require exactly one circuit mode";
  if spectrum && List.hd spec.Ast.trunc_ener_level < 3 then
    input_error "--spectrum requires trunc_ener_level of at least 3";
  if coupling && List.length spec.Ast.structure_index <> 3 then
    input_error "--coupling metrics require exactly three circuit modes";
  let model = Hamiltonian.of_circuit_spec ?charges:charge_offsets spec in
  (Hamiltonian.build ~store_intermediates:true ~spectrum ~coupling model).program

type drive_spec = {
  time_points : float array;
  drive_samples : Ir.scalar array;
}

let parse_drive_json json =
  let field name = match json with
    | `Assoc fields -> (match List.assoc_opt name fields with Some v -> v | None -> `Null)
    | _ -> input_error "drive specification must be a JSON object" in
  let float_field name default = match field name with
    | `Null -> default | `Float v -> v | `Int v -> float_of_int v
    | _ -> input_error "drive field %S must be a number" name in
  let string_field name default = match field name with
    | `Null -> default | `String v -> v | _ -> input_error "drive field %S must be a string" name in
  let duration = float_field "duration" 20.0 in
  let sample_dt = float_field "sample_dt" 0.1 in
  let shape = string_field "shape" "cosine" in
  let peak_amp = float_field "peak_amp" 1.0 in
  let sigma = match field "sigma" with
    | `Null -> None | `Float v -> Some v | `Int v -> Some (float_of_int v)
    | _ -> input_error "drive field \"sigma\" must be a number" in
  let drag_coeff = float_field "drag_coeff" 0.0 in
  if duration <= 0.0 || sample_dt <= 0.0 then
    input_error "drive duration and sample_dt must be positive";
  let sample_count = int_of_float (Float.round (duration /. sample_dt)) + 1 in
  let time_points = Array.init sample_count (fun i -> float_of_int i *. sample_dt) in
  let envelope = {
    Waveform.shape = Waveform.shape_of_string shape;
    duration; peak_amp; sigma; drag_coeff; anharmonicity = -0.25;
  } in
  let drive_samples = Waveform.samples envelope time_points in
  ignore (string_field "observable" "number");
  { time_points; drive_samples }

let build_hamiltonian_model_ops (model : Hamiltonian.t) =
  let ham_result = Hamiltonian.build ~store_intermediates:false model in
  let ops = ref [] in
  let add op = let idx = List.length !ops in ops := op :: !ops; idx in
  List.iter (fun op -> ignore (add op)) ham_result.program.Ir.ops;
  let truncated_index = List.length !ops - 1 in
  (ops, truncated_index, model)

let compile_drive_model (model : Hamiltonian.t) json =
  if List.length model.nlevel <> 1 then
    input_error "--drive requires exactly one circuit mode";
  let drive = parse_drive_json json in
  let observable = match json with
    | `Assoc fields ->
        (match List.assoc_opt "observable" fields with Some (`String s) -> s | _ -> "number")
    | _ -> "number" in
  let drive_samples = Array.to_list drive.drive_samples in
  let time_points = drive.time_points in
  let ops, truncated_index, model = build_hamiltonian_model_ops model in
  let add op = let idx = List.length !ops in ops := op :: !ops; idx in
  let charge_index =
    add (Ir.BuildOperator { kind = Ir.Charge; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
  in
  let observable_kind = match observable with
    | "number" -> Ir.Number
    | "phase" -> Ir.Phase
    | "charge" -> Ir.Charge
    | _ -> input_error "observable must be number, phase, or charge" in
  let observable_index =
    add (Ir.BuildOperator { kind = observable_kind; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
  in
  let evolve_index =
    add (Ir.Evolve {
        static_hamiltonian = None;
        static_hamiltonian_operand = Some truncated_index;
        drive_operators = [];
        drive_operands = [charge_index];
        drive_samples = [drive_samples];
        time_points;
        initial_state = None;
        collapse_operators = [];
        collapse_operands = [];
      })
  in
  let expectation_index =
    add (Ir.Expectation { state = evolve_index; operator = observable_index })
  in
  ignore (add (Ir.StoreResult { label = "driven_evolution"; operand = evolve_index }));
  ignore (add (Ir.StoreResult { label = "observable"; operand = expectation_index }));
  { Ir.ops = List.rev !ops }

let compile_drive_json spec json =
  compile_drive_model (Hamiltonian.of_circuit_spec spec) json

let compile_gate_model (model : Hamiltonian.t) json =
  if List.length model.nlevel <> 1 then
    input_error "--gate requires exactly one circuit mode";
  let drive = parse_drive_json json in
  let field name = match json with
    | `Assoc fields -> (match List.assoc_opt name fields with Some v -> v | None -> `Null)
    | _ -> input_error "gate specification must be a JSON object" in
  let matrix_field name =
    match field name with
    | `List rows ->
        Array.of_list
          (List.map
             (fun row -> Array.of_list
                 (List.map (fun v ->
                      match v with
                      | `Float x -> Ir.real x | `Int x -> Ir.real (float_of_int x)
                      | `Assoc _ -> Ir.scalar_of_json v
                      | _ -> input_error "matrix entry must be a number")
                    (match row with `List vs -> vs | _ -> input_error "row must be an array")))
             rows)
    | _ -> input_error "field %S must be a matrix" name
  in
  let f01 = match field "f01_ghz" with
    | `Float v -> v | `Int v -> float_of_int v | _ -> input_error "f01_ghz required" in
  let frame = match field "frame" with
    | `String s -> s | _ -> "lab" in
  let target = matrix_field "target_unitary" in
  let basis =
    match field "basis" with
    | `List kets ->
        Array.of_list
          (List.map
             (fun ket -> match ket with
                | `List entries ->
                    Array.of_list (List.map (function
                        | `Float x -> Ir.real x | `Int x -> Ir.real (float_of_int x)
                        | `Assoc _ as v -> Ir.scalar_of_json v
                        | _ -> input_error "basis entry must be a number") entries)
                | _ -> input_error "basis kets must be arrays")
             kets)
    | _ -> input_error "basis must be a list of kets"
  in
  let ops, truncated_index, model = build_hamiltonian_model_ops model in
  let add op = let idx = List.length !ops in ops := op :: !ops; idx in
  let charge_index =
    add (Ir.BuildOperator { kind = Ir.Charge; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
  in
  let gate_index =
    add (Ir.GateFidelity {
        static_hamiltonian_operand = truncated_index;
        drive_operand = charge_index;
        drive_samples = Array.to_list drive.drive_samples;
        time_points = drive.time_points;
        basis;
        target_unitary = target;
        f01_ghz = f01;
        frame;
      })
  in
  ignore (add (Ir.StoreResult { label = "gate"; operand = gate_index }));
  { Ir.ops = List.rev !ops }

let compile_gate_json spec json =
  compile_gate_model (Hamiltonian.of_circuit_spec spec) json
