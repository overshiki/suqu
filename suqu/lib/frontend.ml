(* JSON front end: validates user circuit/drive/gate specifications and emits
   IR v1 programs.  All scientific validation lives here (shapes, units,
   positive duration, lab-frame sample rate); the engine only executes valid
   IR and never silently repairs a bad request.  Parse errors are consistently
   raised as [Input_error] so the CLI can prefix them with "suquc: input error". *)

exception Input_error of string

let input_error fmt = Printf.ksprintf (fun message -> raise (Input_error message)) fmt

(* Read a required field from a JSON object, or raise [Input_error]. *)
let required_field name json =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> input_error "missing required field %S" name)
  | _ -> input_error "circuit specification must be a JSON object"

(* Parse one finite JSON number; [Intlit] covers integers that overflowed
   OCaml's immediate int representation. *)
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

(* Parse a rectangular float matrix, naming the offending row in errors. *)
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

(* Parse the circuit-spec shape without validating physics yet (that happens
   in [validate_circuit_spec], so callers can inspect the parsed record). *)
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

(* A --patch object may change only the six named parameters.  Flux and
   junction ratio preserve the scalar/vector/matrix distinction via the
   same [[ ]]/[[x]]/one-row convention as [Circuit.transformed_input_of_spec]. *)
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

(* Sweeps are flux-only: every entry must carry flux and no other parameter,
   which keeps sweep semantics compatible with the parameterized rebuild
   cache-free contract. *)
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

(* Flux/ratio accept the compact scalar, empty, and reduced-vector forms in
   addition to a full node-by-node square matrix. *)
let validate_flux_or_ratio ~field ~structure ~node_count matrix =
  let retained_count = Array.length structure in
  match matrix with
  | [||] -> ()
  | [| [||] |] -> ()
  | [| [| _ |] |] when retained_count > 0 -> ()
  | [| vector |] when Array.length vector = retained_count -> ()
  | matrix -> validate_rectangular_matrix ~field ~dimension:node_count matrix

(* Full circuit validation: topology codes, one positive truncation level per
   mode, node-square capacitance/inductance/resistance, nonzero inductance,
   positive resistance, and valid flux/ratio shapes. *)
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

(* Minimal IR used by the P1 EC probe: diagonalize the literal charging matrix
   and store its eigenvalues. *)
let compile_ec_matrix ec =
  {
    Ir.ops =
      [
        Ir.Diagonalize { matrix = Ir.real_matrix ec };
        Ir.StoreResult { label = "ec_eigenvalues"; operand = 0 };
      ];
  }

let compile_ec spec = compile_ec_matrix (energy_matrix spec)

(* Exercise all basic IR operands in one legacy static program: ladder
   operators in workspace dimensions, explicit truncation, complex scaling,
   Kronecker embedding, and stored intermediate results. *)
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

(* CLI-facing Hamiltonian compilation: enforce mode-count preconditions for
   spectrum/coupling analyses, then delegate to [Hamiltonian.build]. *)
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
  carrier_ghz : float;
  phase : float;
  frame : string;
}

(* The lab frame samples the RF carrier on the waveform time grid.  A linear
   interpolant of a sine resolves the carrier only when there are enough
   samples per period; 20 is the documented minimum. *)
let min_samples_per_period = 20.0

(* Parse a drive payload and sample its envelope on the time grid.  Defaults
   keep legacy baseband behaviour (cosine, 1.0 peak, 20 ns, 0.1 ns sampling,
   lab frame).  In the lab frame with a carrier, require at least 20 samples
   per carrier period so linear interpolation of the emitted samples is
   faithful; the rotating frame avoids that sampling constraint. *)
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
  let rise_ns = match field "rise_ns" with
    | `Null -> None | `Float v -> Some v | `Int v -> Some (float_of_int v)
    | _ -> input_error "drive field \"rise_ns\" must be a number" in
  let drag_coeff = float_field "drag_coeff" 0.0 in
  let carrier_ghz = float_field "carrier_ghz" 0.0 in
  let phase = float_field "phase" 0.0 in
  let frame = string_field "frame" "lab" in
  if duration <= 0.0 || sample_dt <= 0.0 then
    input_error "drive duration and sample_dt must be positive";
  if not (Float.is_finite carrier_ghz) || carrier_ghz < 0.0 then
    input_error "drive carrier_ghz must be a finite nonnegative frequency in GHz";
  if not (Float.is_finite phase) then input_error "drive phase must be finite";
  if frame <> "lab" && frame <> "rotating" then
    input_error "drive frame must be \"lab\" or \"rotating\"";
  if carrier_ghz > 0.0 && frame = "lab" then (
    let samples_per_period = 1.0 /. (carrier_ghz *. sample_dt) in
    if samples_per_period < min_samples_per_period then
      input_error
        "carrier_ghz %.6g needs at least %.0f samples per period (got %.3g); \
         reduce sample_dt to <= %.6g ns or use frame \"rotating\""
        carrier_ghz min_samples_per_period samples_per_period
        (1.0 /. (min_samples_per_period *. carrier_ghz)));
  let sample_count = int_of_float (Float.round (duration /. sample_dt)) + 1 in
  let time_points = Array.init sample_count (fun i -> float_of_int i *. sample_dt) in
  let waveform_shape =
    match shape with
    | "erf_flat_top" ->
        let rise_ns =
          match rise_ns with
          | Some value -> value
          | None -> input_error "drive shape \"erf_flat_top\" requires rise_ns"
        in
        if not (Float.is_finite rise_ns) || rise_ns <= 0.0 then
          input_error "drive rise_ns must be positive and finite";
        if not (2.0 *. rise_ns < duration) then
          input_error
            "drive rise_ns must satisfy 2*rise_ns < duration (got rise_ns %g ns, duration %g ns)"
            rise_ns duration;
        Waveform.Shape.Erf_flat_top { rise_ns }
    | other ->
        (match rise_ns with
        | Some _ ->
            input_error
              "drive field \"rise_ns\" is only valid for shape \"erf_flat_top\""
        | None -> ());
        (try Waveform.Shape.of_string other
         with Invalid_argument message ->
           input_error "drive field \"shape\": %s" message)
  in
  let envelope = {
    Waveform.Envelope.shape = waveform_shape;
    duration; peak_amp; sigma; drag_coeff; anharmonicity = -0.25;
  } in
  let drive_samples = Waveform.Envelope.samples envelope time_points in
  ignore (string_field "observable" "number");
  { time_points; drive_samples; carrier_ghz; phase; frame }

(* Build the Hamiltonian program and expose its last operation (the explicit
   truncation) as the base operand for the drive/gate dataflow. *)
let build_hamiltonian_model_ops (model : Hamiltonian.t) =
  let ham_result = Hamiltonian.build ~store_intermediates:false model in
  let ops = ref [] in
  let add op = let idx = List.length !ops in ops := op :: !ops; idx in
  List.iter (fun op -> ignore (add op)) ham_result.program.Ir.ops;
  let truncated_index = List.length !ops - 1 in
  (ops, truncated_index, model)

(* A zero carrier and zero phase is the legacy baseband convention; callers
   keep its samples byte-for-byte for fixture compatibility. *)
let is_baseband (drive : drive_spec) = drive.carrier_ghz = 0.0 && drive.phase = 0.0

(* Physical real drive in the lab frame: Re[z(t) exp(i (omega t + phase))].
   For the legacy baseband drive (carrier = phase = 0) the caller keeps the
   original complex samples byte-for-byte. *)
let lab_frame_samples (drive : drive_spec) =
  if is_baseband drive then drive.drive_samples
  else
    let omega = 2.0 *. Float.pi *. drive.carrier_ghz in
    Array.mapi
      (fun i sample ->
        let theta = (omega *. drive.time_points.(i)) +. drive.phase in
        let value = (sample.Ir.re *. Float.cos theta) -. (sample.Ir.im *. Float.sin theta) in
        Ir.real value)
      drive.drive_samples

(* Map the JSON observable name to the IR operator kind; unknown names fail
   loudly. *)
let observable_kind_of_string = function
  | "number" -> Ir.Number
  | "phase" -> Ir.Phase
  | "charge" -> Ir.Charge
  | _ -> input_error "observable must be number, phase, or charge"

(* Add the rotating-frame dataflow: eigenbasis of the truncated Hamiltonian,
   static Hamiltonian diag(E) - omega*K, and the nearest-level (band +1/-1)
   Hermitian quadrature pair of the transformed charge operator. *)
let add_rotating_frame add (model : Hamiltonian.t) truncated_index carrier_ghz =
  let nlevel = model.Hamiltonian.nlevel in
  let spectrum = add (Ir.DiagonalizeOperand { matrix = truncated_index }) in
  let eigenvalues = add (Ir.Eigenvalues { spectrum }) in
  let eigenvectors = add (Ir.Eigenvectors { spectrum }) in
  let eigenvectors_dag = add (Ir.Adjoint { operand = eigenvectors }) in
  let number =
    add (Ir.BuildOperator { kind = Ir.Number; nlevel; qubit_index = 0 })
  in
  let omega = 2.0 *. Float.pi *. carrier_ghz in
  let shifted_number =
    add (Ir.Scale { operand = number; factor = Ir.real (-.omega) })
  in
  let static_rot =
    add (Ir.Add { operands = [ eigenvalues; shifted_number ] })
  in
  let charge =
    add (Ir.BuildOperator { kind = Ir.Charge; nlevel; qubit_index = 0 })
  in
  let transform_operator operand =
    let right = add (Ir.Matmul { operands = [ operand; eigenvectors ] }) in
    add (Ir.Matmul { operands = [ eigenvectors_dag; right ] })
  in
  let charge_rot = transform_operator charge in
  let band_plus = add (Ir.Band { operand = charge_rot; offset = 1 }) in
  let band_minus = add (Ir.Adjoint { operand = band_plus }) in
  let quadrature_x =
    add (Ir.Add { operands = [ band_plus; band_minus ] })
  in
  let neg_band_plus =
    add (Ir.Scale { operand = band_plus; factor = Ir.real (-1.0) })
  in
  let band_difference =
    add (Ir.Add { operands = [ band_minus; neg_band_plus ] })
  in
  let quadrature_y =
    add (Ir.Scale { operand = band_difference; factor = Ir.complex 0.0 1.0 })
  in
  (static_rot, eigenvectors_dag, quadrature_x, quadrature_y, transform_operator)

(* Rotate the complex envelope by the drive phase and split it into the two
   real coefficients of the rotating-frame quadratures (0.5 * I, -0.5 * Q for
   the charge convention used by [add_rotating_frame]). *)
let rotating_envelope_coefficients (drive : drive_spec) =
  let phi = drive.phase in
  let cos_phi = Float.cos phi in
  let sin_phi = Float.sin phi in
  Array.map
    (fun sample ->
      let in_phase = (sample.Ir.re *. cos_phi) -. (sample.Ir.im *. sin_phi) in
      let quadrature = (sample.Ir.re *. sin_phi) +. (sample.Ir.im *. cos_phi) in
      (0.5 *. in_phase, -0.5 *. quadrature))
    drive.drive_samples

(* Build a driven single-mode program.  Rotating frame: diagonalized static
   frame minus omega*N and nearest-level quadratures; lab frame: truncated
   Hamiltonian driven by the oscillating charge samples.  Both store the final
   evolution and the requested observable expectation. *)
let compile_drive_model (model : Hamiltonian.t) json =
  if List.length model.nlevel <> 1 then
    input_error "--drive requires exactly one circuit mode";
  let drive = parse_drive_json json in
  if drive.frame = "rotating" && drive.carrier_ghz <= 0.0 then
    input_error "rotating frame requires a positive carrier_ghz";
  let observable = match json with
    | `Assoc fields ->
        (match List.assoc_opt "observable" fields with Some (`String s) -> s | _ -> "number")
    | _ -> "number" in
  let time_points = drive.time_points in
  let ops, truncated_index, model = build_hamiltonian_model_ops model in
  let add op = let idx = List.length !ops in ops := op :: !ops; idx in
  let observable_kind = observable_kind_of_string observable in
  let evolve_index =
    if drive.frame = "rotating" then (
      let dimension = List.hd model.Hamiltonian.nlevel in
      let (static_rot, _eigenvectors_dag, quadrature_x, quadrature_y, transform_operator) =
        add_rotating_frame add model truncated_index drive.carrier_ghz
      in
      let observable_index =
        let raw = add (Ir.BuildOperator { kind = observable_kind; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 }) in
        transform_operator raw
      in
      let coefficients = rotating_envelope_coefficients drive in
      let x_samples = Array.to_list (Array.map (fun (x, _) -> Ir.real x) coefficients) in
      let y_samples = Array.to_list (Array.map (fun (_, y) -> Ir.real y) coefficients) in
      let initial_state =
        Array.init dimension (fun i -> Ir.real (if i = 0 then 1.0 else 0.0))
      in
      let evolve_index =
        add (Ir.Evolve {
            static_hamiltonian = None;
            static_hamiltonian_operand = Some static_rot;
            drive_operators = [];
            drive_operands = [ quadrature_x; quadrature_y ];
            drive_samples = [ x_samples; y_samples ];
            time_points;
            initial_state = Some initial_state;
            initial_state_operand = None;
            collapse_operators = [];
            collapse_operands = [];
          })
      in
      let expectation_index =
        add (Ir.Expectation { state = evolve_index; operator = observable_index })
      in
      ignore (add (Ir.StoreResult { label = "driven_evolution"; operand = evolve_index }));
      ignore (add (Ir.StoreResult { label = "observable"; operand = expectation_index }));
      evolve_index)
    else (
      let charge_index =
        add (Ir.BuildOperator { kind = Ir.Charge; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
      in
      let observable_index =
        add (Ir.BuildOperator { kind = observable_kind; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
      in
      let drive_samples = Array.to_list (lab_frame_samples drive) in
      let evolve_index =
        add (Ir.Evolve {
            static_hamiltonian = None;
            static_hamiltonian_operand = Some truncated_index;
            drive_operators = [];
            drive_operands = [charge_index];
            drive_samples = [drive_samples];
            time_points;
            initial_state = None;
            initial_state_operand = None;
            collapse_operators = [];
            collapse_operands = [];
          })
      in
      let expectation_index =
        add (Ir.Expectation { state = evolve_index; operator = observable_index })
      in
      ignore (add (Ir.StoreResult { label = "driven_evolution"; operand = evolve_index }));
      ignore (add (Ir.StoreResult { label = "observable"; operand = expectation_index }));
      evolve_index)
  in
  ignore evolve_index;
  { Ir.ops = List.rev !ops }

let compile_drive_json spec json =
  compile_drive_model (Hamiltonian.of_circuit_spec spec) json

(* Build a gate-fidelity program.  Three paths are preserved for fixture
   compatibility: legacy baseband (historical samples plus an explicit
   rotating phase shift), modern rotating frame (real envelope on transformed
   quadratures, basis kets pulled back into the eigenbasis), and lab frame
   (carrier samples on the charge operator). *)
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
  let legacy_baseband = is_baseband drive in
  let frame = drive.frame in
  if (not legacy_baseband) && frame = "rotating" && drive.carrier_ghz <= 0.0 then
    input_error "rotating frame requires a positive carrier_ghz";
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
  let gate_index =
    if legacy_baseband then (
      (* Baseband --gate keeps the historical program byte-for-byte.  Its
         legacy frame=rotating correction becomes an explicit phase shift
         computed here, so the engine has no frame interpretation. *)
      let charge_index =
        add (Ir.BuildOperator { kind = Ir.Charge; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
      in
      let duration =
        drive.time_points.(Array.length drive.time_points - 1) -. drive.time_points.(0)
      in
      let phase_shift_rad =
        if frame = "rotating" then 2.0 *. Float.pi *. f01 *. duration else 0.0
      in
      add (Ir.GateFidelity {
          static_hamiltonian_operand = truncated_index;
          drive_operand = charge_index;
          drive_samples = Array.to_list drive.drive_samples;
          time_points = drive.time_points;
          basis;
          basis_operands = [];
          target_unitary = target;
          phase_shift_rad;
        }))
    else if frame = "rotating" then (
      if Array.exists (fun sample -> sample.Ir.im <> 0.0) drive.drive_samples then
        input_error
          "rotating-frame --gate requires a real envelope (zero DRAG quadrature); \
           use frame \"lab\" for a DRAG pulse";
      let (static_rot, eigenvectors_dag, quadrature_x, quadrature_y, _transform_operator) =
        add_rotating_frame add model truncated_index drive.carrier_ghz
      in
      let cos_phi = Float.cos drive.phase in
      let sin_phi = Float.sin drive.phase in
      let x_part =
        add (Ir.Scale { operand = quadrature_x; factor = Ir.real cos_phi })
      in
      let y_part =
        add (Ir.Scale { operand = quadrature_y; factor = Ir.real (-.sin_phi) })
      in
      let drive_operand =
        add (Ir.Add { operands = [ x_part; y_part ] })
      in
      let drive_samples =
        Array.to_list
          (Array.map (fun sample -> Ir.real (0.5 *. sample.Ir.re)) drive.drive_samples)
      in
      let basis_operands =
        List.map
          (fun ket ->
            add (Ir.ApplyMatrix { operator = eigenvectors_dag; vector = ket }))
          (Array.to_list basis)
      in
      (* The program is already in the chosen frame, so no post-hoc free
         precession correction is applied by gate_fidelity. *)
      add (Ir.GateFidelity {
          static_hamiltonian_operand = static_rot;
          drive_operand;
          drive_samples;
          time_points = drive.time_points;
          basis = [||];
          basis_operands;
          target_unitary = target;
          phase_shift_rad = 0.0;
        }))
    else (
      let charge_index =
        add (Ir.BuildOperator { kind = Ir.Charge; nlevel = model.Hamiltonian.nlevel; qubit_index = 0 })
      in
      let drive_samples = Array.to_list (lab_frame_samples drive) in
      add (Ir.GateFidelity {
          static_hamiltonian_operand = truncated_index;
          drive_operand = charge_index;
          drive_samples;
          time_points = drive.time_points;
          basis;
          basis_operands = [];
          target_unitary = target;
          phase_shift_rad = 0.0;
        }))
  in
  ignore (add (Ir.StoreResult { label = "gate"; operand = gate_index }));
  { Ir.ops = List.rev !ops }

let compile_gate_json spec json =
  compile_gate_model (Hamiltonian.of_circuit_spec spec) json
