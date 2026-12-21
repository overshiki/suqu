(* Experiment-grid compiler: expands devices x patches x shots into branch
   programs, chunks them to target capability limits, and fuses each chunk
   into one IR program with prefixed result labels.  The emitted manifest maps
   each fused program back to its branches and expected result labels. *)

type output = {
  ir_json : Yojson.Safe.t;
  manifest_json : Yojson.Safe.t;
  chunk_count : int;
  branch_count : int;
}

type branch = {
  prefix : string;
  device : string;
  patch_index : int;
  point_index : int;
  shot : int;
  axes : (string * Yojson.Safe.t) list;
  labels : string list;
  program : Ir.program;
  dim : int;
  cases : int;
  est_bytes : int;
}

let assoc_field name fields = List.assoc_opt name fields

let string_field ~default name fields =
  match assoc_field name fields with
  | None | Some `Null -> default
  | Some (`String value) -> value
  | Some _ -> Frontend.input_error "grid field %S must be a string" name

let int_field ~default name fields =
  match assoc_field name fields with
  | None | Some `Null -> default
  | Some (`Int value) -> value
  | Some _ -> Frontend.input_error "grid field %S must be an integer" name

let object_fields ~context = function
  | `Assoc fields -> fields
  | _ -> Frontend.input_error "%s must be a JSON object" context

(* Shallow JSON object merge used for grid base + point overrides; later
   keys replace earlier ones. *)
let merge_json_objects (base : Yojson.Safe.t) (overrides : Yojson.Safe.t) : Yojson.Safe.t =
  let base_fields = object_fields ~context:"experiment base" base in
  let override_fields = object_fields ~context:"experiment point" overrides in
  let merged =
    List.fold_left
      (fun acc (key, value) ->
        (key, value) :: List.filter (fun (existing, _) -> existing <> key) acc)
      base_fields override_fields
  in
  `Assoc (List.rev merged)

(* Cartesian product of named axes, preserving declaration order. *)
let rec product_lists (axes : (string * Yojson.Safe.t) list) : (string * Yojson.Safe.t) list list =
  match axes with
  | [] -> [ [] ]
  | (key, `List items) :: rest ->
      let tails = product_lists rest in
      List.concat_map (fun item -> List.map (fun tail -> (key, item) :: tail) tails) items
  | (key, _) :: _ ->
      Frontend.input_error "grid axis %S must be an array of values" key

(* Expand an experiment's "points" or "axes" into (merged JSON, axis fields)
   pairs.  "points" and "axes" are mutually exclusive. *)
let expand_points (experiment_fields : (string * Yojson.Safe.t) list) =
  let base =
    match assoc_field "base" experiment_fields with
    | None -> `Assoc []
    | Some value -> value
  in
  match (assoc_field "points" experiment_fields, assoc_field "axes" experiment_fields) with
  | Some _, Some _ ->
      Frontend.input_error "grid experiment cannot specify both \"points\" and \"axes\""
  | Some (`List points), None ->
      if points = [] then Frontend.input_error "grid experiment \"points\" must not be empty";
      List.map
        (fun point ->
          let fields = object_fields ~context:"experiment point" point in
          (merge_json_objects base point, fields))
        points
  | Some _, None -> Frontend.input_error "grid experiment \"points\" must be an array"
  | None, Some axes_json ->
      let axes = object_fields ~context:"experiment axes" axes_json in
      let combinations = product_lists axes in
      if combinations = [] then Frontend.input_error "grid experiment \"axes\" must not be empty";
      List.map
        (fun combo ->
          let overrides = `Assoc combo in
          (merge_json_objects base overrides, combo))
        combinations
  | None, None -> [ (base, []) ]

(* Resolve a device circuit_path relative to the grid file's directory first,
   then relative to the current directory. *)
let resolve_circuit_path ~base_dir path =
  let candidate = Filename.concat base_dir path in
  if Sys.file_exists candidate then candidate
  else if Sys.file_exists path then path
  else Frontend.input_error "circuit_path %S not found (looked in %S and CWD)" path base_dir

let load_json_file path =
  try Yojson.Safe.from_file path with
  | Yojson.Json_error message ->
      Frontend.input_error "failed to parse JSON %S: %s" path message

let stored_labels (program : Ir.program) =
  List.filter_map
    (function Ir.StoreResult { label; _ } -> Some label | _ -> None)
    program.Ir.ops

let patch_keys = ["capac"; "induc"; "resis"; "flux"; "junc_ratio"; "charges"]

let extract_patch_overrides fields =
  List.filter (fun (key, _) -> List.mem key patch_keys) fields

(* Dispatch one branch to the appropriate front-end compiler.  Patches are
   applied transactionally to the parameterized workflow; "drive"/"gate" pass
   the point's merged JSON to the mode-specific compiler. *)
let compile_branch_program ~kind ~spec ~snapshot ~experiment_json =
  let structure = spec.Ast.structure_index in
  let model = snapshot.Parameterized.hamiltonian.Hamiltonian.model in
  match kind with
  | "ec" -> Frontend.compile_ec_matrix snapshot.Parameterized.ec
  | "hamiltonian" | "patch" -> Parameterized.rebuild_program snapshot
  | "spectrum" -> Frontend.compile_hamiltonian_model ~structure ~spectrum:true model
  | "coupling" -> Frontend.compile_hamiltonian_model ~structure ~coupling:true model
  | "drive" -> Frontend.compile_drive_model model experiment_json
  | "gate" -> Frontend.compile_gate_model model experiment_json
  | other ->
      Frontend.input_error
        "unknown grid experiment kind %S (expected ec, hamiltonian, patch, spectrum, coupling, drive, or gate)"
        other

let choose first fallback = match first with Some _ -> first | None -> fallback

(* Expand one device into all patch/point/shot branches.  Axis fields that
   are patch parameters override the device patch; the workflow is rebuilt
   fresh for every branch (no cache). *)
let expand_device ~base_dir ~default_experiment device_json =
  let fields = object_fields ~context:"grid device" device_json in
  let name = string_field ~default:"device" "name" fields in
  let spec_json =
    match (assoc_field "circuit" fields, assoc_field "circuit_path" fields) with
    | Some circuit, None -> circuit
    | None, Some (`String path) -> load_json_file (resolve_circuit_path ~base_dir path)
    | Some _, Some _ ->
        Frontend.input_error "device %S cannot specify both circuit and circuit_path" name
    | None, Some _ -> Frontend.input_error "device %S circuit_path must be a string" name
    | None, None -> Frontend.input_error "device %S requires circuit or circuit_path" name
  in
  let spec = Frontend.parse_circuit_spec spec_json in
  Frontend.validate_circuit_spec spec;
  let workflow = Parameterized.make spec in
  let patches =
    match assoc_field "patches" fields with
    | None -> [ Parameterized.empty_patch ]
    | Some (`List []) -> Frontend.input_error "device %S patches must not be empty" name
    | Some (`List values) -> List.map Frontend.parse_parameter_patch values
    | Some _ -> Frontend.input_error "device %S patches must be an array" name
  in
  let experiment_fields =
    match assoc_field "experiment" fields with
    | Some value -> object_fields ~context:"device experiment" value
    | None -> default_experiment
  in
  let kind = string_field ~default:"patch" "kind" experiment_fields in
  let shots = int_field ~default:1 "shots" experiment_fields in
  if shots < 1 then Frontend.input_error "device %S shots must be positive" name;
  let points = expand_points experiment_fields in
  let dim = List.fold_left ( * ) 1 spec.Ast.trunc_ener_level in
  List.concat_map
    (fun ((patch_index, patch) : int * Parameterized.patch) ->
      List.concat_map
        (fun (point_index, (experiment_json, axes)) ->
          let extra_patch = Frontend.parse_parameter_patch (`Assoc (extract_patch_overrides axes)) in
          let combined_patch =
            {
              Parameterized.capac = choose extra_patch.capac patch.capac;
              induc = choose extra_patch.induc patch.induc;
              resis = choose extra_patch.resis patch.resis;
              flux = choose extra_patch.flux patch.flux;
              junc_ratio = choose extra_patch.junc_ratio patch.junc_ratio;
              charges = choose extra_patch.charges patch.charges;
            }
          in
          let snapshot = Parameterized.rebuild workflow combined_patch in
          let program =
            compile_branch_program ~kind ~spec ~snapshot ~experiment_json
          in
          let labels = stored_labels program in
          let cases, est_bytes =
            match kind with
            | "drive" | "gate" ->
                let t = match program.Ir.ops with
                  | _ ->
                      List.fold_left
                        (fun acc -> function
                          | Ir.Evolve { time_points; _ } -> max acc (Array.length time_points)
                          | Ir.GateFidelity { time_points; _ } -> max acc (Array.length time_points)
                          | _ -> acc)
                        1 program.Ir.ops
                in
                (1, 16 * ((4 * dim * dim) + (2 * dim * t) + 4096))
            | _ -> (0, 16 * (4 * dim * dim + 1024))
          in
          List.init shots (fun shot ->
              let prefix = Printf.sprintf "%s/p%d/x%d/s%d" name patch_index point_index shot in
              {
                prefix;
                device = name;
                patch_index;
                point_index;
                shot;
                axes;
                labels;
                program;
                dim;
                cases;
                est_bytes;
              }))
        (List.mapi (fun i point -> (i, point)) points))
    (List.mapi (fun i patch -> (i, patch)) patches)

(* Greedy chunking by batch-case count and estimated memory.  In strict mode
   an individual branch exceeding max_ket_dim or the memory budget is a hard
   input error instead of a chunking hint. *)
let chunk_branches ~capabilities ~strict branches =
  let rec loop current current_cases current_bytes chunks = function
    | [] ->
        if current = [] then List.rev chunks else List.rev (List.rev current :: chunks)
    | (branch : branch) :: rest ->
        let over_cases = current_cases + branch.cases > capabilities.Backend_capabilities.max_batch_cases in
        let over_bytes =
          current <> []
          && current_bytes + branch.est_bytes > capabilities.device_memory_budget_bytes
        in
        if over_cases || over_bytes then
          loop [ branch ] branch.cases branch.est_bytes (List.rev current :: chunks) rest
        else
          loop (branch :: current) (current_cases + branch.cases)
            (current_bytes + branch.est_bytes) chunks rest
  in
  if strict then
    List.iter
      (fun (branch : branch) ->
        if branch.cases > 0 && branch.dim > capabilities.max_ket_dim then
          Frontend.input_error
            "branch %s has dimension %d exceeding target max_ket_dim %d (--strict-target)"
            branch.prefix branch.dim capabilities.max_ket_dim;
        if branch.est_bytes > capabilities.device_memory_budget_bytes then
          Frontend.input_error "branch %s exceeds target device memory budget (--strict-target)"
            branch.prefix)
      branches;
  loop [] 0 0 [] branches

let result_entry (branch : branch) label =
  `Assoc
    [
      ("label", `String (branch.prefix ^ "/" ^ label));
      ("device", `String branch.device);
      ("patch_index", `Int branch.patch_index);
      ("point_index", `Int branch.point_index);
      ("shot", `Int branch.shot);
      ("axes", `Assoc branch.axes);
    ]

(* Top-level grid compilation: expand, chunk, fuse each chunk, and build both
   the engine IR JSON (one program or {"programs":[...]}) and the manifest. *)
let compile ~base_dir ~capabilities ?(strict = false) ?(cse = true) json =
  let fields = object_fields ~context:"grid specification" json in
  let devices =
    match assoc_field "devices" fields with
    | Some (`List devices) when devices <> [] -> devices
    | Some (`List []) -> Frontend.input_error "grid \"devices\" must not be empty"
    | Some _ -> Frontend.input_error "grid \"devices\" must be a non-empty array"
    | None -> Frontend.input_error "grid specification requires \"devices\""
  in
  let default_experiment =
    match assoc_field "experiment" fields with
    | None -> []
    | Some value -> object_fields ~context:"grid experiment" value
  in
  let branches =
    List.concat_map (expand_device ~base_dir ~default_experiment) devices
  in
  if List.length branches > 1_000_000 then
    Frontend.input_error "grid expands to too many branches (%d)" (List.length branches);
  let chunks = chunk_branches ~capabilities ~strict branches in
  let fused_chunks =
    List.map
      (fun chunk ->
        let program =
          Fuse.fuse_programs ~cse (List.map (fun (b : branch) -> (b.prefix, b.program)) chunk)
        in
        (chunk, program))
      chunks
  in
  let ir_json =
    match fused_chunks with
    | [ (_, program) ] -> Ir.program_to_json program
    | _ ->
        `Assoc
          [
            ("version", `Int Ir.version);
            ("programs", `List (List.map (fun (_, p) -> Ir.program_to_json p) fused_chunks));
          ]
  in
  let chunk_entries =
    List.mapi
      (fun program_index ((chunk : branch list), program) ->
        `Assoc
          [
            ("program_index", `Int program_index);
            ("branch_count", `Int (List.length chunk));
            ("operation_count", `Int (List.length program.Ir.ops));
            ( "estimated_device_bytes",
              `Int (List.fold_left (fun acc (b : branch) -> acc + b.est_bytes) 0 chunk) );
            ( "results",
              `List
                (List.concat_map
                   (fun (b : branch) -> List.map (result_entry b) b.labels)
                   chunk) );
          ])
      fused_chunks
  in
  let manifest_json =
    `Assoc
      [
        ("version", `Int 1);
        ("target", `String capabilities.Backend_capabilities.target_name);
        ("chunk_count", `Int (List.length chunks));
        ("branch_count", `Int (List.length branches));
        ("chunks", `List chunk_entries);
      ]
  in
  { ir_json; manifest_json; chunk_count = List.length chunks; branch_count = List.length branches }
