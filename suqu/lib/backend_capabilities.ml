(* Backend capability descriptor.  The default targets describe what the CPU
   Eigen engine and CUDA backend accept; a JSON file may override limits, but
   never the IR version or precision (currently Fp64 only). *)

type precision = Fp64

type t = {
  target_name : string;
  ir_version : int;
  supported_ops : string list;
  precision : precision;
  max_ket_dim : int;
  max_lindblad_dim : int;
  max_drives : int;
  max_collapse_ops : int;
  eig_gpu_min_dim : int;
  max_batch_cases : int;
  device_memory_budget_bytes : int;
  sm_count : int option;
}

let all_ops =
  [
    "diagonalize";
    "diagonalize_operand";
    "literal_matrix";
    "build_operator";
    "identity";
    "kronecker_product";
    "matmul";
    "scale";
    "add";
    "truncate";
    "eigenvectors";
    "eigenvalues";
    "adjoint";
    "band";
    "apply_matrix";
    "evolve";
    "analyze_spectrum";
    "coupling_metrics";
    "expectation";
    "gate_fidelity";
    "store_result";
  ]

let cpu_default =
  {
    target_name = "cpu-eigen";
    ir_version = Ir.version;
    supported_ops = all_ops;
    precision = Fp64;
    max_ket_dim = max_int;
    max_lindblad_dim = max_int;
    max_drives = max_int;
    max_collapse_ops = max_int;
    eig_gpu_min_dim = max_int;
    max_batch_cases = max_int;
    device_memory_budget_bytes = max_int;
    sm_count = None;
  }

let cuda_default =
  {
    target_name = "cuda-generic";
    ir_version = Ir.version;
    supported_ops = all_ops;
    precision = Fp64;
    max_ket_dim = 512;
    max_lindblad_dim = 64;
    max_drives = max_int;
    max_collapse_ops = 3;
    eig_gpu_min_dim = 1536;
    max_batch_cases = 65536;
    device_memory_budget_bytes = 24_000_000_000;
    sm_count = None;
  }

(* Select the built-in capability profile for a CLI target name. *)
let for_target = function
  | "cpu" -> cpu_default
  | "cuda" -> cuda_default
  | other -> invalid_arg (Printf.sprintf "unknown compilation target %S (expected cpu or cuda)" other)

let supports t op = List.mem op t.supported_ops

(* Read an optional positive integer capability field, accepting JSON [Int]
   and [Intlit] forms and rejecting zero/negative/non-integer values. *)
let positive_int_field ~default name fields =
  match List.assoc_opt name fields with
  | None | Some `Null -> default
  | Some (`Int value) when value > 0 -> value
  | Some (`Intlit text) -> (
      match int_of_string_opt text with
      | Some value when value > 0 -> value
      | _ -> invalid_arg (Printf.sprintf "capability field %S must be a positive integer" name))
  | Some _ -> invalid_arg (Printf.sprintf "capability field %S must be a positive integer" name)

(* Overlay a JSON capability object on the base profile.  Absent fields keep
   their base values; present fields are strictly type- and sign-checked. *)
let with_json base json =
  let fields =
    match json with
    | `Assoc fields -> fields
    | _ -> invalid_arg "backend capabilities must be a JSON object"
  in
  let target_name =
    match List.assoc_opt "target_name" fields with
    | None | Some `Null -> base.target_name
    | Some (`String value) -> value
    | Some _ -> invalid_arg "capability field \"target_name\" must be a string"
  in
  let ir_version = positive_int_field ~default:base.ir_version "ir_version" fields in
  if ir_version <> Ir.version then
    invalid_arg (Printf.sprintf "unsupported backend IR version %d" ir_version);
  let supported_ops =
    match List.assoc_opt "supported_ops" fields with
    | None | Some `Null -> base.supported_ops
    | Some (`List values) ->
        List.map
          (function
            | `String op -> op
            | _ -> invalid_arg "capability field \"supported_ops\" must contain strings")
          values
    | Some _ -> invalid_arg "capability field \"supported_ops\" must be an array"
  in
  let precision =
    match List.assoc_opt "precision" fields with
    | None | Some `Null -> base.precision
    | Some (`String "fp64") -> Fp64
    | Some _ -> invalid_arg "capability field \"precision\" must be \"fp64\""
  in
  let sm_count =
    match List.assoc_opt "sm_count" fields with
    | None | Some `Null -> base.sm_count
    | Some (`Int value) when value > 0 -> Some value
    | Some _ -> invalid_arg "capability field \"sm_count\" must be a positive integer or null"
  in
  {
    target_name;
    ir_version;
    supported_ops;
    precision;
    max_ket_dim = positive_int_field ~default:base.max_ket_dim "max_ket_dim" fields;
    max_lindblad_dim = positive_int_field ~default:base.max_lindblad_dim "max_lindblad_dim" fields;
    max_drives = positive_int_field ~default:base.max_drives "max_drives" fields;
    max_collapse_ops = positive_int_field ~default:base.max_collapse_ops "max_collapse_ops" fields;
    eig_gpu_min_dim = positive_int_field ~default:base.eig_gpu_min_dim "eig_gpu_min_dim" fields;
    max_batch_cases = positive_int_field ~default:base.max_batch_cases "max_batch_cases" fields;
    device_memory_budget_bytes =
      positive_int_field ~default:base.device_memory_budget_bytes "device_memory_budget_bytes" fields;
    sm_count;
  }

(* Load and overlay a capabilities file; parse failures become [Invalid_argument]
   so the CLI can report them uniformly. *)
let of_file base path =
  let json =
    try Yojson.Safe.from_file path with
    | Yojson.Json_error message ->
        invalid_arg (Printf.sprintf "failed to parse capabilities JSON: %s" message)
  in
  with_json base json
