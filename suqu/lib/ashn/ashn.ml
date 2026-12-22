(* AshN v1 instruction set.  Kept independent from QCIS: all names, legality
   rules, phase conventions and compilation encodings are AshN-owned. *)

exception Input_error = Frontend.Input_error

type single_qubit_gate = PiHalf | Pi

type controls = {
  omega1_over_2pi_ghz : float;
  omega2_over_2pi_ghz : float;
  detuning_over_2pi_ghz : float;
  duration_ns : float;
}

type barrier = { line : int; targets : string list }

type instruction =
  | Single of {
      line : int;
      gate : single_qubit_gate;
      qubit : string;
      phase_rad : float;
    }
  | B of { line : int; qubits : string * string }
  | AshN of {
      line : int;
      qubits : string * string;
      controls : controls option;
    }
  | Idle of { line : int; qubit : string; duration_ns : float }
  | Measure of { line : int; qubits : string list }
  | Barrier of barrier

type block = {
  instructions : instruction list;
  barrier : barrier option;
}

type program = {
  instructions : instruction list;
  blocks : block list;
}

let error line fmt =
  Printf.ksprintf
    (fun message -> raise (Input_error (Printf.sprintf "AshN line %d: %s" line message)))
    fmt

let single_gate_name = function PiHalf -> "PiHalf" | Pi -> "Pi"

let single_gate_of_string = function
  | "PiHalf" -> Some PiHalf
  | "Pi" -> Some Pi
  | _ -> None

let is_valid_target_name name =
  let length = String.length name in
  if length = 0 then false
  else
    let valid_char = function
      | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
      | _ -> false
    in
    valid_char name.[0] && String.for_all valid_char name

let require_target_name line ~role name =
  if not (is_valid_target_name name) then
    error line "invalid %s %S (expected a non-empty identifier)" role name;
  name

let require_pair line (q0, q1) =
  ignore (require_target_name line ~role:"qubit target" q0);
  ignore (require_target_name line ~role:"qubit target" q1);
  if q0 = q1 then
    error line "two-qubit AshN operations require two distinct qubits (got %S)"
      q0;
  (q0, q1)

let check_unique line ~what targets =
  let seen = Hashtbl.create (List.length targets) in
  List.iter
    (fun target ->
      if Hashtbl.mem seen target then
        error line "duplicate %s target %S" what target;
      Hashtbl.add seen target ())
    targets

let validate_controls ~line (controls : controls) =
  List.iter
    (fun (name, value) ->
      if not (Float.is_finite value) then
        error line "%s must be finite (got %g)" name value)
    [
      ("omega1_over_2pi_ghz", controls.omega1_over_2pi_ghz);
      ("omega2_over_2pi_ghz", controls.omega2_over_2pi_ghz);
      ("detuning_over_2pi_ghz", controls.detuning_over_2pi_ghz);
    ];
  if
    not
      (Float.is_finite controls.duration_ns
      && controls.duration_ns > 0.0)
  then
    error line "duration_ns must be a positive finite duration (got %g)"
      controls.duration_ns

let validate_instruction (instruction : instruction) =
  match instruction with
  | Single { line; gate = _; qubit; phase_rad } ->
      ignore (require_target_name line ~role:"qubit target" qubit);
      if not (Float.is_finite phase_rad) then
        error line "drive phase must be finite (got %g)" phase_rad
  | B { line; qubits } -> ignore (require_pair line qubits)
  | AshN { line; qubits; controls } ->
      ignore (require_pair line qubits);
      (match controls with
      | Some controls -> validate_controls ~line controls
      | None -> ())
  | Idle { line; qubit; duration_ns } ->
      ignore (require_target_name line ~role:"qubit target" qubit);
      if
        not
          (Float.is_finite duration_ns
          && duration_ns > 0.0)
      then
        error line "idle duration must be a positive finite number of ns (got %g)"
          duration_ns
  | Measure { line; qubits } ->
      if qubits = [] then
        error line "measurement M requires at least one qubit target";
      List.iter
        (fun qubit -> ignore (require_target_name line ~role:"qubit target" qubit))
        qubits;
      check_unique line ~what:"measurement" qubits
  | Barrier { line; targets } ->
      if targets = [] then error line "barrier requires at least one target";
      List.iter
        (fun target -> ignore (require_target_name line ~role:"barrier target" target))
        targets;
      check_unique line ~what:"barrier" targets

(* Program-level rule: a single terminal measurement M, with no gates/idles/
   pair pulses after it.  Barriers may still terminate a block around it. *)
let validate_program (program : program) =
  let seen_measure = ref false in
  List.iter
    (fun instruction ->
      validate_instruction instruction;
      match instruction with
      | Measure { line; _ } ->
          if !seen_measure then
            error line "only one terminal measurement M is allowed";
          seen_measure := true
      | Barrier _ -> ()
      | Single { line; _ } | B { line; _ } | AshN { line; _ } | Idle { line; _ } ->
          if !seen_measure then
            error line "instruction after terminal measurement M")
    program.instructions

(* Split a flat instruction list into parallel blocks at barriers.  The
   barrier belongs to the block it terminates. *)
let build_blocks instructions =
  let blocks = ref [] in
  let current = ref [] in
  List.iter
    (fun instruction ->
      match instruction with
      | Barrier barrier ->
          blocks :=
            { instructions = List.rev !current; barrier = Some barrier } :: !blocks;
          current := []
      | other -> current := other :: !current)
    instructions;
  if !current <> [] then
    blocks := { instructions = List.rev !current; barrier = None } :: !blocks;
  List.rev !blocks

let make_program instructions =
  let program = { instructions; blocks = build_blocks instructions } in
  validate_program program;
  program

let program_of_blocks blocks =
  let instructions = List.concat_map (fun (block : block) -> block.instructions) blocks in
  let program = { instructions; blocks } in
  validate_program program;
  program

(* Effective physical drive phase = intrinsic gate phase + accumulated
   virtual-Z, matching the convention used by the scheduler. *)
let drive_phase_rad phase_rad ~virtual_z_rad =
  if not (Float.is_finite phase_rad) then
    invalid_arg "Ashn.drive_phase_rad: phase_rad must be finite";
  if not (Float.is_finite virtual_z_rad) then
    invalid_arg "Ashn.drive_phase_rad: virtual_z_rad must be finite";
  phase_rad +. virtual_z_rad

let measurement_basis_rad ~virtual_z_rad =
  if not (Float.is_finite virtual_z_rad) then
    invalid_arg "Ashn.measurement_basis_rad: virtual_z_rad must be finite";
  virtual_z_rad

let location_of_line line = Compilation.make_location line

let line_of_location = function
  | Some (location : Compilation.location) -> location.line
  | None -> 1

let line_of_instruction = function
  | Single { line; _ }
  | B { line; _ }
  | AshN { line; _ }
  | Idle { line; _ }
  | Measure { line; _ }
  | Barrier { line; _ } ->
      line

let controls_parameters (controls : controls) =
  [
    ("omega1_over_2pi_ghz", Compilation.Physical_op.Parameter.Float controls.omega1_over_2pi_ghz);
    ("omega2_over_2pi_ghz", Compilation.Physical_op.Parameter.Float controls.omega2_over_2pi_ghz);
    ("detuning_over_2pi_ghz", Compilation.Physical_op.Parameter.Float controls.detuning_over_2pi_ghz);
    ("duration_ns", Compilation.Physical_op.Parameter.Float controls.duration_ns);
  ]

(* Encode one typed AshN instruction as a physical [ashn] operation.  Native
   [AshN] with no explicit controls omits the control parameters, meaning the
   pair calibration's default AshN profile is selected at scheduling time. *)
let physical_of_instruction (instruction : instruction) =
  let location = Some (location_of_line (line_of_instruction instruction)) in
  let physical =
    match instruction with
    | Single { gate; qubit; phase_rad; _ } ->
        Compilation.Physical_op.make ~isa:"ashn"
          ~name:(single_gate_name gate) ~targets:[ qubit ]
          ~parameters:[ ("phase_rad", Compilation.Physical_op.Parameter.Float phase_rad) ]
          ()
    | B { qubits = q0, q1; _ } ->
        Compilation.Physical_op.make ~isa:"ashn" ~name:"B"
          ~targets:[ q0; q1 ] ()
    | AshN { qubits = q0, q1; controls; _ } ->
        let parameters =
          match controls with
          | None -> []
          | Some controls -> controls_parameters controls
        in
        Compilation.Physical_op.make ~isa:"ashn" ~name:"AshN"
          ~targets:[ q0; q1 ] ~parameters ()
    | Idle { qubit; duration_ns; _ } ->
        Compilation.Physical_op.make ~isa:"ashn" ~name:"I"
          ~targets:[ qubit ]
          ~parameters:[ ("duration_ns", Compilation.Physical_op.Parameter.Float duration_ns) ]
          ()
    | Measure { qubits; _ } ->
        Compilation.Physical_op.make ~isa:"ashn" ~name:"M" ~targets:qubits ()
    | Barrier { targets; _ } ->
        Compilation.Physical_op.make ~isa:"ashn" ~name:"Barrier"
          ~targets ()
  in
  Compilation.located_physical ?location physical

let to_compilation_program (program : program) =
  Compilation.make_program
    (List.map physical_of_instruction program.instructions)

let float_parameter line parameters key =
  match List.assoc_opt key parameters with
  | Some (Compilation.Physical_op.Parameter.Float value) when Float.is_finite value -> value
  | Some (Compilation.Physical_op.Parameter.Float value) ->
      error line "physical parameter %S must be finite (got %g)" key value
  | Some _ -> error line "physical parameter %S must be a float" key
  | None -> error line "missing physical parameter %S" key

let check_allowed_parameters line ~allowed parameters =
  List.iter
    (fun (key, _) ->
      if not (List.mem key allowed) then
        error line "unexpected AshN physical parameter %S" key)
    parameters

let controls_of_parameters line parameters =
  check_allowed_parameters line
    ~allowed:
      [
        "omega1_over_2pi_ghz";
        "omega2_over_2pi_ghz";
        "detuning_over_2pi_ghz";
        "duration_ns";
      ]
    parameters;
  {
    omega1_over_2pi_ghz = float_parameter line parameters "omega1_over_2pi_ghz";
    omega2_over_2pi_ghz = float_parameter line parameters "omega2_over_2pi_ghz";
    detuning_over_2pi_ghz =
      float_parameter line parameters "detuning_over_2pi_ghz";
    duration_ns = float_parameter line parameters "duration_ns";
  }

(* Decode a completed [ashn] physical operation back into a typed
   instruction; abstract operations and foreign ISA operations are errors. *)
let instruction_of_physical (operation : Compilation.located_operation) =
  let line = line_of_location operation.location in
  match operation.operation with
  | Compilation.Abstract _ ->
      error line "abstract operation remained after AshN compilation"
  | Compilation.Physical physical ->
      let physical_name = physical.name in
      let targets = physical.targets in
      let parameters = physical.parameters in
      if Compilation.isa_id_to_string physical.isa <> "ashn" then
        error line "physical operation %S belongs to target %S, not ashn"
          physical_name (Compilation.isa_id_to_string physical.isa);
      (match single_gate_of_string physical_name with
      | Some gate -> (
          match targets with
          | [ qubit ] ->
              check_allowed_parameters line ~allowed:[ "phase_rad" ] parameters;
              let phase_rad = float_parameter line parameters "phase_rad" in
              Single { line; gate; qubit; phase_rad }
          | _ ->
              error line "AshN single-qubit gate %S requires exactly one qubit target"
                physical_name)
      | None -> (
          match physical_name with
          | "B" -> (
              match targets with
              | [ q0; q1 ] ->
                  check_allowed_parameters line ~allowed:[] parameters;
                  B { line; qubits = (q0, q1) }
              | _ ->
                  error line
                    "AshN physical operation B requires exactly two ordered qubit targets")
          | "AshN" -> (
              match targets with
              | [ q0; q1 ] ->
                  let controls =
                    match parameters with
                    | [] -> None
                    | _ -> Some (controls_of_parameters line parameters)
                  in
                  AshN { line; qubits = (q0, q1); controls }
              | _ ->
                  error line
                    "AshN physical operation AshN requires exactly two ordered qubit targets")
          | "I" -> (
              match targets with
              | [ qubit ] ->
                  check_allowed_parameters line ~allowed:[ "duration_ns" ] parameters;
                  let duration_ns = float_parameter line parameters "duration_ns" in
                  Idle { line; qubit; duration_ns }
              | _ ->
                  error line
                    "AshN physical operation I requires one qubit target and duration_ns")
          | "M" ->
              check_allowed_parameters line ~allowed:[] parameters;
              Measure { line; qubits = targets }
          | "Barrier" ->
              check_allowed_parameters line ~allowed:[] parameters;
              Barrier { line; targets }
          | _ -> error line "unsupported AshN physical operation %S" physical_name))

let of_compilation_program (program : Compilation.program) =
  let completed = Compilation.require_complete ~target:"ashn" program in
  let instructions =
    List.map instruction_of_physical completed.operations
  in
  make_program instructions
