(* Strict AshN calibration JSON parsing.  AshN-specific fields and rules are
   validated here; QCIS calibration fields are unknown and therefore rejected. *)

open Calibration_common

exception Input_error = Frontend.Input_error

let input_error fmt =
  Printf.ksprintf (fun message -> raise (Input_error message)) fmt

type frame = Rotating | Lab

type qubit = {
  name : string;
  mode : int;
  frequency_ghz : float;
  pi_half : Calibration_common.Envelope.t;
  pi : Calibration_common.Envelope.t;
}

type pulse_controls = {
  omega1_over_2pi_ghz : float;
  omega2_over_2pi_ghz : float;
  detuning_over_2pi_ghz : float;
  duration_ns : float;
}

type pair = {
  name : string;
  qubits : string * string;
  resonance_ghz : float;
  exchange_over_2pi_ghz : float;
  b : pulse_controls;
  ashn : pulse_controls option;
}

type table = {
  frame : frame;
  levels : int * int;
  qubits : (string * qubit) list;
  pairs : (string * pair) list;
}

let resonance_tolerance_ghz = 1e-6

let frame_of_string = function
  | "rotating" -> Rotating
  | "lab" -> Lab
  | other ->
      input_error
        "calibration field \"frame\" has unknown value %S (expected rotating or lab)"
        other

let frame_to_string = function Rotating -> "rotating" | Lab -> "lab"

let parse_qubit_envelope ~path json =
  let envelope = Calibration_common.Envelope.of_json ~path ~flux:false json in
  if envelope.Calibration_common.Envelope.drag_coeff <> 0.0 then
    input_error
      "calibration field %S.drag_coeff must be 0 for an AshN pulse (the effective model is two-level and has no DRAG/leakage channel)"
      path;
  envelope

let parse_qubit ~num_modes name json =
  let path = "qubits." ^ name in
  if not (Ashn.is_valid_target_name name) then
    input_error "calibration field %S is not a valid AshN qubit name" path;
  let fields = object_fields ~path json in
  reject_unknown_fields ~path fields
    [ "mode"; "frequency_ghz"; "pi_half"; "pi" ];
  let mode =
    parse_nonnegative_int ~path:(field_path path "mode")
      (required_field fields path "mode")
  in
  (match num_modes with
  | Some count when mode >= count ->
      input_error "calibration field %S.mode=%d is outside the %d circuit modes"
        path mode count
  | _ -> ());
  let frequency_ghz =
    parse_positive_float ~path:(field_path path "frequency_ghz")
      (required_field fields path "frequency_ghz")
  in
  let pi_half =
    parse_qubit_envelope ~path:(field_path path "pi_half")
      (required_field fields path "pi_half")
  in
  let pi =
    parse_qubit_envelope ~path:(field_path path "pi")
      (required_field fields path "pi")
  in
  { name; mode; frequency_ghz; pi_half; pi }

let parse_pulse_controls ~path json =
  let fields = object_fields ~path json in
  reject_unknown_fields ~path fields
    [
      "omega1_over_2pi_ghz";
      "omega2_over_2pi_ghz";
      "detuning_over_2pi_ghz";
      "duration_ns";
    ];
  let omega1_over_2pi_ghz =
    parse_float ~path:(field_path path "omega1_over_2pi_ghz")
      (required_field fields path "omega1_over_2pi_ghz")
  in
  let omega2_over_2pi_ghz =
    parse_float ~path:(field_path path "omega2_over_2pi_ghz")
      (required_field fields path "omega2_over_2pi_ghz")
  in
  let detuning_over_2pi_ghz =
    parse_float ~path:(field_path path "detuning_over_2pi_ghz")
      (required_field fields path "detuning_over_2pi_ghz")
  in
  let duration_ns =
    parse_positive_float ~path:(field_path path "duration_ns")
      (required_field fields path "duration_ns")
  in
  {
    omega1_over_2pi_ghz;
    omega2_over_2pi_ghz;
    detuning_over_2pi_ghz;
    duration_ns;
  }

let controls_of_pulse (pulse : pulse_controls) : Ashn.controls =
  {
    Ashn.omega1_over_2pi_ghz = pulse.omega1_over_2pi_ghz;
    omega2_over_2pi_ghz = pulse.omega2_over_2pi_ghz;
    detuning_over_2pi_ghz = pulse.detuning_over_2pi_ghz;
    duration_ns = pulse.duration_ns;
  }

let model_controls (pair : pair) (controls : Ashn.controls) :
    Ashn_model.controls =
  Ashn_model.controls
    ~detuning:
      (Ashn_model.angular_from_cyclic_ghz controls.detuning_over_2pi_ghz)
    ~omega2:
      (Ashn_model.angular_from_cyclic_ghz controls.omega2_over_2pi_ghz)
    ~exchange:
      (Ashn_model.angular_from_cyclic_ghz pair.exchange_over_2pi_ghz)
    ~omega1:
      (Ashn_model.angular_from_cyclic_ghz controls.omega1_over_2pi_ghz)
    ~duration_ns:controls.duration_ns ()

let validate_pair_frequencies ~path ~qubits (pair_q0, pair_q1)
    resonance_ghz =
  let q0 = List.assoc pair_q0 qubits and q1 = List.assoc pair_q1 qubits in
  if abs_float (q0.frequency_ghz -. q1.frequency_ghz) > resonance_tolerance_ghz
  then
    input_error
      "calibration field %S has unequal frequencies: qubit %S=%g GHz and qubit %S=%g GHz differ by %g GHz (AshN requires a resonant pair within %g GHz)"
      path pair_q0 q0.frequency_ghz pair_q1 q1.frequency_ghz
      (abs_float (q0.frequency_ghz -. q1.frequency_ghz))
      resonance_tolerance_ghz;
  List.iter
    (fun (name, qubit) ->
      let delta = abs_float (qubit.frequency_ghz -. resonance_ghz) in
      if delta > resonance_tolerance_ghz then
        input_error
          "calibration field %S has unequal frequencies: qubit %S=%g GHz differs from resonance_ghz=%g GHz by %g GHz (tolerance %g GHz)"
          path name qubit.frequency_ghz resonance_ghz delta
          resonance_tolerance_ghz)
    [ (pair_q0, q0); (pair_q1, q1) ]

let parse_pair ~qubits name json =
  let path = "pairs." ^ name in
  if not (Ashn.is_valid_target_name name) then
    input_error "calibration field %S is not a valid AshN pair name" path;
  let fields = object_fields ~path json in
  reject_unknown_fields ~path fields
    [ "qubits"; "resonance_ghz"; "exchange_over_2pi_ghz"; "b"; "ashn" ];
  let qubits_json =
    match required_field fields path "qubits" with
    | `List [ `String q0; `String q1 ] -> (q0, q1)
    | value ->
        input_error
          "calibration field %S.qubits must be an array of exactly two qubit names (got %s)"
          path (json_value value)
  in
  let pair_q0, pair_q1 = qubits_json in
  if pair_q0 = pair_q1 then
    input_error "calibration field %S.qubits must name two distinct qubits"
      path;
  List.iter
    (fun target ->
      if not (List.mem_assoc target qubits) then
        input_error
          "calibration field %S.qubits references unknown qubit %S (configured: %s)"
          path target
          (String.concat ", " (List.map fst qubits)))
    [ pair_q0; pair_q1 ];
  let resonance_ghz =
    parse_positive_float ~path:(field_path path "resonance_ghz")
      (required_field fields path "resonance_ghz")
  in
  let exchange_over_2pi_ghz =
    parse_positive_float ~path:(field_path path "exchange_over_2pi_ghz")
      (required_field fields path "exchange_over_2pi_ghz")
  in
  let b =
    parse_pulse_controls ~path:(field_path path "b")
      (required_field fields path "b")
  in
  let ashn =
    match lookup fields "ashn" with
    | None | Some `Null -> None
    | Some value ->
        Some (parse_pulse_controls ~path:(field_path path "ashn") value)
  in
  validate_pair_frequencies ~path ~qubits qubits_json resonance_ghz;
  let pair_record =
    {
      name;
      qubits = qubits_json;
      resonance_ghz;
      exchange_over_2pi_ghz;
      b;
      ashn;
    }
  in
  (* B point legality is a physical calibration invariant, not just a
     scheduler-time check: reject a pair whose calibrated B controls do not
     describe the AshN B point for its exchange coupling. *)
  (try
     Ashn_model.validate_b_point
       (model_controls pair_record (controls_of_pulse b))
   with Invalid_argument message ->
     input_error
       "calibration field %S.b is not a valid AshN B point: %s" path message);
  pair_record

let of_json ?num_modes json =
  let fields = object_fields ~path:"" json in
  reject_unknown_fields ~path:"" fields [ "frame"; "levels"; "qubits"; "pairs" ];
  let frame =
    match lookup fields "frame" with
    | None -> Rotating
    | Some value ->
        frame_of_string (parse_string ~path:"frame" value)
  in
  let levels =
    match lookup fields "levels" with
    | None -> (2, 2)
    | Some (`List [ q0_json; q1_json ]) ->
        let q0 = parse_int ~path:"levels[0]" q0_json in
        let q1 = parse_int ~path:"levels[1]" q1_json in
        (try
           Ashn_model.validate_levels ~q0 ~q1;
           (q0, q1)
         with Invalid_argument message ->
           input_error "calibration field \"levels\": %s" message)
    | Some value ->
        input_error
          "calibration field \"levels\" must be an array of two levels (got %s)"
          (json_value value)
  in
  let qubits_json =
    match required_field fields "" "qubits" with
    | `Assoc entries ->
        ignore (object_fields ~path:"qubits" (`Assoc entries));
        entries
    | value ->
        input_error "calibration field %S must be an object (got %s)" "qubits"
          (json_value value)
  in
  if qubits_json = [] then
    input_error "calibration field %S must configure at least one qubit" "qubits";
  let qubits =
    List.map (fun (name, value) -> (name, parse_qubit ~num_modes name value))
      qubits_json
  in
  let modes = Hashtbl.create (List.length qubits) in
  List.iter
    (fun (name, (qubit : qubit)) ->
      match Hashtbl.find_opt modes qubit.mode with
      | None -> Hashtbl.add modes qubit.mode name
      | Some other ->
          input_error
            "calibration field %S.mode=%d is already used by qubit %S"
            ("qubits." ^ name) qubit.mode other)
    qubits;
  let pairs_json =
    match required_field fields "" "pairs" with
    | `Assoc entries ->
        ignore (object_fields ~path:"pairs" (`Assoc entries));
        entries
    | value ->
        input_error "calibration field %S must be an object (got %s)" "pairs"
          (json_value value)
  in
  let qubit_table = List.map (fun (name, value) -> (name, value)) qubits in
  let pairs =
    List.map (fun (name, value) -> (name, parse_pair ~qubits:qubit_table name value))
      pairs_json
  in
  let seen_pairs = Hashtbl.create (List.length pairs) in
  List.iter
    (fun (name, (pair : pair)) ->
      match Hashtbl.find_opt seen_pairs pair.qubits with
      | None -> Hashtbl.add seen_pairs pair.qubits name
      | Some other ->
          input_error
            "calibration field %S targets qubits (%S,%S) already configured by pair %S"
            ("pairs." ^ name) (fst pair.qubits) (snd pair.qubits) other)
    pairs;
  { frame; levels; qubits; pairs }

let of_string ?num_modes text =
  let json =
    try Yojson.Safe.from_string text
    with Yojson.Json_error message ->
      input_error "invalid AshN calibration JSON: %s" message
  in
  of_json ?num_modes json

let of_file ?num_modes path =
  let text =
    try
      let channel = open_in_bin path in
      Fun.protect
        ~finally:(fun () -> close_in_noerr channel)
        (fun () ->
          let length = in_channel_length channel in
          really_input_string channel length)
    with Sys_error message ->
      input_error "cannot read AshN calibration file: %s" message
  in
  of_string ?num_modes text

let qubit_names (table : table) =
  List.map (fun (name, _qubit) -> name) table.qubits

let pair_names (table : table) =
  List.map (fun (name, _pair) -> name) table.pairs

let find_qubit (table : table) name =
  List.find_map
    (fun (entry_name, (entry : qubit)) ->
      if entry_name = name then Some entry else None)
    table.qubits

let qubit (table : table) name =
  match find_qubit table name with
  | Some qubit -> qubit
  | None ->
      input_error "unknown AshN qubit %S in calibration (configured: %s)" name
        (String.concat ", " (qubit_names table))

let find_pair (table : table) (q0, q1) =
  List.find_map
    (fun (name, (entry : pair)) ->
      if entry.qubits = (q0, q1) then Some entry
      else
        let _ = name in
        None)
    table.pairs

let pair (table : table) (q0, q1) =
  match find_pair table (q0, q1) with
  | Some pair -> pair
  | None ->
      input_error
        "unknown AshN pair (%S,%S) in calibration (configured pairs: %s; pair targets are ordered q0 left tensor q1 right)"
        q0 q1
        (String.concat ", " (pair_names table))

let find_pair_by_name (table : table) name =
  List.find_map
    (fun (entry_name, (entry : pair)) ->
      if entry_name = name then Some entry else None)
    table.pairs

let pair_by_name (table : table) name =
  match find_pair_by_name table name with
  | Some pair -> pair
  | None -> input_error "unknown AshN pair name %S in calibration" name
