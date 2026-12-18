exception Input_error = Frontend.Input_error

let input_error fmt = Printf.ksprintf (fun message -> raise (Input_error message)) fmt

let json_value json = Yojson.Safe.to_string json

type frame = Rotating | Lab

let frame_of_string = function
  | "rotating" -> Rotating
  | "lab" -> Lab
  | other ->
      input_error
        "calibration field \"frame\" must be \"rotating\" or \"lab\" (got %S)"
        other

let frame_to_string = function Rotating -> "rotating" | Lab -> "lab"

type envelope = {
  shape : Waveform.shape;
  duration_ns : float;
  peak_amp : float;
  sigma_ns : float option;
  drag_coeff : float;
}

let envelope_to_waveform ~anharmonicity_ghz envelope =
  {
    Waveform.shape = envelope.shape;
    duration = envelope.duration_ns;
    peak_amp = envelope.peak_amp;
    sigma = envelope.sigma_ns;
    drag_coeff = envelope.drag_coeff;
    anharmonicity = anharmonicity_ghz;
  }

type qubit = {
  name : string;
  mode : int;
  f01_ghz : float;
  anharmonicity_ghz : float;
  pi : envelope;
  pi_half : envelope;
}

type coupler = {
  name : string;
  qubits : string * string;
  target_mode : int;
  flux : envelope;
}

type readout = {
  line : string option;
  qubits : string list;
  duration_ns : float option;
  frequency_ghz : float option;
}

type table = {
  frame : frame;
  qubits : qubit list;
  couplers : coupler list;
  readout : readout option;
}

let object_fields ~path json =
  match json with
  | `Assoc fields ->
      let seen = Hashtbl.create (List.length fields) in
      List.iter
        (fun (key, _) ->
          if Hashtbl.mem seen key then
            input_error "calibration field %S appears more than once"
              (if path = "" then key else path ^ "." ^ key);
          Hashtbl.add seen key ())
        fields;
      fields
  | _ ->
      input_error "calibration field %S must be an object (got %s)" path
        (json_value json)

let reject_unknown_fields ~path fields allowed =
  List.iter
    (fun (key, _) ->
      if not (List.mem key allowed) then
        input_error "unknown calibration field %S"
          (if path = "" then key else path ^ "." ^ key))
    fields

let lookup fields key = List.assoc_opt key fields

let field_path path key = if path = "" then key else path ^ "." ^ key

let parse_float ~path json =
  let value =
    match json with
    | `Float value -> value
    | `Int value -> float_of_int value
    | `Intlit value -> (
        match float_of_string_opt value with
        | Some value -> value
        | None ->
            input_error "calibration field %S must be finite (got %s)" path
              (json_value json))
    | _ ->
        input_error "calibration field %S must be a number (got %s)" path
          (json_value json)
  in
  if not (Float.is_finite value) then
    input_error "calibration field %S must be finite (got %s)" path
      (json_value json);
  value

let parse_positive_float ~path json =
  let value = parse_float ~path json in
  if value <= 0.0 then
    input_error "calibration field %S must be positive (got %s)" path
      (json_value json);
  value

let parse_int ~path json =
  match json with
  | `Int value -> value
  | `Intlit value -> (
      match int_of_string_opt value with
      | Some value -> value
      | None ->
          input_error "calibration field %S must be an integer (got %s)" path
            (json_value json))
  | `Float value
    when Float.is_finite value && Float.equal value (Float.trunc value)
         && value >= float_of_int min_int && value <= float_of_int max_int ->
      int_of_float value
  | _ ->
      input_error "calibration field %S must be an integer (got %s)" path
        (json_value json)

let parse_nonnegative_int ~path json =
  let value = parse_int ~path json in
  if value < 0 then
    input_error "calibration field %S must be non-negative (got %s)" path
      (json_value json);
  value

let parse_envelope ~path ~flux json =
  let fields = object_fields ~path json in
  let allowed = [ "shape"; "duration_ns"; "peak_amp"; "sigma"; "drag_coeff" ] in
  reject_unknown_fields ~path fields allowed;
  let required key =
    match lookup fields key with
    | Some value -> value
    | None ->
        input_error "missing required calibration field %S"
          (field_path path key)
  in
  let shape_path = field_path path "shape" in
  let shape =
    match required "shape" with
    | `String value -> (
        try Waveform.shape_of_string value
        with Invalid_argument _ ->
          input_error
            "calibration field %S has unknown shape %S (expected gaussian, cosine, square, or triangle)"
            shape_path value)
    | value ->
        input_error "calibration field %S must be a string (got %s)" shape_path
          (json_value value)
  in
  let duration_ns =
    parse_positive_float ~path:(field_path path "duration_ns")
      (required "duration_ns")
  in
  let peak_amp =
    parse_positive_float ~path:(field_path path "peak_amp")
      (required "peak_amp")
  in
  let sigma_ns =
    match lookup fields "sigma" with
    | None | Some `Null -> None
    | Some value ->
        Some (parse_positive_float ~path:(field_path path "sigma") value)
  in
  let drag_coeff =
    match lookup fields "drag_coeff" with
    | None | Some `Null -> 0.0
    | Some value -> parse_float ~path:(field_path path "drag_coeff") value
  in
  if flux && drag_coeff <> 0.0 then
    input_error
      "calibration field %S must be 0 for a flux envelope (got %s)"
      (field_path path "drag_coeff") (json_value (`Float drag_coeff));
  {
    shape;
    duration_ns;
    peak_amp;
    sigma_ns;
    drag_coeff;
  }

let validate_mode ~path ~num_modes value =
  match num_modes with
  | Some count when value >= count ->
      input_error "calibration field %S must be below num_modes %d (got %d)"
        path count value
  | _ -> ()

let parse_qubit ~num_modes name json =
  let path = "qubits." ^ name in
  if not (Qcis.is_qubit name) then
    input_error "calibration qubit name %S must be a Qnn token (got %S)" path
      name;
  let fields = object_fields ~path json in
  let allowed =
    [ "mode"; "f01_ghz"; "anharmonicity_ghz"; "pi"; "pi_half" ]
  in
  reject_unknown_fields ~path fields allowed;
  let required key =
    match lookup fields key with
    | Some value -> value
    | None ->
        input_error "missing required calibration field %S"
          (field_path path key)
  in
  let mode = parse_nonnegative_int ~path:(path ^ ".mode") (required "mode") in
  validate_mode ~path:(path ^ ".mode") ~num_modes mode;
  let f01_ghz =
    parse_positive_float ~path:(path ^ ".f01_ghz") (required "f01_ghz")
  in
  let anharmonicity_ghz =
    parse_float ~path:(path ^ ".anharmonicity_ghz")
      (required "anharmonicity_ghz")
  in
  let pi = parse_envelope ~path:(path ^ ".pi") ~flux:false (required "pi") in
  let pi_half =
    parse_envelope ~path:(path ^ ".pi_half") ~flux:false (required "pi_half")
  in
  List.iter
    (fun (key, envelope) ->
      if envelope.drag_coeff <> 0.0 && anharmonicity_ghz = 0.0 then
        input_error
          "calibration field %S is non-zero but %S is 0 (got %s); DRAG needs a non-zero anharmonicity"
          (path ^ "." ^ key ^ ".drag_coeff") (path ^ ".anharmonicity_ghz")
          (json_value (`Float anharmonicity_ghz)))
    [ ("pi", pi); ("pi_half", pi_half) ];
  { name; mode; f01_ghz; anharmonicity_ghz; pi; pi_half }

let parse_coupler ~num_modes ~qubit_names name json =
  let path = "couplers." ^ name in
  if not (Qcis.is_coupler name) then
    input_error "calibration coupler name %S must be a Gnnnn token (got %S)" path
      name;
  let fields = object_fields ~path json in
  let allowed = [ "qubits"; "target_mode"; "flux" ] in
  reject_unknown_fields ~path fields allowed;
  let required key =
    match lookup fields key with
    | Some value -> value
    | None ->
        input_error "missing required calibration field %S"
          (field_path path key)
  in
  let pair_path = path ^ ".qubits" in
  let qubits =
    match required "qubits" with
    | `List [ `String left; `String right ] ->
        List.iter
          (fun token ->
            if not (Qcis.is_qubit token) then
              input_error
                "calibration field %S must contain Qnn tokens (got %s)" pair_path
                (json_value (`String token));
            if not (List.mem token qubit_names) then
              input_error
                "calibration field %S refers to unknown qubit %S (configured: %s)"
                pair_path token
                (String.concat ", " qubit_names))
          [ left; right ];
        if left = right then
          input_error
            "calibration field %S must name two distinct qubits (got %S and %S)"
            pair_path left right;
        (left, right)
    | value ->
        input_error
          "calibration field %S must be an array of two Qnn tokens (got %s)"
          pair_path (json_value value)
  in
  let target_mode =
    parse_nonnegative_int ~path:(path ^ ".target_mode") (required "target_mode")
  in
  validate_mode ~path:(path ^ ".target_mode") ~num_modes target_mode;
  let flux =
    parse_envelope ~path:(path ^ ".flux") ~flux:true (required "flux")
  in
  { name; qubits; target_mode; flux }

let parse_readout ~qubit_names json =
  let path = "readout" in
  let fields = object_fields ~path json in
  let allowed = [ "line"; "qubits"; "duration_ns"; "frequency_ghz" ] in
  reject_unknown_fields ~path fields allowed;
  let line =
    match lookup fields "line" with
    | None | Some `Null -> None
    | Some (`String value as raw) ->
        if not (Qcis.is_readout value) then
          input_error "calibration field %S must be an Rnn token (got %s)"
            (path ^ ".line") (json_value raw);
        Some value
    | Some raw ->
        input_error "calibration field %S must be a string (got %s)"
          (path ^ ".line") (json_value raw)
  in
  let qubits =
    match lookup fields "qubits" with
    | None | Some `Null -> []
    | Some (`List values) ->
        let seen = Hashtbl.create (List.length values) in
        List.map
          (function
            | `String token ->
                if not (Qcis.is_qubit token) then
                  input_error
                    "calibration field %S must contain Qnn tokens (got %s)"
                    (path ^ ".qubits") (json_value (`String token));
                if Hashtbl.mem seen token then
                  input_error
                    "calibration field %S repeats qubit %S (got %s)"
                    (path ^ ".qubits") token (json_value (`String token));
                Hashtbl.add seen token ();
                if not (List.mem token qubit_names) then
                  input_error
                    "calibration field %S refers to unknown qubit %S (configured: %s)"
                    (path ^ ".qubits") token
                    (String.concat ", " qubit_names);
                token
            | value ->
                input_error
                  "calibration field %S must contain strings (got %s)"
                  (path ^ ".qubits") (json_value value))
          values
    | Some raw ->
        input_error "calibration field %S must be an array (got %s)"
          (path ^ ".qubits") (json_value raw)
  in
  let optional_positive key =
    match lookup fields key with
    | None | Some `Null -> None
    | Some value ->
        Some (parse_positive_float ~path:(path ^ "." ^ key) value)
  in
  {
    line;
    qubits;
    duration_ns = optional_positive "duration_ns";
    frequency_ghz = optional_positive "frequency_ghz";
  }

let of_json ?num_modes json =
  (match num_modes with
  | Some count when count <= 0 ->
      input_error "calibration num_modes must be positive (got %d)" count
  | _ -> ());
  let fields = object_fields ~path:"" json in
  reject_unknown_fields ~path:"" fields [ "frame"; "qubits"; "couplers"; "readout" ];
  let frame =
    match lookup fields "frame" with
    | None | Some `Null -> Rotating
    | Some (`String value) -> frame_of_string value
    | Some raw ->
        input_error "calibration field %S must be a string (got %s)" "frame"
          (json_value raw)
  in
  let qubit_fields =
    match lookup fields "qubits" with
    | None -> input_error "missing required calibration field %S" "qubits"
    | Some (`Assoc pairs as raw) ->
        ignore (object_fields ~path:"qubits" raw);
        if pairs = [] then
          input_error "calibration field %S must not be empty" "qubits";
        pairs
    | Some raw ->
        input_error "calibration field %S must be an object (got %s)" "qubits"
          (json_value raw)
  in
  let qubits =
    List.map (fun (name, value) -> parse_qubit ~num_modes name value) qubit_fields
  in
  let modes = Hashtbl.create (List.length qubits) in
  List.iter
    (fun (qubit : qubit) ->
      match Hashtbl.find_opt modes qubit.mode with
      | Some other ->
          input_error
            "calibration field %S assigns mode %d to both %S and %S (got %d)"
            ("qubits." ^ qubit.name ^ ".mode")
            qubit.mode other qubit.name qubit.mode
      | None -> Hashtbl.add modes qubit.mode qubit.name)
    qubits;
  let qubit_names = List.map (fun (qubit : qubit) -> qubit.name) qubits in
  let coupler_fields =
    match lookup fields "couplers" with
    | None | Some `Null -> []
    | Some (`Assoc pairs as raw) ->
        ignore (object_fields ~path:"couplers" raw);
        pairs
    | Some raw ->
        input_error "calibration field %S must be an object (got %s)"
          "couplers" (json_value raw)
  in
  let couplers =
    List.map
      (fun (name, value) ->
        parse_coupler ~num_modes ~qubit_names name value)
      coupler_fields
  in
  let readout =
    match lookup fields "readout" with
    | None | Some `Null -> None
    | Some value -> Some (parse_readout ~qubit_names value)
  in
  { frame; qubits; couplers; readout }

let of_string ?num_modes text =
  let json =
    try Yojson.Safe.from_string text
    with Yojson.Json_error message ->
      input_error "invalid calibration JSON: %s" message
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
    with Sys_error message -> input_error "cannot read calibration file: %s" message
  in
  of_string ?num_modes text

let qubit_names (table : table) =
  List.map (fun (qubit : qubit) -> qubit.name) table.qubits

let find_qubit (table : table) name =
  List.find_opt (fun (qubit : qubit) -> qubit.name = name) table.qubits

let qubit (table : table) name =
  match find_qubit table name with
  | Some qubit -> qubit
  | None ->
      input_error "unknown qubit %S in calibration (configured: %s)" name
        (String.concat ", " (qubit_names table))

let find_coupler (table : table) name =
  List.find_opt (fun (coupler : coupler) -> coupler.name = name) table.couplers

let coupler (table : table) name =
  match find_coupler table name with
  | Some coupler -> coupler
  | None ->
      let names = List.map (fun (coupler : coupler) -> coupler.name) table.couplers in
      input_error "unknown coupler %S in calibration (configured: %s)" name
        (String.concat ", " names)
