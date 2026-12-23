(* Strict QCIS calibration table: frame, qubit envelopes/frequencies,
   coupler flux envelopes and optional readout metadata.  Unknown fields,
   duplicate keys, unknown qubits, and invalid mode references are rejected
   here; scheduling/lowering never has to guess a missing calibration value. *)

exception Input_error = Frontend.Input_error

let input_error fmt = Printf.ksprintf (fun message -> raise (Input_error message)) fmt

include Json_schema.Calibration

type frame = Rotating | Lab

let frame_of_string = function
  | "rotating" -> Rotating
  | "lab" -> Lab
  | other ->
      input_error
        "calibration field \"frame\" must be \"rotating\" or \"lab\" (got %S)"
        other

let frame_to_string = function Rotating -> "rotating" | Lab -> "lab"

type resonator = {
  levels : int;
  frequency_ghz : float;
  kappa_per_ns : float;
  coupling_ghz : float;
}

module Sideband = struct
  type shape =
    | Erf_flat_top of { rise_ns : float }
    | Table of (float * float) array

  type t = {
    frequency_ghz : float;
    effective_coupling_ghz : float;
    duration_ns : float;
    padding_ns : float;
    shape : shape;
  }

  let active_duration_ns (sideband : t) =
    sideband.duration_ns -. (2.0 *. sideband.padding_ns)

  let to_waveform (sideband : t) : Waveform.Envelope.t =
    let shape =
      match sideband.shape with
      | Erf_flat_top { rise_ns } -> Waveform.Shape.Erf_flat_top { rise_ns }
      | Table points -> Waveform.Shape.Table points
    in
    {
      Waveform.Envelope.shape;
      duration = active_duration_ns sideband;
      peak_amp = 1.0;
      sigma = None;
      drag_coeff = 0.0;
      anharmonicity = 0.0;
    }

  let of_json ~path json =
    let fields = object_fields ~path json in
    let allowed =
      [
        "frequency_ghz";
        "effective_coupling_ghz";
        "duration_ns";
        "padding_ns";
        "shape";
        "rise_ns";
        "points";
      ]
    in
    reject_unknown_fields ~path fields allowed;
    let required key = required_field fields path key in
    let present key =
      match lookup fields key with
      | None | Some `Null -> None
      | Some value -> Some value
    in
    let frequency_ghz =
      parse_positive_float ~path:(field_path path "frequency_ghz")
        (required "frequency_ghz")
    in
    let effective_coupling_ghz =
      parse_positive_float ~path:(field_path path "effective_coupling_ghz")
        (required "effective_coupling_ghz")
    in
    let duration_ns =
      parse_positive_float ~path:(field_path path "duration_ns")
        (required "duration_ns")
    in
    let padding_path = field_path path "padding_ns" in
    let padding_ns = parse_float ~path:padding_path (required "padding_ns") in
    if padding_ns < 0.0 then
      input_error "calibration field %S must be non-negative (got %s)" padding_path
        (json_value (`Float padding_ns));
    let active_duration_ns = duration_ns -. (2.0 *. padding_ns) in
    if not (active_duration_ns > 0.0) then
      input_error
        "calibration field %S must satisfy 2*padding_ns < duration_ns (got padding_ns %g ns, duration_ns %g ns)"
        padding_path padding_ns duration_ns;
    let shape_path = field_path path "shape" in
    let shape_name =
      parse_string ~path:shape_path (required "shape")
    in
    let reject_field ~field ~expected_shape =
      match present field with
      | None -> ()
      | Some _ ->
          input_error
            "calibration field %S is only valid for shape %S (got shape %S)"
            (field_path path field) expected_shape shape_name
    in
    let shape =
      match shape_name with
      | "erf_flat_top" ->
          reject_field ~field:"points" ~expected_shape:"table";
          let rise_path = field_path path "rise_ns" in
          let rise_ns =
            match present "rise_ns" with
            | Some value -> parse_positive_float ~path:rise_path value
            | None ->
                input_error "missing required calibration field %S" rise_path
          in
          if not (2.0 *. rise_ns < active_duration_ns) then
            input_error
              "calibration field %S must satisfy 2*rise_ns < duration_ns - 2*padding_ns (active_duration_ns %g ns; got rise_ns %g ns)"
              rise_path active_duration_ns rise_ns;
          Erf_flat_top { rise_ns }
      | "table" ->
          reject_field ~field:"rise_ns" ~expected_shape:"erf_flat_top";
          let points_path = field_path path "points" in
          let points_json =
            match present "points" with
            | Some value -> value
            | None ->
                input_error "missing required calibration field %S" points_path
          in
          Table
            (Calibration_common.Envelope.parse_table_points ~path:points_path
               ~duration_ns:active_duration_ns points_json)
      | other ->
          input_error
            "calibration field %S has unknown shape %S (expected erf_flat_top or table)"
            shape_path other
    in
    {
      frequency_ghz;
      effective_coupling_ghz;
      duration_ns;
      padding_ns;
      shape;
    }
end

type rst = {
  f_lru : Sideband.t;
  e_rst : Sideband.t;
}

type flux_modulation = {
  ec_ghz : float;
  ej0_ghz : float;
  flux_bias_phi0 : float;
  modulation_amplitude_phi0 : float;
}

type qubit = {
  name : string;
  mode : int;
  f01_ghz : float;
  anharmonicity_ghz : float;
  pi : Calibration_common.Envelope.t;
  pi_half : Calibration_common.Envelope.t;
  resonator : resonator option;
  lru : Sideband.t option;
  rst : rst option;
  flux_modulation : flux_modulation option;
}

type coupler = {
  name : string;
  qubits : string * string;
  target_mode : int;
  flux : Calibration_common.Envelope.t;
  qubit_phases_rad : float * float;
}

type readout = {
  line : string option;
  qubits : string list;
  duration_ns : float option;
  frequency_ghz : float option;
}

module Table = struct
  type t = {
    frame : frame;
    qubits : qubit list;
    couplers : coupler list;
    readout : readout option;
  }

  (* Check a calibration mode index against the optional circuit mode count. *)
  let validate_mode ~path ~num_modes value =
    match num_modes with
    | Some count when value >= count ->
        input_error "calibration field %S must be below num_modes %d (got %d)"
          path count value
    | _ -> ()

  let parse_resonator ~path json =
    let fields = object_fields ~path json in
    let allowed = [ "levels"; "frequency_ghz"; "kappa_per_ns"; "coupling_ghz" ] in
    reject_unknown_fields ~path fields allowed;
    let required key = required_field fields path key in
    let levels_path = field_path path "levels" in
    let levels = parse_int ~path:levels_path (required "levels") in
    if levels < 2 then
      input_error "calibration field %S must be at least 2 (got %d)" levels_path
        levels;
    let frequency_ghz =
      parse_positive_float ~path:(field_path path "frequency_ghz")
        (required "frequency_ghz")
    in
    let kappa_per_ns =
      parse_positive_float ~path:(field_path path "kappa_per_ns")
        (required "kappa_per_ns")
    in
    let coupling_ghz =
      parse_positive_float ~path:(field_path path "coupling_ghz")
        (required "coupling_ghz")
    in
    { levels; frequency_ghz; kappa_per_ns; coupling_ghz }

  let parse_rst ~path json =
    let fields = object_fields ~path json in
    let allowed = [ "f_lru"; "e_rst" ] in
    reject_unknown_fields ~path fields allowed;
    let required key = required_field fields path key in
    let f_lru =
      Sideband.of_json ~path:(field_path path "f_lru") (required "f_lru")
    in
    let e_rst =
      Sideband.of_json ~path:(field_path path "e_rst") (required "e_rst")
    in
    { f_lru; e_rst }

  let parse_flux_modulation ~path json =
    let fields = object_fields ~path json in
    let allowed =
      [
        "ec_ghz";
        "ej0_ghz";
        "flux_bias_phi0";
        "modulation_amplitude_phi0";
      ]
    in
    reject_unknown_fields ~path fields allowed;
    let required key = required_field fields path key in
    let ec_ghz =
      parse_positive_float ~path:(field_path path "ec_ghz") (required "ec_ghz")
    in
    let ej0_ghz =
      parse_positive_float ~path:(field_path path "ej0_ghz")
        (required "ej0_ghz")
    in
    let flux_bias_phi0 =
      parse_float ~path:(field_path path "flux_bias_phi0")
        (required "flux_bias_phi0")
    in
    let modulation_amplitude_phi0 =
      parse_positive_float
        ~path:(field_path path "modulation_amplitude_phi0")
        (required "modulation_amplitude_phi0")
    in
    let ej_bias = ej0_ghz *. abs_float (cos (Float.pi *. flux_bias_phi0)) in
    if ej_bias <= 1.0e-12 then
      input_error
        "calibration field %S selects a Josephson node (ej0_ghz %g times \
         |cos(pi*flux_bias_phi0)| is zero); choose a finite non-node flux bias"
        (field_path path "flux_bias_phi0")
        ej0_ghz;
    { ec_ghz; ej0_ghz; flux_bias_phi0; modulation_amplitude_phi0 }

  (* One calibrated qubit: unique mode index, positive f01, finite
     anharmonicity, and required pi/pi_half envelopes.  DRAG requires a non-zero
     anharmonicity because the quadrature amplitude divides by it. *)
  let parse_qubit ~num_modes name json =
    let path = "qubits." ^ name in
    if not (Qcis.is_qubit name) then
      input_error "calibration qubit name %S must be a Qnn token (got %S)" path
        name;
    let fields = object_fields ~path json in
    let allowed =
      [
        "mode";
        "f01_ghz";
        "anharmonicity_ghz";
        "pi";
        "pi_half";
        "resonator";
        "lru";
        "rst";
        "flux_modulation";
      ]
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
    let pi = Calibration_common.Envelope.of_json ~path:(path ^ ".pi") ~flux:false (required "pi") in
    let pi_half =
      Calibration_common.Envelope.of_json ~path:(path ^ ".pi_half") ~flux:false (required "pi_half")
    in
    List.iter
      (fun (key, envelope) ->
        if envelope.Calibration_common.Envelope.drag_coeff <> 0.0 && anharmonicity_ghz = 0.0 then
          input_error
            "calibration field %S is non-zero but %S is 0 (got %s); DRAG needs a non-zero anharmonicity"
            (path ^ "." ^ key ^ ".drag_coeff") (path ^ ".anharmonicity_ghz")
            (json_value (`Float anharmonicity_ghz)))
      [ ("pi", pi); ("pi_half", pi_half) ];
    let optional_object key parse =
      match lookup fields key with
      | None | Some `Null -> None
      | Some value -> Some (parse ~path:(field_path path key) value)
    in
    let resonator = optional_object "resonator" parse_resonator in
    let lru = optional_object "lru" Sideband.of_json in
    let rst = optional_object "rst" parse_rst in
    let flux_modulation =
      optional_object "flux_modulation" parse_flux_modulation
    in
    {
      name;
      mode;
      f01_ghz;
      anharmonicity_ghz;
      pi;
      pi_half;
      resonator;
      lru;
      rst;
      flux_modulation;
    }

  (* One calibrated coupler: two distinct configured qubits, a target mode, and
     a flux envelope (flux envelopes may not carry DRAG). *)
  let parse_coupler ~num_modes ~qubit_names name json =
    let path = "couplers." ^ name in
    if not (Qcis.is_coupler name) then
      input_error "calibration coupler name %S must be a Gnnnn token (got %S)" path
        name;
    let fields = object_fields ~path json in
    let allowed = [ "qubits"; "target_mode"; "flux"; "qubit_phases_rad" ] in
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
      Calibration_common.Envelope.of_json ~path:(path ^ ".flux") ~flux:true (required "flux")
    in
    let qubit_phases_rad =
      match lookup fields "qubit_phases_rad" with
      | None | Some `Null -> (0.0, 0.0)
      | Some (`List [ first; second ]) ->
          let parse_phase index value =
            parse_float
              ~path:(field_path path "qubit_phases_rad" ^ Printf.sprintf "[%d]" index)
              value
          in
          (parse_phase 0 first, parse_phase 1 second)
      | Some raw ->
          input_error
            "calibration field %S must be an array of two finite numbers (got %s)"
            (field_path path "qubit_phases_rad") (json_value raw)
    in
    { name; qubits; target_mode; flux; qubit_phases_rad }

  (* Optional readout metadata; qubit lists must be duplicate-free and known. *)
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

  (* Parse the whole calibration table.  Frame defaults to rotating; qubit mode
     indices must be unique and couplers must reference declared qubits. *)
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

  (* Read a calibration JSON file, converting I/O and JSON errors to
     [Input_error]. *)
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

  (* Lookup helpers used by the scheduler/compiler and target resolvers. *)
  let qubit_names (table : t) =
    List.map (fun (qubit : qubit) -> qubit.name) table.qubits

  let find_qubit (table : t) name =
    List.find_opt (fun (qubit : qubit) -> qubit.name = name) table.qubits

  let qubit (table : t) name =
    match find_qubit table name with
    | Some qubit -> qubit
    | None ->
        input_error "unknown qubit %S in calibration (configured: %s)" name
          (String.concat ", " (qubit_names table))

  let find_coupler (table : t) name =
    List.find_opt (fun (coupler : coupler) -> coupler.name = name) table.couplers

  let coupler (table : t) name =
    match find_coupler table name with
    | Some coupler -> coupler
    | None ->
        let names = List.map (fun (coupler : coupler) -> coupler.name) table.couplers in
        input_error "unknown coupler %S in calibration (configured: %s)" name
          (String.concat ", " names)

end
