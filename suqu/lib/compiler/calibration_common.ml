(* Shared calibration-file primitives used by every instruction-set target:
   strict path-qualified JSON field parsing and the envelope value module.
   Kept target-neutral so QCIS and AshN calibrations reuse the same validation
   rules and error wording. *)

include Json_schema.Calibration

let input_error = Frontend.input_error

module Envelope = struct
  type t = {
    shape : Waveform.Shape.t;
    duration_ns : float;
    peak_amp : float;
    sigma_ns : float option;
    drag_coeff : float;
  }

  let ensure_positive ~path value =
    if not (Float.is_finite value) then
      input_error "calibration field %S must be finite (got %s)" path
        (json_value (`Float value))
    else if value <= 0.0 then
      input_error "calibration field %S must be positive (got %s)" path
        (json_value (`Float value))

  (* Validate a piecewise-linear sampled flux table: [[time_ns, value], ...] with
     finite numbers, strictly increasing times and endpoints exactly covering
     [0, duration_ns]. *)
  let validate_table_points ~path ~duration_ns points =
    let n = Array.length points in
    if n < 2 then
      input_error
        "calibration field %S must contain at least two [time_ns, value] pairs (got %d)"
        path n;
    Array.iter
      (fun (time_ns, value) ->
        if not (Float.is_finite time_ns) || not (Float.is_finite value) then
          input_error
            "calibration field %S must contain finite [time_ns, value] pairs"
            path)
      points;
    for index = 1 to n - 1 do
      let time_ns = fst points.(index) in
      let previous_ns = fst points.(index - 1) in
      if not (time_ns > previous_ns) then
        input_error
          "calibration field %S times must be strictly increasing (%g ns at index %d follows %g ns)"
          path time_ns index previous_ns
    done;
    let tolerance = 1e-9 *. Float.max 1.0 duration_ns in
    let first_ns = fst points.(0) in
    if Float.abs first_ns > tolerance then
      input_error "calibration field %S must start at 0 ns (got %g ns)" path
        first_ns;
    let last_ns = fst points.(n - 1) in
    if Float.abs (last_ns -. duration_ns) > tolerance then
      input_error
        "calibration field %S must end at duration_ns %g ns (got %g ns)" path
        duration_ns last_ns

  (* Parse a piecewise-linear sampled flux table and normalize its endpoints to
     exactly 0 and duration_ns. *)
  let parse_table_points ~path ~duration_ns json =
    let entries =
      match json with
      | `List entries -> entries
      | _ ->
          input_error
            "calibration field %S must be an array of [time_ns, value] pairs"
            path
    in
    let count = List.length entries in
    if count < 2 then
      input_error
        "calibration field %S must contain at least two [time_ns, value] pairs (got %d)"
        path count;
    let points =
      Array.of_list
        (List.mapi
           (fun index entry ->
             let entry_path = Printf.sprintf "%s[%d]" path index in
             match entry with
             | `List [ time_json; value_json ] ->
                 let time_ns =
                   parse_float
                     ~path:(Printf.sprintf "%s[0]" entry_path)
                     time_json
                 in
                 let value =
                   parse_float
                     ~path:(Printf.sprintf "%s[1]" entry_path)
                     value_json
                 in
                 (time_ns, value)
             | _ ->
                 input_error
                   "calibration field %S must be an array of two finite numbers [time_ns, value]"
                   entry_path)
           entries)
    in
    validate_table_points ~path ~duration_ns points;
    let n = Array.length points in
    points.(0) <- (0.0, snd points.(0));
    points.(n - 1) <- (duration_ns, snd points.(n - 1));
    points

  let validate_slepian ~path ~terms ~time_bandwidth =
    let terms_path = field_path path "terms" in
    let time_bandwidth_path = field_path path "time_bandwidth" in
    ensure_positive ~path:time_bandwidth_path time_bandwidth;
    if terms < 2 || terms > 64 then
      input_error
        "calibration field %S must be between 2 and 64 (got %d)" terms_path
        terms;
    if not (time_bandwidth < float_of_int terms /. 2.0) then
      input_error
        "calibration field %S must satisfy 0 < time_bandwidth < terms / 2 (got %g with terms %d)"
        time_bandwidth_path time_bandwidth terms

  let validate ~path ~flux (envelope : t) =
    let shape_name = Waveform.Shape.name envelope.shape in
    let flux_shape =
      match envelope.shape with
      | Waveform.Shape.Table _ | Waveform.Shape.Slepian _ -> true
      | _ -> false
    in
    if flux_shape && not flux then
      input_error
        "calibration field %S shape %S is only valid for a flux envelope"
        (field_path path "shape") shape_name;
    ensure_positive ~path:(field_path path "duration_ns") envelope.duration_ns;
    (match envelope.shape with
    | Waveform.Shape.Table points ->
        validate_table_points ~path:(field_path path "points")
          ~duration_ns:envelope.duration_ns points
    | Waveform.Shape.Slepian { terms; time_bandwidth } ->
        validate_slepian ~path ~terms ~time_bandwidth
    | Waveform.Shape.Erf_flat_top { rise_ns } ->
        ensure_positive ~path:(field_path path "rise_ns") rise_ns;
        if not (2.0 *. rise_ns < envelope.duration_ns) then
          input_error
            "calibration field %S must satisfy 2*rise_ns < duration_ns (got rise_ns %g ns, duration_ns %g ns)"
            (field_path path "rise_ns") rise_ns envelope.duration_ns
    | Waveform.Shape.Gaussian
    | Waveform.Shape.Cosine
    | Waveform.Shape.Square
    | Waveform.Shape.Triangle -> ());
    ensure_positive ~path:(field_path path "peak_amp") envelope.peak_amp;
    (match envelope.sigma_ns with
    | Some sigma -> ensure_positive ~path:(field_path path "sigma") sigma
    | None -> ());
    if flux_shape && envelope.sigma_ns <> None then
      input_error "calibration field %S is not valid for shape %S"
        (field_path path "sigma") shape_name;
    if not (Float.is_finite envelope.drag_coeff) then
      input_error "calibration field %S must be finite (got %s)"
        (field_path path "drag_coeff")
        (json_value (`Float envelope.drag_coeff));
    if flux && envelope.drag_coeff <> 0.0 then
      input_error "calibration field %S must be 0 for a flux envelope (got %s)"
        (field_path path "drag_coeff")
        (json_value (`Float envelope.drag_coeff))

  (* Parse and validate one pulse envelope.  Flux envelopes must not use DRAG;
     drive envelopes may omit sigma/drag_coeff (defaults None/0).  Table and
     Slepian envelopes are flux-only shapes for coupler or flux drives. *)
  let of_json ~path ~flux json =
    let fields = object_fields ~path json in
    let allowed =
      [
        "shape";
        "duration_ns";
        "peak_amp";
        "sigma";
        "drag_coeff";
        "points";
        "time_bandwidth";
        "terms";
        "rise_ns";
      ]
    in
    reject_unknown_fields ~path fields allowed;
    let required key = required_field fields path key in
    let present key =
      match lookup fields key with
      | None | Some `Null -> None
      | Some value -> Some value
    in
    let shape_path = field_path path "shape" in
    let shape_name =
      match required "shape" with
      | `String value -> value
      | value ->
          input_error "calibration field %S must be a string (got %s)" shape_path
            (json_value value)
    in
    let flux_shape = shape_name = "table" || shape_name = "slepian" in
    if flux_shape && not flux then
      input_error
        "calibration field %S shape %S is only valid for a flux envelope"
        shape_path shape_name;
    let duration_ns =
      parse_positive_float ~path:(field_path path "duration_ns")
        (required "duration_ns")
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
      | "table" ->
          reject_field ~field:"time_bandwidth" ~expected_shape:"slepian";
          reject_field ~field:"terms" ~expected_shape:"slepian";
          reject_field ~field:"rise_ns" ~expected_shape:"erf_flat_top";
          let points_path = field_path path "points" in
          let points_json =
            match present "points" with
            | Some value -> value
            | None ->
                input_error "missing required calibration field %S" points_path
          in
          Waveform.Shape.Table
            (parse_table_points ~path:points_path ~duration_ns points_json)
      | "slepian" ->
          reject_field ~field:"points" ~expected_shape:"table";
          reject_field ~field:"rise_ns" ~expected_shape:"erf_flat_top";
          let time_bandwidth_path = field_path path "time_bandwidth" in
          let terms_path = field_path path "terms" in
          let time_bandwidth =
            parse_positive_float ~path:time_bandwidth_path
              (match present "time_bandwidth" with
              | Some value -> value
              | None ->
                  input_error "missing required calibration field %S"
                    time_bandwidth_path)
          in
          let terms =
            parse_int ~path:terms_path
              (match present "terms" with
              | Some value -> value
              | None ->
                  input_error "missing required calibration field %S" terms_path)
          in
          Waveform.Shape.Slepian { terms; time_bandwidth }
      | "erf_flat_top" ->
          reject_field ~field:"points" ~expected_shape:"table";
          reject_field ~field:"time_bandwidth" ~expected_shape:"slepian";
          reject_field ~field:"terms" ~expected_shape:"slepian";
          let rise_path = field_path path "rise_ns" in
          let rise_ns =
            match present "rise_ns" with
            | Some value -> parse_positive_float ~path:rise_path value
            | None ->
                input_error "missing required calibration field %S" rise_path
          in
          Waveform.Shape.Erf_flat_top { rise_ns }
      | other ->
          reject_field ~field:"points" ~expected_shape:"table";
          reject_field ~field:"time_bandwidth" ~expected_shape:"slepian";
          reject_field ~field:"terms" ~expected_shape:"slepian";
          reject_field ~field:"rise_ns" ~expected_shape:"erf_flat_top";
          (try Waveform.Shape.of_string other
           with Invalid_argument _ ->
             input_error
               "calibration field %S has unknown shape %S (expected gaussian, cosine, square, triangle, erf_flat_top, table, or slepian)"
               shape_path other)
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
    if flux_shape && sigma_ns <> None then
      input_error "calibration field %S is not valid for shape %S"
        (field_path path "sigma") shape_name;
    let drag_coeff =
      match lookup fields "drag_coeff" with
      | None | Some `Null -> 0.0
      | Some value -> parse_float ~path:(field_path path "drag_coeff") value
    in
    if flux && drag_coeff <> 0.0 then
      input_error
        "calibration field %S must be 0 for a flux envelope (got %s)"
        (field_path path "drag_coeff") (json_value (`Float drag_coeff));
    let envelope =
      { shape; duration_ns; peak_amp; sigma_ns; drag_coeff }
    in
    validate ~path ~flux envelope;
    envelope

  (* Attach the qubit anharmonicity needed by DRAG to a parsed envelope so the
     waveform sampler can evaluate it without carrying the qubit record. *)
  let to_waveform ~anharmonicity_ghz (envelope : t) : Waveform.Envelope.t =
    {
      Waveform.Envelope.shape = envelope.shape;
      duration = envelope.duration_ns;
      peak_amp = envelope.peak_amp;
      sigma = envelope.sigma_ns;
      drag_coeff = envelope.drag_coeff;
      anharmonicity = anharmonicity_ghz;
    }
end
