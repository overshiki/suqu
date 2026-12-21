(* Shared calibration-file primitives used by every instruction-set target:
   strict path-qualified JSON field parsing and the envelope record/waveform
   adapter.  Kept target-neutral so QCIS and AshN calibrations reuse the same
   validation rules and error wording. *)

include Json_schema.Calibration

let input_error = Frontend.input_error

type envelope = {
  shape : Waveform.shape;
  duration_ns : float;
  peak_amp : float;
  sigma_ns : float option;
  drag_coeff : float;
}

(* Attach the qubit anharmonicity needed by DRAG to a parsed envelope so the
   waveform sampler can evaluate it without carrying the qubit record. *)
let envelope_to_waveform ~anharmonicity_ghz envelope =
  {
    Waveform.shape = envelope.shape;
    duration = envelope.duration_ns;
    peak_amp = envelope.peak_amp;
    sigma = envelope.sigma_ns;
    drag_coeff = envelope.drag_coeff;
    anharmonicity = anharmonicity_ghz;
  }

(* Parse and validate one pulse envelope.  Flux envelopes must not use DRAG;
   drive envelopes may omit sigma/drag_coeff (defaults None/0). *)
let parse_envelope ~path ~flux json =
  let fields = object_fields ~path json in
  let allowed = [ "shape"; "duration_ns"; "peak_amp"; "sigma"; "drag_coeff" ] in
  reject_unknown_fields ~path fields allowed;
  let required key = required_field fields path key in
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
