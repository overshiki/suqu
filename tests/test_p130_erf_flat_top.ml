open OUnit2
open Suqu

let fixture_path () =
  try Sys.getenv "SUQU_P130_ERF_FLAT_TOP_FIXTURE"
  with Not_found -> failwith "SUQU_P130_ERF_FLAT_TOP_FIXTURE is not set"

let load_fixture () = Yojson.Safe.from_file (fixture_path ())

let json_field name json =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> assert_failure (Printf.sprintf "missing JSON field %S" name))
  | _ -> assert_failure (Printf.sprintf "expected JSON object for %S" name)

let json_string name json =
  match json_field name json with
  | `String value -> value
  | _ -> assert_failure (Printf.sprintf "field %S must be a string" name)

let json_float = function
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> assert_failure "expected a JSON number"

let json_bool = function
  | `Bool value -> value
  | _ -> assert_failure "expected a JSON boolean"

let json_list = function
  | `List values -> values
  | _ -> assert_failure "expected a JSON list"

let json_float_list json = List.map json_float (json_list json)

let contains_substring ~needle haystack =
  let needle_length = String.length needle in
  let haystack_length = String.length haystack in
  let rec loop index =
    if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else loop (index + 1)
  in
  needle_length = 0 || loop 0

let expect_error ~needle action =
  let message =
    try
      ignore (action ());
      assert_failure (Printf.sprintf "expected input error containing %S" needle)
    with
    | Frontend.Input_error message -> message
    | Invalid_argument message -> message
  in
  assert_bool
    (Printf.sprintf "expected %S in error %S" needle message)
    (contains_substring
       ~needle:(String.lowercase_ascii needle)
       (String.lowercase_ascii message))

let tolerance fixture =
  let tolerance_json = json_field "tolerance" fixture in
  (json_float (json_field "absolute" tolerance_json),
   json_float (json_field "relative" tolerance_json))

let close ~abs_tol ~rel_tol actual expected =
  Float.abs (actual -. expected) <= abs_tol +. (rel_tol *. Float.abs expected)

let test_provenance _ =
  let fixture = load_fixture () in
  let provenance = json_field "provenance" fixture in
  assert_equal "independent_numpy_scipy" (json_string "reference_class" provenance);
  assert_bool "imports_pysuqu false"
    (not (json_bool (json_field "imports_pysuqu" provenance)));
  assert_bool "imports_qutip false"
    (not (json_bool (json_field "imports_qutip" provenance)));
  assert_bool "uses engine output false"
    (not (json_bool (json_field "uses_engine_output_as_reference" provenance)));
  let abs_tol, rel_tol = tolerance fixture in
  assert_bool "tolerance absolute positive" (abs_tol > 0.0);
  assert_bool "tolerance relative positive" (rel_tol > 0.0)

let test_envelope_sampling _ =
  let fixture = load_fixture () in
  let abs_tol, rel_tol = tolerance fixture in
  let cases = json_list (json_field "envelope_cases" fixture) in
  assert_bool "fixture has envelope cases" (List.length cases >= 2);
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let envelope_json = json_field "envelope" case in
      let parsed =
        Calibration_common.Envelope.of_json ~path:name ~flux:false envelope_json
      in
      let waveform =
        Calibration_common.Envelope.to_waveform ~anharmonicity_ghz:0.0 parsed
      in
      let times =
        Array.of_list (json_float_list (json_field "sample_times_ns" case))
      in
      let expected = json_float_list (json_field "expected_values" case) in
      let actual = Waveform.Envelope.sample waveform times in
      assert_equal ~msg:(name ^ ": sample count") ~printer:string_of_int
        (Array.length times) (Array.length actual);
      List.iteri
        (fun index expected_value ->
          let _, sample = actual.(index) in
          assert_bool
            (Printf.sprintf "%s: sample %d at %g ns expected %g got %g"
               name index times.(index) expected_value sample.Ir.re)
            (close ~abs_tol ~rel_tol sample.Ir.re expected_value);
          assert_bool
            (Printf.sprintf "%s: sample %d has zero imaginary part" name index)
            (Float.abs sample.Ir.im <= abs_tol))
        expected)
    cases

let test_invalid_envelopes _ =
  let fixture = load_fixture () in
  let entries = json_list (json_field "invalid_envelopes" fixture) in
  assert_bool "fixture has invalid envelope cases" (List.length entries >= 6);
  List.iter
    (fun entry ->
      let name = json_string "name" entry in
      let envelope = json_field "envelope" entry in
      let needle = json_string "error_contains" entry in
      let flux =
        match entry with
        | `Assoc fields -> (
            match List.assoc_opt "flux" fields with
            | Some (`Bool value) -> value
            | _ -> false)
        | _ -> false
      in
      expect_error ~needle (fun () ->
          Calibration_common.Envelope.of_json ~path:name ~flux envelope
          |> fun (_ : Calibration_common.Envelope.t) -> ()))
    entries

let test_waveform_direct_validation _ =
  assert_equal "erf_flat_top"
    (Waveform.Shape.name (Waveform.Shape.Erf_flat_top { rise_ns = 4.0 }));
  expect_error ~needle:"rise_ns" (fun () ->
      Waveform.Shape.of_string "erf_flat_top");
  expect_error ~needle:"2*rise_ns" (fun () ->
      let envelope : Waveform.Envelope.t =
        {
          Waveform.Envelope.default with
          shape = Waveform.Shape.Erf_flat_top { rise_ns = 5.0 };
          duration = 10.0;
        }
      in
      Waveform.Envelope.sample envelope [| 0.0; 5.0; 10.0 |]);
  expect_error ~needle:"positive" (fun () ->
      let envelope : Waveform.Envelope.t =
        {
          Waveform.Envelope.default with
          shape = Waveform.Shape.Erf_flat_top { rise_ns = -1.0 };
          duration = 10.0;
        }
      in
      Waveform.Envelope.sample envelope [| 0.0; 5.0; 10.0 |])

let test_drive_json_erf_shape _ =
  let drive =
    Frontend.parse_drive_json
      (`Assoc
        [
          ("duration", `Float 40.0);
          ("sample_dt", `Float 4.0);
          ("shape", `String "erf_flat_top");
          ("rise_ns", `Float 4.0);
          ("peak_amp", `Float 1.0);
          ("frame", `String "rotating");
        ])
  in
  assert_equal 11 (Array.length drive.Frontend.time_points);
  expect_error ~needle:"requires rise_ns" (fun () ->
      Frontend.parse_drive_json
        (`Assoc
          [
            ("duration", `Float 40.0);
            ("shape", `String "erf_flat_top");
          ]));
  expect_error ~needle:"only valid for shape" (fun () ->
      Frontend.parse_drive_json
        (`Assoc
          [
            ("duration", `Float 40.0);
            ("shape", `String "cosine");
            ("rise_ns", `Float 4.0);
          ]))

let suite =
  "p130 erf flat-top envelopes"
  >::: [
         "provenance" >:: test_provenance;
         "envelope sampling" >:: test_envelope_sampling;
         "invalid envelopes" >:: test_invalid_envelopes;
         "waveform direct validation" >:: test_waveform_direct_validation;
         "drive json erf shape" >:: test_drive_json_erf_shape;
       ]

let () = run_test_tt_main suite
