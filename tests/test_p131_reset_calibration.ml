open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P131_RESET_CALIBRATION_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p131_reset_calibration.json"

let load_fixture () =
  let path = fixture_path () in
  let json =
    try Yojson.Safe.from_file path
    with Yojson.Json_error message ->
      failwith (Printf.sprintf "cannot parse fixture %s: %s" path message)
  in
  json

let failf format = Printf.ksprintf failwith format

let json_field name = function
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> failf "missing fixture field %S" name)
  | _ -> failf "fixture value is not an object (expected field %S)" name

let json_string name json =
  match json_field name json with
  | `String value -> value
  | _ -> failf "fixture field %S is not a string" name

let json_float name json =
  match json_field name json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> failf "fixture field %S is not a number" name

let json_int name json =
  match json_field name json with
  | `Int value -> value
  | _ -> failf "fixture field %S is not an integer" name

let json_bool name json =
  match json_field name json with
  | `Bool value -> value
  | _ -> failf "fixture field %S is not a boolean" name

let json_list name json =
  match json_field name json with
  | `List values -> values
  | _ -> failf "fixture field %S is not a list" name

let contains haystack needle =
  let haystack_length = String.length haystack in
  let needle_length = String.length needle in
  let rec loop index =
    if needle_length = 0 then true
    else if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else loop (index + 1)
  in
  loop 0

let assert_contains ~message ~needle haystack =
  assert_bool
    (Printf.sprintf "%s: expected %S in %S" message needle haystack)
    (contains haystack needle)

let assert_close ~name expected actual =
  let tolerance = 1e-12 *. Float.max 1.0 (Float.max (Float.abs expected) (Float.abs actual)) in
  assert_bool
    (Printf.sprintf "%s: expected %.17g, got %.17g" name expected actual)
    (Float.abs (expected -. actual) <= tolerance)

let check_sideband ~name expected_json (sideband : Calibration.Sideband.t) =
  let module S = Calibration.Sideband in
  let check_float field =
    assert_close ~name:(name ^ "." ^ field) (json_float field expected_json)
      (match field with
      | "frequency_ghz" -> sideband.frequency_ghz
      | "effective_coupling_ghz" -> sideband.effective_coupling_ghz
      | "duration_ns" -> sideband.duration_ns
      | "padding_ns" -> sideband.padding_ns
      | "active_duration_ns" -> S.active_duration_ns sideband
      | other -> failf "unknown sideband float field %S" other)
  in
  List.iter check_float
    [
      "frequency_ghz";
      "effective_coupling_ghz";
      "duration_ns";
      "padding_ns";
      "active_duration_ns";
    ];
  let waveform = S.to_waveform sideband in
  assert_close ~name:(name ^ ".waveform.duration_ns")
    (json_float "active_duration_ns" expected_json)
    waveform.duration;
  assert_bool
    (Printf.sprintf "%s: waveform peak_amp must be 1" name)
    (waveform.peak_amp = 1.0);
  let expected_shape = json_string "shape" expected_json in
  assert_equal ~printer:(fun s -> s) expected_shape
    (Waveform.Shape.name waveform.shape);
  match (expected_shape, sideband.shape) with
  | "erf_flat_top", S.Erf_flat_top { rise_ns } ->
      assert_close ~name:(name ^ ".rise_ns")
        (json_float "rise_ns" expected_json)
        rise_ns
  | "table", S.Table points ->
      let expected_points =
        json_list "points" expected_json
        |> List.map (function
             | `List [ t; value ] ->
                 (match (t, value) with
                 | `Float t, `Float value -> (t, value)
                 | `Int t, `Int value -> (float_of_int t, float_of_int value)
                 | `Float t, `Int value -> (t, float_of_int value)
                 | `Int t, `Float value -> (float_of_int t, value)
                 | _ -> failf "%s: invalid fixture point" name)
             | _ -> failf "%s: invalid fixture point" name)
        |> Array.of_list
      in
      assert_equal ~printer:string_of_int ~msg:(name ^ ".points.length")
        (Array.length expected_points) (Array.length points);
      Array.iteri
        (fun index (expected_time, expected_value) ->
          let time, value = points.(index) in
          assert_close ~name:(Printf.sprintf "%s.points[%d].time" name index)
            expected_time time;
          assert_close ~name:(Printf.sprintf "%s.points[%d].value" name index)
            expected_value value)
        expected_points
  | _ ->
      assert_failure
        (Printf.sprintf "%s: sideband shape mismatch (%s vs %s)" name
           expected_shape
           (match sideband.shape with
           | S.Erf_flat_top _ -> "erf_flat_top"
           | S.Table _ -> "table"))

let check_expected_sideband ~name expected_json option_sideband =
  match (expected_json, option_sideband) with
  | `Null, None -> ()
  | (`Assoc _ as expected_json), Some sideband ->
      check_sideband ~name expected_json sideband
  | _ ->
      assert_failure
        (Printf.sprintf "%s: presence mismatch between fixture and parsed sideband"
           name)

let test_provenance _ =
  let fixture = load_fixture () in
  let provenance = json_field "provenance" fixture in
  assert_equal ~printer:(fun s -> s) "independent_numpy_scipy"
    (json_string "reference_class" provenance);
  assert_bool "imports_pysuqu false"
    (not (json_bool "imports_pysuqu" provenance));
  assert_bool "imports_qutip false"
    (not (json_bool "imports_qutip" provenance));
  assert_bool "uses engine output false"
    (not (json_bool "uses_engine_output_as_reference" provenance));
  assert_bool "provenance method must be non-empty"
    (String.length (json_string "method" provenance) > 0)

let test_parse_valid_calibration _ =
  let fixture = load_fixture () in
  let calibration = json_field "valid_calibration" fixture in
  let table = Calibration.Table.of_json ~num_modes:4 calibration in
  let expected_qubits = json_field "expected_qubits" fixture in
  List.iter
    (fun name ->
      let expected = json_field name expected_qubits in
      let qubit = Calibration.Table.qubit table name in
      let expected_resonator = json_field "resonator" expected in
      (match (expected_resonator, qubit.resonator) with
      | `Null, None -> ()
      | (`Assoc _ as expected_resonator), Some resonator ->
          assert_equal ~printer:string_of_int
            (json_int "levels" expected_resonator)
            resonator.Calibration.levels;
          assert_close ~name:(name ^ ".resonator.frequency_ghz")
            (json_float "frequency_ghz" expected_resonator)
            resonator.frequency_ghz;
          assert_close ~name:(name ^ ".resonator.kappa_per_ns")
            (json_float "kappa_per_ns" expected_resonator)
            resonator.kappa_per_ns;
          assert_close ~name:(name ^ ".resonator.coupling_ghz")
            (json_float "coupling_ghz" expected_resonator)
            resonator.coupling_ghz
      | _ -> assert_failure (name ^ ": resonator presence mismatch"));
      check_expected_sideband ~name:(name ^ ".lru")
        (json_field "lru" expected)
        qubit.lru;
      let expected_rst = json_field "rst" expected in
      (match (expected_rst, qubit.rst) with
      | `Null, None -> ()
      | (`Assoc _ as expected_rst), Some rst ->
          check_sideband ~name:(name ^ ".rst.f_lru")
            (json_field "f_lru" expected_rst)
            rst.Calibration.f_lru;
          check_sideband ~name:(name ^ ".rst.e_rst")
            (json_field "e_rst" expected_rst)
            rst.e_rst
      | _ -> assert_failure (name ^ ": rst presence mismatch")))
    [ "Q01"; "Q02" ]

let test_legacy_calibration_remains_valid _ =
  let fixture = load_fixture () in
  let calibration = json_field "legacy_calibration" fixture in
  let table = Calibration.Table.of_json ~num_modes:2 calibration in
  let qubit = Calibration.Table.qubit table "Q01" in
  assert_bool "legacy qubit resonator must be None" (qubit.resonator = None);
  assert_bool "legacy qubit lru must be None" (qubit.lru = None);
  assert_bool "legacy qubit rst must be None" (qubit.rst = None)

let test_reject_invalid_calibration_cases _ =
  let fixture = load_fixture () in
  let invalid_cases = json_list "invalid_cases" fixture in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let needle = json_string "error_contains" case in
      let calibration = json_field "calibration" case in
      match Calibration.Table.of_json ~num_modes:2 calibration with
      | _ -> assert_failure (Printf.sprintf "%s: expected rejection" name)
      | exception Suqu.Frontend.Input_error message ->
          assert_contains ~message:name ~needle message)
    invalid_cases

let test_sideband_duplicate_and_nonfinite _ =
  let module S = Calibration.Sideband in
  let expect_error ~name ~needle json =
    match S.of_json ~path:"sideband" json with
    | _ -> assert_failure (Printf.sprintf "%s: expected rejection" name)
    | exception Suqu.Frontend.Input_error message ->
        assert_contains ~message:name ~needle message
  in
  expect_error ~name:"duplicate sideband key" ~needle:"appears more than once"
    (Yojson.Safe.from_string
       "{\"frequency_ghz\":1.0,\"effective_coupling_ghz\":0.1,\"duration_ns\":10.0,\"padding_ns\":1.0,\"shape\":\"erf_flat_top\",\"rise_ns\":1.0,\"rise_ns\":2.0}");
  let base =
    Yojson.Safe.from_string
      "{\"frequency_ghz\":1.0,\"effective_coupling_ghz\":0.1,\"duration_ns\":10.0,\"padding_ns\":1.0,\"shape\":\"erf_flat_top\",\"rise_ns\":1.0}"
  in
  let with_nan =
    match base with
    | `Assoc (_ :: rest) ->
        `Assoc (("frequency_ghz", `Float Float.nan) :: rest)
    | _ -> assert_failure "base sideband fixture must be an object"
  in
  expect_error ~name:"non-finite sideband field" ~needle:"must be finite"
    with_nan

let suite =
  "p131 reset calibration fixtures"
  >::: [
         "provenance" >:: test_provenance;
         "parse valid calibration" >:: test_parse_valid_calibration;
         "legacy calibration remains valid" >:: test_legacy_calibration_remains_valid;
         "reject invalid calibration cases" >:: test_reject_invalid_calibration_cases;
         "sideband duplicate and nonfinite fields" >::
           test_sideband_duplicate_and_nonfinite;
       ]

let () = run_test_tt_main suite
