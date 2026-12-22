open OUnit2
open Suqu

let fixture_path () =
  try Sys.getenv "SUQU_P118_FLUX_TABLE_FIXTURE"
  with Not_found -> failwith "SUQU_P118_FLUX_TABLE_FIXTURE is not set"

let load_fixture () = Yojson.Safe.from_file (fixture_path ())

let json_field_opt name = function
  | `Assoc fields -> List.assoc_opt name fields
  | _ -> None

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

let clone_json json = Yojson.Safe.from_string (Yojson.Safe.to_string json)

let contains_substring ~needle haystack =
  let needle_length = String.length needle in
  let haystack_length = String.length haystack in
  let rec loop index =
    if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else loop (index + 1)
  in
  needle_length = 0 || loop 0

let expect_input_error ~needle action =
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

let replace_assoc key value fields =
  (key, value) :: List.remove_assoc key fields

let set_coupler_flux calibration flux =
  match calibration with
  | `Assoc fields ->
      let couplers =
        match json_field "couplers" calibration with
        | `Assoc coupler_fields ->
            let g =
              match List.assoc_opt "G0102" coupler_fields with
              | Some (`Assoc g_fields) -> `Assoc (replace_assoc "flux" flux g_fields)
              | _ -> assert_failure "missing coupler G0102"
            in
            `Assoc (replace_assoc "G0102" g coupler_fields)
        | _ -> assert_failure "couplers must be an object"
      in
      `Assoc (replace_assoc "couplers" couplers fields)
  | _ -> assert_failure "calibration must be an object"

let set_qubit_pi calibration qubit pi =
  match calibration with
  | `Assoc fields ->
      let qubits =
        match json_field "qubits" calibration with
        | `Assoc qubit_fields ->
            let q =
              match List.assoc_opt qubit qubit_fields with
              | Some (`Assoc q_fields) -> `Assoc (replace_assoc "pi" pi q_fields)
              | _ -> assert_failure ("missing qubit " ^ qubit)
            in
            `Assoc (replace_assoc qubit q qubit_fields)
        | _ -> assert_failure "qubits must be an object"
      in
      `Assoc (replace_assoc "qubits" qubits fields)
  | _ -> assert_failure "calibration must be an object"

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
        Calibration_common.Envelope.of_json ~path:name ~flux:true envelope_json
      in
      let waveform =
        Calibration_common.Envelope.to_waveform ~anharmonicity_ghz:0.0 parsed
      in
      let times = Array.of_list (json_float_list (json_field "sample_times_ns" case)) in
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

let test_compiled_cases _ =
  let fixture = load_fixture () in
  let circuit_json = json_field "coupled_circuit" fixture in
  let spec = Frontend.parse_circuit_spec circuit_json in
  let model = Hamiltonian.of_circuit_spec spec in
  let base_calibration = json_field "base_calibration" fixture in
  let cases = json_list (json_field "compiled_cases" fixture) in
  assert_bool "fixture has compiled cases" (List.length cases >= 2);
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let flux = json_field "flux" case in
      let calibration_json = set_coupler_flux (clone_json base_calibration) flux in
      let calibration =
        Calibration.Table.of_json ~num_modes:(List.length spec.Ast.trunc_ener_level)
          calibration_json
      in
      let program = Qcis.parse (json_string "program" case) in
      let frame = Calibration.frame_of_string (json_string "frame" case) in
      let compiled = Qcis_compile.compile ~frame model calibration program in
      ignore (Ir.validate_program compiled);
      assert_bool (name ^ ": missing Evolve")
        (List.exists (function Ir.Evolve _ -> true | _ -> false) compiled.Ir.ops);
      let schedule = Pulse_schedule.schedule ~virtual_z_ops:[] program calibration in
      let expected_duration =
        json_float (json_field "expected_total_duration_ns" case)
      in
      assert_bool
        (Printf.sprintf "%s: expected total duration %g got %g" name
           expected_duration schedule.total_duration_ns)
        (Float.abs (schedule.total_duration_ns -. expected_duration) <= 1e-9);
      assert_bool (name ^ ": schedule has flux event")
        (List.exists
           (fun (event : Pulse_schedule.event) ->
             match event.kind with Pulse_schedule.Flux -> true | _ -> false)
           schedule.events))
    cases

let test_invalid_envelopes _ =
  let fixture = load_fixture () in
  let base_calibration = json_field "base_calibration" fixture in
  let entries = json_list (json_field "invalid_envelopes" fixture) in
  assert_bool "fixture has invalid envelope cases" (List.length entries >= 6);
  List.iter
    (fun entry ->
      let _name = json_string "name" entry in
      let envelope = json_field "envelope" entry in
      let needle = json_string "error_contains" entry in
      let target =
        match json_field_opt "target" entry with
        | Some (`String value) -> value
        | _ -> "coupler"
      in
      let calibration_json =
        if target = "qubit" then
          set_qubit_pi (clone_json base_calibration) "Q01" envelope
        else set_coupler_flux (clone_json base_calibration) envelope
      in
      expect_input_error ~needle (fun () ->
          Calibration.Table.of_json ~num_modes:2 calibration_json |> fun
            (_ : Calibration.Table.t) -> ()))
    entries

let test_nonfinite_table_rejected _ =
  let envelope =
    `Assoc
      [
        ("shape", `String "table");
        ("duration_ns", `Float 10.0);
        ("peak_amp", `Float 0.1);
        ("drag_coeff", `Float 0.0);
        ( "points",
          `List
            [
              `List [ `Float 0.0; `Float 0.0 ];
              `List [ `Float Float.nan; `Float 1.0 ];
              `List [ `Float 10.0; `Float 0.0 ];
            ] );
      ]
  in
  expect_input_error ~needle:"finite" (fun () ->
      Calibration_common.Envelope.of_json ~path:"flux" ~flux:true envelope
      |> fun (_ : Calibration_common.Envelope.t) -> ())

let suite =
  "p118 flux table envelopes"
  >::: [
         "provenance" >:: test_provenance;
         "envelope sampling" >:: test_envelope_sampling;
         "compiled cases" >:: test_compiled_cases;
         "invalid envelopes" >:: test_invalid_envelopes;
         "nonfinite table rejected" >:: test_nonfinite_table_rejected;
       ]

let () = run_test_tt_main suite
