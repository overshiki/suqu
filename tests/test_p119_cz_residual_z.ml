open OUnit2
open Suqu

let fixture_path () =
  try Sys.getenv "SUQU_P119_CZ_RESIDUAL_Z_FIXTURE"
  with Not_found -> failwith "SUQU_P119_CZ_RESIDUAL_Z_FIXTURE is not set"

let load_fixture () = Yojson.Safe.from_file (fixture_path ())

let json_field name = function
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

let set_coupler_fields calibration fields_to_set =
  match calibration with
  | `Assoc fields ->
      let couplers =
        match json_field "couplers" calibration with
        | `Assoc coupler_fields ->
            let coupler =
              match List.assoc_opt "G0102" coupler_fields with
              | Some (`Assoc g_fields) ->
                  `Assoc
                    (List.fold_left
                       (fun acc (key, value) -> replace_assoc key value acc)
                       g_fields fields_to_set)
              | _ -> assert_failure "missing coupler G0102"
            in
            `Assoc (replace_assoc "G0102" coupler coupler_fields)
        | _ -> assert_failure "couplers must be an object"
      in
      `Assoc (replace_assoc "couplers" couplers fields)
  | _ -> assert_failure "calibration must be an object"

let calibration_with_coupler fixture case =
  let base = json_field "base_calibration" fixture in
  let qubits =
    match json_list (json_field "qubits" case) with
    | [ `String left; `String right ] -> `List [ `String left; `String right ]
    | _ -> assert_failure "qubits must be two strings"
  in
  let fields =
    match json_field "qubit_phases_rad" case with
    | `Null -> [ ("qubits", qubits) ]
    | phases -> [ ("qubits", qubits); ("qubit_phases_rad", phases) ]
  in
  set_coupler_fields (clone_json base) fields

let parse_calibration ~num_modes json =
  Calibration.Table.of_json ~num_modes json

let parse_ops fixture json_ops =
  ignore fixture;
  List.map
    (fun op ->
      {
        Pulse_schedule.at_instruction_index =
          int_of_float (json_float (json_field "at_instruction_index" op));
        qubit = json_string "qubit" op;
        radians = json_float (json_field "radians" op);
      })
    (json_list json_ops)

let ops_to_string ops =
  String.concat ";"
    (List.map
       (fun (op : Pulse_schedule.virtual_z_op) ->
         Printf.sprintf "%d:%s:%.17g" op.at_instruction_index op.qubit
           op.radians)
       ops)

let test_provenance _ =
  let fixture = load_fixture () in
  let provenance = json_field "provenance" fixture in
  assert_equal ~msg:"reference class" "independent_numpy_scipy"
    (json_string "reference_class" provenance);
  assert_bool "imports_pysuqu false"
    (not (json_bool (json_field "imports_pysuqu" provenance)));
  assert_bool "imports_qutip false"
    (not (json_bool (json_field "imports_qutip" provenance)));
  assert_bool "uses engine output false"
    (not (json_bool (json_field "uses_engine_output_as_reference" provenance)))

let test_phase_cases_parse_and_residual_ops _ =
  let fixture = load_fixture () in
  let program = Qcis.parse (json_string "program" fixture) in
  let cases = json_list (json_field "phase_cases" fixture) in
  assert_bool "fixture has phase cases" (List.length cases = 4);
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let calibration_json = calibration_with_coupler fixture case in
      let calibration = parse_calibration ~num_modes:2 calibration_json in
      let coupler = Calibration.Table.coupler calibration "G0102" in
      let expected_phases =
        match json_list (json_field "expected_parsed_phases" case) with
        | [ first; second ] -> (json_float first, json_float second)
        | _ -> assert_failure "expected_parsed_phases must have two entries"
      in
      let actual_left, actual_right = coupler.qubit_phases_rad in
      assert_bool
        (Printf.sprintf "%s: left phase expected %g got %g" name
           (fst expected_phases) actual_left)
        (Float.abs (actual_left -. fst expected_phases) <= 1e-15);
      assert_bool
        (Printf.sprintf "%s: right phase expected %g got %g" name
           (snd expected_phases) actual_right)
        (Float.abs (actual_right -. snd expected_phases) <= 1e-15);
      let expected_ops = parse_ops fixture (json_field "expected_residual_ops" case) in
      let actual_ops = Qcis_compile.residual_virtual_z_ops calibration program in
      assert_equal ~msg:name ~printer:(fun s -> s)
        (ops_to_string expected_ops)
        (ops_to_string actual_ops))
    cases

let test_default_zero_bit_identical _ =
  let fixture = load_fixture () in
  let spec = Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture) in
  let model = Hamiltonian.of_circuit_spec spec in
  let program = Qcis.parse (json_string "program" fixture) in
  let calibration_json_for name =
    let cases = json_list (json_field "phase_cases" fixture) in
    let case =
      List.find (fun case -> json_string "name" case = name) cases
    in
    calibration_with_coupler fixture case
  in
  let default_calibration =
    parse_calibration ~num_modes:2 (calibration_json_for "default_zero")
  in
  let zero_calibration =
    parse_calibration ~num_modes:2 (calibration_json_for "explicit_zero")
  in
  let compiled_default =
    Qcis_compile.compile model default_calibration program
  in
  let compiled_explicit_zero =
    Qcis_compile.compile model zero_calibration program
  in
  assert_equal ~msg:"zero default must compile bit-identically"
    (Ir.to_string compiled_default)
    (Ir.to_string compiled_explicit_zero)

let test_merge_with_synth_virtual_z _ =
  let fixture = load_fixture () in
  let spec = Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture) in
  let model = Hamiltonian.of_circuit_spec spec in
  let program = Qcis.parse (json_string "program" fixture) in
  let merge = json_field "merge_case" fixture in
  let phases = json_field "qubit_phases_rad" merge in
  let case =
    `Assoc
      [
        ("name", `String "merge");
        ("qubits", `List [ `String "Q01"; `String "Q02" ]);
        ("qubit_phases_rad", phases);
      ]
  in
  let residual_calibration =
    parse_calibration ~num_modes:2 (calibration_with_coupler fixture case)
  in
  let base_calibration =
    parse_calibration ~num_modes:2 (json_field "base_calibration" fixture)
  in
  let synth_ops = parse_ops fixture (json_field "synth_virtual_z_ops" merge) in
  let expected_ops =
    parse_ops fixture (json_field "expected_effective_ops" merge)
  in
  let compiled_with_residual_and_synth =
    Qcis_compile.compile model residual_calibration program
      ~virtual_z_ops:synth_ops
  in
  let compiled_manual =
    Qcis_compile.compile model base_calibration program
      ~virtual_z_ops:expected_ops
  in
  let compiled_synth_only =
    Qcis_compile.compile model base_calibration program
      ~virtual_z_ops:synth_ops
  in
  let compiled_residual_only =
    Qcis_compile.compile model residual_calibration program
  in
  assert_equal ~msg:"residual plus synth must merge into expected virtual-Z"
    (Ir.to_string compiled_manual)
    (Ir.to_string compiled_with_residual_and_synth);
  assert_bool "merge must differ from synth only"
    (Ir.to_string compiled_synth_only
    <> Ir.to_string compiled_with_residual_and_synth);
  assert_bool "merge must differ from residual only"
    (Ir.to_string compiled_residual_only
    <> Ir.to_string compiled_with_residual_and_synth);
  let schedule =
    Pulse_schedule.schedule ~virtual_z_ops:expected_ops program
      residual_calibration
  in
  let expected_x2p_phase =
    json_float (json_field "expected_x2p_gate_phase_rad" merge)
  in
  let gate_events = Pulse_schedule.events_on schedule (Qubit "Q01") in
  let x2p_event =
    List.find
      (fun (event : Pulse_schedule.event) ->
        match event.kind with
        | Pulse_schedule.Gate (Qcis.Gate.X2P | Qcis.Gate.X2M) -> true
        | _ -> false)
      gate_events
  in
  let actual_phase =
    match x2p_event.drive_phase_rad with
    | Some phase -> phase
    | None -> assert_failure "X2P event missing drive phase"
  in
  assert_bool
    (Printf.sprintf "X2P drive phase expected %g got %g" expected_x2p_phase
       actual_phase)
    (Float.abs (actual_phase -. expected_x2p_phase) <= 1e-12);
  let basis = json_field "expected_measurement_basis_phases" merge in
  match schedule.measurement with
  | None -> assert_failure "missing measurement schedule"
  | Some measurement ->
      List.iter
        (fun qubit ->
          let expected = json_float (json_field qubit basis) in
          let actual = List.assoc qubit measurement.basis_virtual_z_rad in
          assert_bool
            (Printf.sprintf "measurement basis %s expected %g got %g" qubit
               expected actual)
            (Float.abs (actual -. expected) <= 1e-12))
        [ "Q01"; "Q02" ]

let test_invalid_couplers _ =
  let fixture = load_fixture () in
  let base = json_field "base_calibration" fixture in
  let entries = json_list (json_field "invalid_couplers" fixture) in
  assert_bool "fixture has invalid coupler cases" (List.length entries >= 4);
  List.iter
    (fun entry ->
      let _name = json_string "name" entry in
      let needle = json_string "error_contains" entry in
      let phases = json_field "qubit_phases_rad" entry in
      let calibration_json =
        set_coupler_fields (clone_json base)
          [ ("qubit_phases_rad", phases) ]
      in
      expect_input_error ~needle (fun () ->
          parse_calibration ~num_modes:2 calibration_json
          |> fun (_ : Calibration.Table.t) -> ()))
    entries

let suite =
  "p119 cz residual local Z phases"
  >::: [
         "provenance" >:: test_provenance;
         "phase cases parse and residual ops"
         >:: test_phase_cases_parse_and_residual_ops;
         "default zero bit identical" >:: test_default_zero_bit_identical;
         "merge with synth virtual-Z" >:: test_merge_with_synth_virtual_z;
         "invalid couplers" >:: test_invalid_couplers;
       ]

let () = run_test_tt_main suite
