open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P123_XY_AZIMUTH_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p123_xy_azimuth.json"

let load_fixture () =
  let path = fixture_path () in
  if not (Sys.file_exists path) then
    assert_failure ("missing P123 fixture: " ^ path);
  match Yojson.Safe.from_file path with
  | `Assoc _ as json -> json
  | _ -> assert_failure "fixture must be a JSON object"

let json_field name = function
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> assert_failure ("missing field " ^ name))
  | _ -> assert_failure "expected object"

let json_string name json =
  match json_field name json with
  | `String value -> value
  | _ -> assert_failure (name ^ " must be string")

let json_float name json =
  match json_field name json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> assert_failure (name ^ " must be number")

let json_list json =
  match json with
  | `List values -> values
  | _ -> assert_failure "expected list"

let matrix_of_json json =
  Array.of_list
    (List.map
       (fun row ->
         Array.of_list
           (List.map
              (fun entry ->
                Linalg.complex (json_float "re" entry)
                  (json_float "im" entry))
              (json_list row)))
       (json_list json))

let single_gate source =
  let program = Qcis.parse source in
  match program.instructions with
  | [ Qcis.Gate { gate; _ } ] -> gate
  | _ -> assert_failure ("expected one gate: " ^ source)

let parse_calibration ~num_modes json = Calibration.Table.of_json ~num_modes json

let parse_ops json =
  List.map
    (fun entry ->
      let qubit = json_string "qubit" entry in
      let radians = json_float "radians" entry in
      let index =
        match json_field "at_instruction_index" entry with
        | `Int value -> value
        | _ -> assert_failure "index must be int"
      in
      { Pulse_schedule_core.at_instruction_index = index; qubit; radians })
    (json_list json)

let phases_of_schedule schedule =
  List.filter_map
    (fun (event : Pulse_schedule.event) ->
      match event.kind with
      | Pulse_schedule.Gate _ -> event.drive_phase_rad
      | _ -> None)
    (Pulse_schedule.events_on schedule (Qubit "Q01"))

let expect_input_error f =
  match f () with
  | _ -> assert_failure "expected input error"
  | exception Frontend.Input_error message ->
      let lower = String.lowercase_ascii message in
      let contains needle =
        let rec loop i =
          if i + String.length needle > String.length lower then false
          else if String.sub lower i (String.length needle) = needle then true
          else loop (i + 1)
        in
        loop 0
      in
      assert_bool ("error should mention line: " ^ message) (contains "line")

let test_aliases _ =
  let fixture = load_fixture () in
  let tolerance = json_float "absolute" (json_field "tolerance" fixture) in
  List.iter
    (fun entry ->
      let legacy_name = json_string "legacy" entry in
      let opcode = json_string "opcode" entry in
      let azimuth = json_float "azimuth" entry in
      let legacy_phase = json_float "legacy_phase" entry in
      let xy_phase = json_float "xy_phase" entry in
      let angle = json_float "angle" entry in
      let legacy = single_gate (legacy_name ^ " Q01\n") in
      let xy =
        single_gate (Printf.sprintf "%s Q01 %.17g\n" opcode azimuth)
      in
      assert_equal ~msg:"legacy name" legacy_name (Qcis.Gate.name legacy);
      assert_equal ~msg:"XY name" opcode (Qcis.Gate.name xy);
      assert_bool "legacy phase"
        (Float.abs (Qcis.Gate.phase_rad legacy -. legacy_phase) <= tolerance);
      assert_bool "XY phase"
        (Float.abs (Qcis.Gate.phase_rad xy -. xy_phase) <= tolerance);
      let legacy_matrix =
        Qcis_synth.native_pulse_matrix legacy
          ~phase_rad:(Qcis.Gate.phase_rad legacy)
      in
      let xy_matrix =
        Qcis_synth.native_pulse_matrix xy
          ~phase_rad:(Qcis.Gate.phase_rad xy)
      in
      assert_bool "alias logical matrices differ"
        (Linalg.matrix_equal ~tolerance legacy_matrix xy_matrix);
      let half = angle /. 2.0 in
      assert_bool "native matrix angle"
        (Float.abs
           (Float.abs legacy_matrix.(0).(0).Linalg.re
           -. Float.cos half)
         <= tolerance))
    (json_list (json_field "aliases" fixture))

let test_rotated_axes _ =
  let fixture = load_fixture () in
  let tolerance = json_float "absolute" (json_field "tolerance" fixture) in
  List.iter
    (fun entry ->
      let opcode = json_string "opcode" entry in
      let azimuth = json_float "azimuth" entry in
      let phase = json_float "phase" entry in
      let source = Printf.sprintf "%s Q01 %.17g\n" opcode azimuth in
      let gate = single_gate source in
      assert_bool "gate phase"
        (Float.abs (Qcis.Gate.phase_rad gate -. phase) <= tolerance);
      let logical =
        Qcis_synth.native_pulse_matrix gate
          ~phase_rad:(Qcis.Gate.phase_rad gate)
      in
      let expected_logical = matrix_of_json (json_field "logical_matrix" entry) in
      assert_bool "logical rotated-axis matrix"
        (Linalg.matrix_equal ~tolerance logical expected_logical);
      let physical =
        Qcis_synth.native_pulse_matrix gate
          ~phase_rad:(-.phase -. (Float.pi /. 2.0))
      in
      let expected_physical =
        matrix_of_json (json_field "physical_matrix" entry)
      in
      assert_bool "physical lowerer matrix"
        (Linalg.matrix_equal ~tolerance physical expected_physical))
    (json_list (json_field "gates" fixture))

let test_schedule_and_compile _ =
  let fixture = load_fixture () in
  let tolerance = json_float "absolute" (json_field "tolerance" fixture) in
  let program = Qcis.parse (json_string "schedule_program" fixture) in
  let calibration =
    parse_calibration ~num_modes:2 (json_field "calibration" fixture)
  in
  let schedule = Pulse_schedule.schedule ~virtual_z_ops:[] program calibration in
  let expected_duration = json_float "schedule_expected_duration_ns" fixture in
  assert_bool "duration"
    (Float.abs (schedule.total_duration_ns -. expected_duration) <= tolerance);
  let expected_phases =
    List.map
      (function
        | `Float value -> value
        | `Int value -> float_of_int value
        | _ -> assert_failure "phase must be number")
      (json_list (json_field "schedule_expected_phases" fixture))
  in
  let actual_phases = phases_of_schedule schedule in
  assert_equal ~msg:"phase count" (List.length expected_phases)
    (List.length actual_phases);
  List.iter2
    (fun expected actual ->
      assert_bool "drive phase"
        (Float.abs (expected -. actual) <= tolerance))
    expected_phases actual_phases;
  let virtual_ops =
    parse_ops (json_field "schedule_virtual_z_ops" fixture)
  in
  let schedule_with_vz =
    Pulse_schedule.schedule ~virtual_z_ops:virtual_ops program calibration
  in
  let expected_virtual_phases =
    List.map
      (function
        | `Float value -> value
        | `Int value -> float_of_int value
        | _ -> assert_failure "phase must be number")
      (json_list (json_field "schedule_expected_virtual_phases" fixture))
  in
  let actual_virtual_phases = phases_of_schedule schedule_with_vz in
  assert_equal ~msg:"virtual phase count" (List.length expected_virtual_phases)
    (List.length actual_virtual_phases);
  List.iter2
    (fun expected actual ->
      assert_bool "virtual-z combined drive phase"
        (Float.abs (expected -. actual) <= tolerance))
    expected_virtual_phases actual_virtual_phases;
  (match schedule_with_vz.measurement with
  | None -> assert_failure "missing measurement"
  | Some measurement ->
      let expected = json_float "schedule_expected_measurement_basis" fixture in
      let actual = List.assoc "Q01" measurement.basis_virtual_z_rad in
      assert_bool "measurement basis"
        (Float.abs (expected -. actual) <= tolerance));
  let spec =
    Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture)
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let compiled = Qcis_compile.compile model calibration program in
  ignore (Ir.validate_program compiled);
  let legacy = Qcis.parse "X Q01\nB Q01\nM Q01\n" in
  let alias = Qcis.parse "XY Q01 0\nB Q01\nM Q01\n" in
  let legacy_ir = Qcis_compile.compile model calibration legacy in
  let alias_ir = Qcis_compile.compile model calibration alias in
  assert_equal ~msg:"X/XY(0) textual IR bit-identical"
    (Ir.to_string legacy_ir) (Ir.to_string alias_ir)

let test_roundtrip _ =
  List.iter
    (fun (source, expected_name) ->
      let program = Qcis.parse source in
      let compilation = Qcis.to_compilation_program program in
      let decoded = Qcis.of_compilation_program compilation in
      let gate = single_gate source in
      let decoded_gate =
        match decoded.instructions with
        | [ Qcis.Gate { gate; _ } ] -> gate
        | _ -> assert_failure ("roundtrip should keep one gate: " ^ source)
      in
      assert_equal ~msg:"roundtrip name" expected_name
        (Qcis.Gate.name decoded_gate);
      assert_bool "roundtrip phase"
        (Float.abs
           (Qcis.Gate.phase_rad decoded_gate -. Qcis.Gate.phase_rad gate)
         <= 1e-12))
    [
      ("XY Q01 0.37\n", "XY");
      ("XY2P Q01 -1.2\n", "XY2P");
      ("XY2M Q01 2.4\n", "XY2M");
    ]

let test_invalid _ =
  let fixture = load_fixture () in
  List.iter
    (fun source ->
      match source with
      | `String text ->
          expect_input_error (fun () ->
              let _ = Qcis.parse text in
              ())
      | _ -> assert_failure "invalid program must be string")
    (json_list (json_field "invalid_programs" fixture));
  let target_program = json_string "invalid_target_program" fixture in
  let calibration =
    Calibration.Table.of_json ~num_modes:2 (json_field "calibration" fixture)
  in
  let model =
    Hamiltonian.of_circuit_spec
      (Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture))
  in
  (match
     let program = Qcis.parse target_program in
     Qcis_compile.compile model calibration program
   with
  | _ -> assert_failure "unknown target must fail compilation"
  | exception Frontend.Input_error message ->
      let lower = String.lowercase_ascii message in
      let rec contains i =
        if i + 3 > String.length lower then false
        else if String.sub lower i 3 = "q99" then true
        else contains (i + 1)
      in
      assert_bool ("unknown target error: " ^ message) (contains 0))

let suite =
  "p123"
  >::: [
         "aliases" >:: test_aliases;
         "rotated_axes" >:: test_rotated_axes;
         "schedule_and_compile" >:: test_schedule_and_compile;
         "roundtrip" >:: test_roundtrip;
         "invalid" >:: test_invalid;
       ]

let () = run_test_tt_main suite
