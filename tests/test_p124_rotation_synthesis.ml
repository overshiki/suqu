open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P124_ROTATION_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p124_rotation_synthesis.json"

let load_fixture () =
  let path = fixture_path () in
  if not (Sys.file_exists path) then
    assert_failure ("missing P124 fixture: " ^ path);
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

let contains text needle =
  let lower = String.lowercase_ascii text in
  let needle = String.lowercase_ascii needle in
  let rec loop index =
    if index + String.length needle > String.length lower then false
    else if String.sub lower index (String.length needle) = needle then true
    else loop (index + 1)
  in
  loop 0

let expect_input_error f =
  match f () with
  | _ -> assert_failure "expected input error"
  | exception Frontend.Input_error message ->
      assert_bool ("error should mention line: " ^ message)
        (contains message "line")

let parse_calibration ~num_modes json = Calibration.Table.of_json ~num_modes json

let model_of_fixture fixture =
  let circuit_json = json_field "coupled_circuit" fixture in
  let circuit = Frontend.parse_circuit_spec circuit_json in
  Hamiltonian.of_circuit_spec circuit

let rotation_of_program source =
  let program = Qcis.parse source in
  match program.instructions with
  | [ Qcis.Rotation { rotation; qubit; _ } ] -> (qubit, rotation)
  | _ -> assert_failure ("expected one rotation: " ^ source)

let physical_pulse_matrix gate ~drive_phase =
  let angle =
    match gate with
    | Qcis.Gate.X | Qcis.Gate.Y | Qcis.Gate.XY _ -> Float.pi
    | Qcis.Gate.X2P | Qcis.Gate.X2M | Qcis.Gate.Y2P | Qcis.Gate.Y2M | Qcis.Gate.XY2P _ | Qcis.Gate.XY2M _ ->
        Float.pi /. 2.0
  in
  let axis =
    Linalg.matrix_add
      (Linalg.matrix_scale
         (Linalg.complex (sin drive_phase) 0.0)
         Linalg.pauli_x)
      (Linalg.matrix_scale
         (Linalg.complex (cos drive_phase) 0.0)
         Linalg.pauli_y)
  in
  let half = angle /. 2.0 in
  Linalg.matrix_add
    (Linalg.matrix_scale
       (Linalg.complex (cos half) 0.0)
       (Linalg.matrix_identity 2))
    (Linalg.matrix_scale
       (Linalg.complex 0.0 (sin half))
       axis)

let scheduled_matrix schedule =
  let events = Pulse_schedule.events_on schedule (Qubit "Q01") in
  List.fold_left
    (fun acc (event : Pulse_schedule.event) ->
      match event.kind with
      | Pulse_schedule.Gate gate ->
          let phase = Option.get event.drive_phase_rad in
          Linalg.matrix_mul
            (physical_pulse_matrix gate ~drive_phase:phase)
            acc
      | _ -> acc)
    (Linalg.matrix_identity 2)
    events

let check_expanded_structure program =
  let instructions = program.Qcis.instructions in
  match instructions with
  | [ Qcis.Gate _; Qcis.Barrier _; Qcis.Gate _; Qcis.Barrier _;
      Qcis.Gate _; Qcis.Barrier _ ] -> ()
  | _ -> assert_failure "rotation must lower to three pulses with barriers"

let test_matrices _ =
  let fixture = load_fixture () in
  let tolerance = json_float "absolute" (json_field "tolerance" fixture) in
  List.iter
    (fun entry ->
      let name = json_string "name" entry in
      let source = json_string "program" entry in
      let expected = matrix_of_json (json_field "matrix" entry) in
      let _, rotation = rotation_of_program source in
      let actual = Qcis_synth.rotation_matrix rotation in
      assert_bool (name ^ " rotation matrix")
        (Linalg.matrix_equal ~tolerance actual expected))
    (json_list (json_field "cases" fixture))

let test_lowering _ =
  let fixture = load_fixture () in
  let tolerance = json_float "absolute" (json_field "tolerance" fixture) in
  let calibration = parse_calibration ~num_modes:2 (json_field "calibration" fixture) in
  List.iter
    (fun entry ->
      let name = json_string "name" entry in
      let source = json_string "program" entry in
      let target = matrix_of_json (json_field "matrix" entry) in
      let program = Qcis.parse source in
      let expanded, boundary_map = Qcis_synth.expand_rotations program in
      check_expanded_structure expanded;
      assert_equal ~msg:(name ^ " boundary map") [| 0; 6 |] boundary_map;
      let schedule =
        Pulse_schedule.schedule ~virtual_z_ops:[] expanded calibration
      in
      let actual = scheduled_matrix schedule in
      assert_bool (name ^ " synthesized matrix up to global phase")
        (Linalg.matrix_equal_up_to_global_phase ~tolerance target actual);
      let gates =
        List.filter_map
          (fun (event : Pulse_schedule.event) ->
            match event.kind with
            | Pulse_schedule.Gate gate -> Some gate
            | _ -> None)
          (Pulse_schedule.events_on schedule (Qubit "Q01"))
      in
      assert_equal ~msg:(name ^ " pulse count") 3 (List.length gates);
      List.iter
        (fun gate ->
          match gate with
          | Qcis.Gate.XY _ | Qcis.Gate.XY2P _ -> ()
          | _ -> assert_failure (name ^ " must use pi/pi_half XY gates"))
        gates)
    (json_list (json_field "cases" fixture))

let test_compile _ =
  let fixture = load_fixture () in
  let model = model_of_fixture fixture in
  let calibration = parse_calibration ~num_modes:2 (json_field "calibration" fixture) in
  let cases = json_list (json_field "cases" fixture) in
  List.iter
    (fun entry ->
      let name = json_string "name" entry in
      let source = json_string "program" entry in
      let program = Qcis.parse source in
      let expanded, _ = Qcis_synth.expand_rotations program in
      let direct = Qcis_compile.compile model calibration program in
      let pre_expanded = Qcis_compile.compile model calibration expanded in
      assert_equal ~msg:(name ^ " IR identical to expanded")
        (Ir.to_string pre_expanded) (Ir.to_string direct))
    cases;
  let rxy_source = "RXY Q01 0.37 1.2\n" in
  let parsed = Qcis.parse rxy_source in
  let compilation = Qcis.to_compilation_program parsed in
  let roundtrip = Qcis.of_compilation_program compilation in
  let _, parsed_rotation = rotation_of_program rxy_source in
  (match roundtrip.instructions with
  | [ Qcis.Rotation { rotation; _ } ] ->
      assert_equal ~msg:"roundtrip rotation"
        (Qcis_synth.rotation_matrix parsed_rotation)
        (Qcis_synth.rotation_matrix rotation)
  | _ -> assert_failure "roundtrip must preserve rotation instruction");
  let target_source = json_string "invalid_target_program" fixture in
  expect_input_error (fun () ->
      let program = Qcis.parse target_source in
      ignore (Qcis_compile.compile model calibration program))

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
    (json_list (json_field "invalid_programs" fixture))

let suite =
  "p124"
  >::: [
         "matrices" >:: test_matrices;
         "lowering" >:: test_lowering;
         "compile" >:: test_compile;
         "invalid" >:: test_invalid;
       ]

let () = run_test_tt_main suite
