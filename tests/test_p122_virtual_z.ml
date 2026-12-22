open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P122_VIRTUAL_Z_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p122_virtual_z.json"

let load_fixture () =
  let path = fixture_path () in
  if not (Sys.file_exists path) then
    assert_failure ("missing P122 fixture: " ^ path);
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

let parse_calibration ~num_modes json =
  Calibration.Table.of_json ~num_modes json

let parse_ops _fixture json =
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

let expect_input_error ~needle f =
  match f () with
  | _ -> assert_failure ("expected Input_error containing " ^ needle)
  | exception Frontend.Input_error message ->
      let lower = String.lowercase_ascii message in
      let needle_lower = String.lowercase_ascii needle in
      let contains =
        let rec loop i =
          if i + String.length needle_lower > String.length lower then false
          else if String.sub lower i (String.length needle_lower) = needle_lower
          then true
          else loop (i + 1)
        in
        loop 0
      in
      if not contains then
        assert_failure
          (Printf.sprintf "error %S does not contain %S" message needle)

let find_gate_phase (schedule : Pulse_schedule.t) expected_phase =
  let events = Pulse_schedule.events_on schedule (Qubit "Q01") in
  let gates =
    List.filter_map
      (fun (event : Pulse_schedule.event) ->
        match event.kind with
        | Pulse_schedule.Gate (Qcis.Gate.X | Qcis.Gate.X2P) -> event.drive_phase_rad
        | _ -> None)
      events
  in
  assert_bool
    (Printf.sprintf "expected %d drive events, got %d" (List.length expected_phase)
       (List.length gates))
    (List.length gates = List.length expected_phase);
  List.iter2
    (fun expected actual ->
      assert_bool
        (Printf.sprintf "drive phase expected %g got %g" expected actual)
        (Float.abs (expected -. actual) <= 1e-12))
    expected_phase gates

let test_mappings _ =
  let fixture = load_fixture () in
  let tolerance = json_float "absolute" (json_field "tolerance" fixture) in
  List.iter
    (fun entry ->
      let radians = json_float "radians" entry in
      let gate = json_string "gate" entry in
      let phase =
        match gate with
        | "Z" -> Qcis.Phase_gate.Z
        | "S" -> Qcis.Phase_gate.S
        | "SD" -> Qcis.Phase_gate.SD
        | "T" -> Qcis.Phase_gate.T
        | "TD" -> Qcis.Phase_gate.TD
        | "RZ" ->
            let angle =
              match json_field "angle" entry with
              | `Int value -> float_of_int value
              | `Float value -> value
              | _ -> assert_failure "RZ angle must be number"
            in
            Qcis.Phase_gate.RZ angle
        | _ -> assert_failure ("unexpected phase gate " ^ gate)
      in
      let actual = Qcis.Phase_gate.radians phase in
      assert_bool
        (Printf.sprintf "%s expected %g got %g" gate radians actual)
        (Float.abs (actual -. radians) <= tolerance))
    (json_list (json_field "mappings" fixture))

let test_parse_and_roundtrip _ =
  let fixture = load_fixture () in
  let program = Qcis.parse (json_string "parse_program" fixture) in
  let expected = json_list (json_field "parse_expected" fixture) in
  let instructions = program.instructions in
  assert_equal ~msg:"instruction count" (List.length expected)
    (List.length instructions);
  List.iter2
    (fun entry instruction ->
      match instruction with
      | Qcis.Virtual_z { line; qubit; phase } ->
          let expected_line = json_float "line" entry |> int_of_float in
          let expected_gate = json_string "gate" entry in
          let expected_qubit = json_string "qubit" entry in
          let expected_radians = json_float "radians" entry in
          assert_equal ~msg:"line" expected_line line;
          assert_equal ~msg:"qubit" expected_qubit qubit;
          assert_equal ~msg:"gate name" expected_gate
            (Qcis.Phase_gate.name phase);
          assert_bool "radians"
            (Float.abs (Qcis.Phase_gate.radians phase -. expected_radians)
            <= 1e-12)
      | _ -> assert_failure "expected Virtual_z instruction")
    expected instructions;
  let compilation = Qcis.to_compilation_program program in
  let roundtrip = Qcis.of_compilation_program compilation in
  assert_equal ~msg:"roundtrip instruction count" (List.length instructions)
    (List.length roundtrip.instructions);
  assert_bool "roundtrip serializes virtual-Z as physical qcis ops"
    (List.exists
       (fun (located : Compilation.located_operation) ->
         match located.operation with
         | Compilation.Physical physical ->
             physical.Compilation.Physical_op.name = "Z"
             || physical.Compilation.Physical_op.name = "S"
             || physical.Compilation.Physical_op.name = "SD"
             || physical.Compilation.Physical_op.name = "T"
             || physical.Compilation.Physical_op.name = "TD"
             || physical.Compilation.Physical_op.name = "RZ"
         | Compilation.Abstract _ -> false)
       compilation.operations)

let test_schedule _ =
  let fixture = load_fixture () in
  let calibration =
    parse_calibration ~num_modes:2 (json_field "calibration" fixture)
  in
  List.iter
    (fun entry ->
      let name = json_string "name" entry in
      let program = Qcis.parse (json_string "program" entry) in
      let schedule =
        Pulse_schedule.schedule ~virtual_z_ops:[] program calibration
      in
      let expected_duration = json_float "expected_total_duration_ns" entry in
      assert_bool(name ^ " total duration")
        (Float.abs (schedule.total_duration_ns -. expected_duration) <= 1e-12);
      let expected_phases =
        List.map
          (fun value ->
            match value with
            | `Float value -> value
            | `Int value -> float_of_int value
            | _ -> assert_failure "phase must be number")
          (json_list (json_field "expected_gate_phases" entry))
      in
      find_gate_phase schedule expected_phases;
      let virtual_events =
        List.filter
          (fun (event : Pulse_schedule.event) ->
            match event.kind with
            | Pulse_schedule.Virtual_z _ -> true
            | _ -> false)
          (Pulse_schedule.events_on schedule (Qubit "Q01"))
      in
      assert_bool(name ^ " has virtual events")
        (virtual_events <> []);
      List.iter
        (fun (event : Pulse_schedule.event) ->
          assert_bool(name ^ " zero virtual duration")
            (event.pulse_duration_ns = 0.0 && event.start_ns = event.end_ns))
        virtual_events;
      let basis = json_field "expected_measurement_basis" entry in
      match schedule.measurement with
      | None -> assert_failure "missing measurement"
      | Some measurement ->
          List.iter
            (fun qubit ->
              let expected = 
                (match json_field qubit basis with
                 | `Float v -> v
                 | `Int v -> float_of_int v
                 | _ -> assert_failure "basis must be number") in
              let actual = List.assoc qubit measurement.basis_virtual_z_rad in
              assert_bool
                (Printf.sprintf "%s basis %s expected %g got %g" name qubit
                   expected actual)
                (Float.abs (actual -. expected) <= 1e-12))
            [ "Q01" ])
    (json_list (json_field "schedule_cases" fixture))

let test_no_physical_ir_and_duration _ =
  let fixture = load_fixture () in
  let spec =
    Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture)
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let calibration =
    parse_calibration ~num_modes:2 (json_field "calibration" fixture)
  in
  let baseline = Qcis.parse (json_string "baseline_program" fixture) in
  let case =
    List.find
      (fun entry -> json_string "name" entry = "single_z")
      (json_list (json_field "schedule_cases" fixture))
  in
  let with_virtual_z = Qcis.parse (json_string "program" case) in
  let compiled_baseline = Qcis_compile.compile model calibration baseline in
  let compiled_virtual =
    Qcis_compile.compile model calibration with_virtual_z
  in
  assert_equal ~msg:"virtual-Z must add no IR operations"
    (List.length compiled_baseline.Ir.ops)
    (List.length compiled_virtual.Ir.ops);
  let baseline_schedule = Pulse_schedule.schedule baseline calibration in
  let virtual_schedule =
    Pulse_schedule.schedule with_virtual_z calibration
  in
  assert_bool "virtual-Z must add no duration"
    (Float.abs
       (baseline_schedule.total_duration_ns
       -. virtual_schedule.total_duration_ns)
    <= 1e-12);
  let gate_events =
    List.filter
      (fun (event : Pulse_schedule.event) ->
        match event.kind with
        | Pulse_schedule.Gate _ -> true
        | _ -> false)
      virtual_schedule.events
  in
  let gate_program_events =
    List.filter
      (fun (event : Pulse_schedule.event) ->
        match event.kind with
        | Pulse_schedule.Gate _ -> true
        | _ -> false)
      baseline_schedule.events
  in
  assert_equal ~msg:"same physical gate count"
    (List.length gate_program_events)
    (List.length gate_events)

let test_merge_with_residual_and_synth _ =
  let fixture = load_fixture () in
  let spec =
    Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture)
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let merge = json_field "merge_case" fixture in
  let program = Qcis.parse (json_string "program" merge) in
  let residual_calibration =
    parse_calibration ~num_modes:2 (json_field "calibration_residual" fixture)
  in
  let base_calibration =
    parse_calibration ~num_modes:2 (json_field "calibration" fixture)
  in
  let caller_ops =
    parse_ops fixture (json_field "caller_virtual_z_ops" merge)
  in
  let expected_residual =
    parse_ops fixture (json_field "expected_residual_ops" merge)
  in
  let actual_residual = Qcis_compile.residual_virtual_z_ops residual_calibration program in
  assert_equal ~msg:"residual ops" expected_residual actual_residual;
  let effective_ops =
    List.stable_sort
      (fun a b ->
        compare a.Pulse_schedule_core.at_instruction_index
          b.Pulse_schedule_core.at_instruction_index)
      (expected_residual @ caller_ops)
  in
  let compiled_merged =
    Qcis_compile.compile model residual_calibration program
      ~virtual_z_ops:caller_ops
  in
  let compiled_manual =
    Qcis_compile.compile model base_calibration program
      ~virtual_z_ops:effective_ops
  in
  assert_equal ~msg:"residual + caller + textual merge"
    (Ir.to_string compiled_manual)
    (Ir.to_string compiled_merged);
  let schedule =
    Pulse_schedule.schedule ~virtual_z_ops:effective_ops program
      base_calibration
  in
  let expected_duration = json_float "expected_total_duration_ns" merge in
  assert_bool "merge duration"
    (Float.abs (schedule.total_duration_ns -. expected_duration) <= 1e-12);
  let expected_x2p = json_float "expected_x2p_drive_phase_rad" merge in
  find_gate_phase schedule [ expected_x2p ];
  match schedule.measurement with
  | None -> assert_failure "missing merged measurement"
  | Some measurement ->
      let basis = json_field "expected_measurement_basis" merge in
      List.iter
        (fun qubit ->
          let expected = 
                (match json_field qubit basis with
                 | `Float v -> v
                 | `Int v -> float_of_int v
                 | _ -> assert_failure "basis must be number") in
          let actual = List.assoc qubit measurement.basis_virtual_z_rad in
          assert_bool
            (Printf.sprintf "merged basis %s expected %g got %g" qubit expected
               actual)
            (Float.abs (actual -. expected) <= 1e-12))
        [ "Q01"; "Q02" ]

let test_invalid_parse _ =
  let fixture = load_fixture () in
  let entries = json_list (json_field "invalid_parse" fixture) in
  List.iter
    (fun entry ->
      let needle = json_string "error_contains" entry in
      let text = json_string "program" entry in
      expect_input_error ~needle (fun () -> Qcis.parse text))
    entries

let test_invalid_schedule _ =
  let fixture = load_fixture () in
  let calibration =
    parse_calibration ~num_modes:2 (json_field "calibration" fixture)
  in
  let entries = json_list (json_field "invalid_schedule" fixture) in
  List.iter
    (fun entry ->
      let needle = json_string "error_contains" entry in
      let text = json_string "program" entry in
      expect_input_error ~needle (fun () ->
          let program = Qcis.parse text in
          ignore (Pulse_schedule.schedule program calibration)))
    entries

let suite =
  "p122_virtual_z"
  >::: [
         "mappings" >:: test_mappings;
         "parse_and_roundtrip" >:: test_parse_and_roundtrip;
         "schedule" >:: test_schedule;
         "no_physical_ir_and_duration" >:: test_no_physical_ir_and_duration;
         "merge_with_residual_and_synth" >:: test_merge_with_residual_and_synth;
         "invalid_parse" >:: test_invalid_parse;
         "invalid_schedule" >:: test_invalid_schedule;
       ]

let () = run_test_tt_main suite
