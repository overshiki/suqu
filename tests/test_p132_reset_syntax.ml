(* P132: QCIS LRU/RST syntax, parse/compilation roundtrip, calibrated
   qubit-channel scheduling durations, and strict conflict/calibration errors. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P132_RESET_SYNTAX_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p132_reset_syntax.json"

let load_fixture () = Yojson.Safe.from_file (fixture_path ())

let json_field (name : string) (json : Yojson.Safe.t) : Yojson.Safe.t =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> assert_failure (Printf.sprintf "missing field %S" name))
  | _ -> assert_failure (Printf.sprintf "expected JSON object for field %S" name)

let json_string name (json : Yojson.Safe.t) =
  match json_field name json with
  | `String value -> value
  | _ -> assert_failure (Printf.sprintf "field %S must be a string" name)

let json_int name (json : Yojson.Safe.t) =
  match json_field name json with
  | `Int value -> value
  | _ -> assert_failure (Printf.sprintf "field %S must be an integer" name)

let json_float name (json : Yojson.Safe.t) =
  match json_field name json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> assert_failure (Printf.sprintf "field %S must be a number" name)

let json_bool name (json : Yojson.Safe.t) =
  match json_field name json with
  | `Bool value -> value
  | _ -> assert_failure (Printf.sprintf "field %S must be a boolean" name)

let json_list name (json : Yojson.Safe.t) : Yojson.Safe.t list =
  match json_field name json with
  | `List values -> values
  | _ -> assert_failure (Printf.sprintf "field %S must be a list" name)

let contains_substring ~needle haystack =
  let needle_length = String.length needle in
  let haystack_length = String.length haystack in
  let rec loop index =
    if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else loop (index + 1)
  in
  needle_length = 0 || loop 0

let assert_contains ~name ~needle haystack =
  assert_bool
    (Printf.sprintf "%s: expected %S in %S" name needle haystack)
    (contains_substring ~needle haystack)

let expect_input_error ~name ~needles action =
  let message =
    try
      ignore (action ());
      assert_failure
        (Printf.sprintf "%s: expected an input error containing %s" name
           (String.concat ", " needles))
    with
    | Frontend.Input_error message -> message
    | Invalid_argument message -> message
  in
  List.iter (fun needle -> assert_contains ~name ~needle message) needles

let close expected actual =
  Float.abs (expected -. actual) <= 1e-12 *. Float.max 1.0 (Float.max (Float.abs expected) (Float.abs actual))

let calibration_of_fixture fixture =
  Calibration.Table.of_json ~num_modes:2 (json_field "calibration" fixture)

let instruction_matches expected actual =
  let kind = json_string "kind" expected in
  let line = json_int "line" expected in
  match (kind, actual) with
  | "Lru", Qcis.Lru { line = actual_line; qubit } ->
      actual_line = line
      && qubit = json_string "qubit" expected
  | "Rst", Qcis.Rst { line = actual_line; qubit } ->
      actual_line = line
      && qubit = json_string "qubit" expected
  | "Erst", Qcis.Erst { line = actual_line; qubit } ->
      actual_line = line
      && qubit = json_string "qubit" expected
  | "Barrier", Qcis.Barrier { line = actual_line; _ } -> actual_line = line
  | _ -> false

let physical_matches expected actual =
  let name = json_string "name" expected in
  let targets =
    json_list "targets" expected
    |> List.map (function
         | `String value -> value
         | _ -> assert_failure "physical target must be a string")
  in
  match actual with
  | Compilation.Physical op ->
      Compilation.qualified_name_to_string (Compilation.Physical_op.name op)
      = "Qcis." ^ name
      && op.Compilation.Physical_op.targets = targets
  | Compilation.Abstract _ -> false

let event_kind_name = function
  | Pulse_schedule.Gate _ -> "Gate"
  | Pulse_schedule.Virtual_z _ -> "Virtual_z"
  | Pulse_schedule.Flux -> "Flux"
  | Pulse_schedule.Idle -> "Idle"
  | Pulse_schedule.Lru -> "Lru"
  | Pulse_schedule.Rst -> "Rst"
  | Pulse_schedule.Erst -> "Erst"
  | Pulse_schedule.Measure -> "Measure"

let test_provenance _ =
  let fixture = load_fixture () in
  let provenance = json_field "provenance" fixture in
  assert_equal "independent_numpy_scipy"
    (json_string "reference_class" provenance);
  assert_bool "imports_pysuqu false"
    (not (json_bool "imports_pysuqu" provenance));
  assert_bool "imports_qutip false"
    (not (json_bool "imports_qutip" provenance));
  assert_bool "uses engine output false"
    (not (json_bool "uses_engine_output_as_reference" provenance));
  assert_bool "method nonempty"
    (String.length (json_string "method" provenance) > 0)

let test_valid_syntax_and_roundtrip _ =
  let fixture = load_fixture () in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let text = json_string "text" case in
      let program = Qcis.parse text in
      let expected_instructions = json_list "instructions" case in
      assert_equal ~msg:(name ^ ": instruction count") ~printer:string_of_int
        (List.length expected_instructions)
        (List.length program.instructions);
      List.iter2
        (fun expected actual ->
          assert_bool
            (Printf.sprintf "%s: parsed instruction mismatch" name)
            (instruction_matches expected actual))
        expected_instructions program.instructions;
      let compilation = Qcis.to_compilation_program program in
      let expected_physical = json_list "physical" case in
      assert_equal ~msg:(name ^ ": physical count") ~printer:string_of_int
        (List.length expected_physical)
        (List.length compilation.operations);
      List.iter2
        (fun expected actual ->
          assert_bool
            (Printf.sprintf "%s: physical operation mismatch" name)
            (physical_matches expected actual))
        expected_physical
        (List.map
           (fun (located : Compilation.located_operation) -> located.operation)
           compilation.operations);
      let roundtrip = Qcis.of_compilation_program compilation in
      assert_bool (name ^ ": compilation roundtrip must preserve instructions")
        (roundtrip.instructions = program.instructions);
      let expanded, _ = Qcis_synth.expand_rotations program in
      assert_bool (name ^ ": rotation expansion preserves LRU/RST")
        (expanded.instructions = program.instructions))
    (json_list "valid_programs" fixture)

let find_event_by_line name line events =
  match List.find_opt (fun (event : Pulse_schedule.event) -> event.line = line) events with
  | Some event -> event
  | None ->
      assert_failure (Printf.sprintf "%s: no schedule event at line %d" name line)

let test_schedule_cases _ =
  let fixture = load_fixture () in
  let calibration = calibration_of_fixture fixture in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let program = Qcis.parse (json_string "text" case) in
      let schedule = Pulse_schedule.schedule program calibration in
      assert_bool
        (Printf.sprintf "%s: total_duration_ns expected %.17g got %.17g" name
           (json_float "total_duration_ns" case)
           schedule.total_duration_ns)
        (close (json_float "total_duration_ns" case) schedule.total_duration_ns);
      let expected_block_durations =
        json_list "block_durations_ns" case
        |> List.map (function
             | `Float value -> value
             | `Int value -> float_of_int value
             | _ -> assert_failure (name ^ ": block duration must be numeric"))
      in
      assert_equal ~msg:(name ^ ": block count") ~printer:string_of_int
        (List.length expected_block_durations)
        (List.length schedule.blocks);
      List.iter2
        (fun expected block ->
          assert_bool
            (Printf.sprintf "%s: block duration expected %.17g got %.17g" name
               expected block.Pulse_schedule_core.duration_ns)
            (close expected block.Pulse_schedule_core.duration_ns))
        expected_block_durations schedule.blocks;
      let expected_events = json_list "events" case in
      assert_equal ~msg:(name ^ ": event count") ~printer:string_of_int
        (List.length expected_events)
        (List.length schedule.events);
      List.iter
        (fun expected ->
          let line = json_int "line" expected in
          let event = find_event_by_line name line schedule.events in
          assert_equal
            ~msg:(Printf.sprintf "%s line %d: channel" name line)
            ~printer:(fun s -> s)
            (json_string "channel" expected)
            (Pulse_schedule.channel_name event.channel);
          assert_equal
            ~msg:(Printf.sprintf "%s line %d: kind" name line)
            ~printer:(fun s -> s)
            (json_string "kind" expected)
            (event_kind_name event.kind);
          List.iter
            (fun field ->
              let expected_float = json_float field expected in
              let actual_float =
                match field with
                | "start_ns" -> event.start_ns
                | "end_ns" -> event.end_ns
                | "pulse_duration_ns" -> event.pulse_duration_ns
                | "idle_after_ns" -> event.idle_after_ns
                | other ->
                    assert_failure
                      (Printf.sprintf "%s: unknown event field %S" name other)
              in
              assert_bool
                (Printf.sprintf "%s line %d %s expected %.17g got %.17g" name
                   line field expected_float actual_float)
                (close expected_float actual_float))
            [ "start_ns"; "end_ns"; "pulse_duration_ns"; "idle_after_ns" ])
        expected_events)
    (json_list "schedule_cases" fixture)

let test_missing_calibration_cases _ =
  let fixture = load_fixture () in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let calibration =
        Calibration.Table.of_json ~num_modes:2 (json_field "calibration" case)
      in
      let program = Qcis.parse (json_string "text" case) in
      let needles =
        json_list "error_contains" case
        |> List.map (function
             | `String value -> value
             | _ -> assert_failure (name ^ ": error needle must be a string"))
      in
      expect_input_error ~name ~needles (fun () ->
          Pulse_schedule.schedule program calibration))
    (json_list "missing_calibration_cases" fixture)

let test_conflict_cases _ =
  let fixture = load_fixture () in
  let calibration = calibration_of_fixture fixture in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let program = Qcis.parse (json_string "text" case) in
      let needles =
        json_list "error_contains" case
        |> List.map (function
             | `String value -> value
             | _ -> assert_failure (name ^ ": error needle must be a string"))
      in
      expect_input_error ~name ~needles (fun () ->
          Pulse_schedule.schedule program calibration))
    (json_list "conflict_cases" fixture)

let test_invalid_syntax_cases _ =
  let fixture = load_fixture () in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let text = json_string "text" case in
      let needles =
        json_list "error_contains" case
        |> List.map (function
             | `String value -> value
             | _ -> assert_failure (name ^ ": error needle must be a string"))
      in
      expect_input_error ~name ~needles (fun () -> ignore (Qcis.parse text)))
    (json_list "invalid_syntax_cases" fixture)

let test_compile_lowers_reset_to_density _ =
  let fixture = load_fixture () in
  let calibration = calibration_of_fixture fixture in
  let program = Qcis.parse "LRU Q01\n" in
  let ir = Qcis_compile.compile_from_calibration calibration program in
  assert_bool "compiled LRU program emits an Evolve with Lindblad collapse"
    (List.exists
       (function
         | Ir.Evolve { collapse_operators; collapse_operands; _ } ->
             collapse_operators <> [] || collapse_operands <> []
         | _ -> false)
       ir.ops)

let suite =
  "p132 reset syntax"
  >::: [
         "provenance" >:: test_provenance;
         "valid syntax and roundtrip" >:: test_valid_syntax_and_roundtrip;
         "schedule cases" >:: test_schedule_cases;
         "missing calibration cases" >:: test_missing_calibration_cases;
         "conflict cases" >:: test_conflict_cases;
         "invalid syntax cases" >:: test_invalid_syntax_cases;
         "compile lowers reset to density" >:: test_compile_lowers_reset_to_density;
       ]

let () = run_test_tt_main suite
