open OUnit2
open Suqu

let fixture_path () =
  try Sys.getenv "SUQU_P96_QCIS_FIXTURE"
  with Not_found -> failwith "SUQU_P96_QCIS_FIXTURE is not set"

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

let json_list = function `List values -> values | _ -> assert_failure "expected a JSON list"

let json_float_list json =
  List.map json_float (json_list json)

let json_string_list json =
  List.map (function `String value -> value | _ -> assert_failure "expected string") (json_list json)

let float_list_printer values =
  "[" ^ String.concat "; " (List.map (Printf.sprintf "%.12g") values) ^ "]"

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
    (contains_substring ~needle:(String.lowercase_ascii needle) (String.lowercase_ascii message))

let stored_labels program =
  List.filter_map
    (function Ir.StoreResult { label; _ } -> Some label | _ -> None)
    program.Ir.ops

let has_op predicate program = List.exists predicate program.Ir.ops

let parse_model fixture model_name =
  let model_json = json_field model_name (json_field "models" fixture) in
  let circuit_json = json_field "circuit" model_json in
  let spec = Frontend.parse_circuit_spec circuit_json in
  let num_modes = List.length spec.Ast.trunc_ener_level in
  let calibration : Calibration.Table.t =
    Calibration.Table.of_json ~num_modes (json_field "calibration" model_json)
  in
  (spec, calibration)

let compile_case fixture model_cache case =
  let model_name = json_string "model" case in
  let spec, calibration =
    match Hashtbl.find_opt model_cache model_name with
    | Some cached -> cached
    | None ->
        let parsed = parse_model fixture model_name in
        Hashtbl.add model_cache model_name parsed;
        parsed
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let program = Qcis.parse (json_string "program" case) in
  let frame =
    match List.assoc_opt "frame" (match case with `Assoc fields -> fields | _ -> []) with
    | Some (`String value) -> Calibration.frame_of_string value
    | _ -> (calibration : Calibration.Table.t).frame
  in
  let compiled = Qcis_compile.compile ~frame model calibration program in
  ignore (Ir.validate_program compiled);
  compiled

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
  let tolerance = json_field "tolerance" fixture in
  assert_bool "tolerance absolute positive" (json_float (json_field "absolute" tolerance) > 0.0);
  assert_bool "tolerance relative positive" (json_float (json_field "relative" tolerance) > 0.0)

let test_cases_compile_and_structure _ =
  let fixture = load_fixture () in
  let model_cache = Hashtbl.create 4 in
  let cases = json_list (json_field "cases" fixture) in
  assert_bool "fixture has cases" (List.length cases >= 8);
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let compiled = compile_case fixture model_cache case in
      let labels = stored_labels compiled in
      let expected = json_field "expected" case in
      let measurements =
        match json_field "measurements" expected with
        | `Assoc fields -> fields
        | _ -> assert_failure (name ^ ": measurements must be an object")
      in
      List.iter
        (fun (label, _) ->
          assert_bool
            (Printf.sprintf "%s: missing store_result label %s" name label)
            (List.mem label labels))
        measurements;
      assert_bool (name ^ ": missing Evolve") (has_op (function Ir.Evolve _ -> true | _ -> false) compiled);
      let model_name = json_string "model" case in
      let frame = json_string "frame" case in
      if frame = "rotating" && model_name = "single" then
        assert_bool (name ^ ": single rotating must use Band")
          (has_op (function Ir.Band _ -> true | _ -> false) compiled);
      if frame = "lab" then
        assert_bool (name ^ ": lab frame must not use Band")
          (not (has_op (function Ir.Band _ -> true | _ -> false) compiled));
      if model_name = "coupled" then
        assert_bool (name ^ ": coupled compile must use KroneckerProduct")
          (has_op (function Ir.KroneckerProduct _ -> true | _ -> false) compiled))
    cases

let timing_from_json entry =
  let program = Qcis.parse (json_string "program" entry) in
  let calibration =
    let fixture = load_fixture () in
    let model_json = json_field "single" (json_field "models" fixture) in
    Calibration.Table.of_json ~num_modes:1 (json_field "calibration" model_json)
  in
  let virtual_z_ops =
    List.map
      (fun op ->
        {
          Pulse_schedule.at_instruction_index = int_of_float (json_float (json_field "at_instruction_index" op));
          qubit = json_string "qubit" op;
          radians = json_float (json_field "radians" op);
        })
      (json_list (json_field "virtual_z_ops" entry))
  in
  (program, calibration, virtual_z_ops)

let test_timing_and_virtual_z _ =
  let fixture = load_fixture () in
  let timing = json_field "timing" fixture in
  List.iter
    (fun name ->
      let entry = json_field name timing in
      let program, calibration, virtual_z_ops = timing_from_json entry in
      let schedule = Pulse_schedule.schedule ~virtual_z_ops program calibration in
      assert_bool (name ^ ": total duration")
        (Float.abs
           (schedule.total_duration_ns
           -. json_float (json_field "total_duration_ns" entry))
        <= 1e-9);
      assert_equal
        ~msg:(name ^ ": block durations")
        ~printer:float_list_printer
        (json_float_list (json_field "block_durations_ns" entry))
        (List.map (fun (block : Pulse_schedule.block) -> block.duration_ns) schedule.blocks);
      assert_equal
        ~msg:(name ^ ": block starts")
        ~printer:float_list_printer
        (json_float_list (json_field "block_starts_ns" entry))
        (List.map (fun (block : Pulse_schedule.block) -> block.start_ns) schedule.blocks);
      assert_equal
        ~msg:(name ^ ": measurement qubits")
        (json_string_list (json_field "measurement_qubits" entry))
        schedule.measurements;
      begin
        match json_field "virtual_z" entry with
        | `Assoc fields ->
          List.iter
            (fun (qubit, value) ->
              assert_bool (name ^ ": virtual_z on " ^ qubit)
                (Float.abs
                   (Pulse_schedule.virtual_z_of schedule qubit -. json_float value)
                <= 1e-9))
            fields
        | _ -> assert_failure (name ^ ": virtual_z must be an object")
      end;
      begin
        match json_field_opt "expected_gate_phases" entry with
        | None | Some `Null -> ()
        | Some (`Assoc fields) ->
            let first = json_float (json_field "first" (`Assoc fields)) in
            let second = json_float (json_field "second" (`Assoc fields)) in
            let phases =
              List.filter_map
                (fun (event : Pulse_schedule.event) ->
                  match (event.kind, event.drive_phase_rad) with
                  | Pulse_schedule.Gate _, Some phase -> Some phase
                  | _ -> None)
                schedule.events
            in
            assert_equal ~msg:(name ^ ": gate event count") ~printer:string_of_int 2 (List.length phases);
            assert_bool (name ^ ": first gate phase")
              (Float.abs (List.nth phases 0 -. first) <= 1e-9);
            assert_bool (name ^ ": second gate phase")
              (Float.abs (List.nth phases 1 -. second) <= 1e-9)
        | Some _ -> assert_failure (name ^ ": expected_gate_phases must be an object or null")
      end)
    [ "barrier_zero"; "idle_block"; "idle_split"; "virtual_z" ]

let test_truncation_compiles_and_converges _ =
  let fixture = load_fixture () in
  let entries = json_list (json_field "truncation" fixture) in
  assert_bool "truncation entries" (List.length entries >= 2);
  let p0_values =
    List.map
      (fun entry ->
        let nlevel = int_of_float (json_float (json_field "nlevel" entry)) in
        let model_json = json_field "single" (json_field "models" fixture) in
        let circuit =
          match json_field "circuit" model_json with
          | `Assoc fields -> `Assoc (("trunc_ener_level", `List [ `Int nlevel ]) :: List.remove_assoc "trunc_ener_level" fields)
          | _ -> assert_failure "circuit must be an object"
        in
        let spec = Frontend.parse_circuit_spec circuit in
        let calibration =
          Calibration.Table.of_json ~num_modes:1 (json_field "calibration" model_json)
        in
        let model = Hamiltonian.of_circuit_spec spec in
        let program = Qcis.parse (json_string "program" entry) in
        let frame = Calibration.frame_of_string (json_string "frame" entry) in
        let compiled = Qcis_compile.compile ~frame model calibration program in
        ignore (Ir.validate_program compiled);
        let labels = stored_labels compiled in
        assert_bool "truncation measurement 0 label" (List.mem "measurement_Q01_0" labels);
        assert_bool "truncation measurement 1 label" (List.mem "measurement_Q01_1" labels);
        let expected = json_field "expected" entry in
        let measurements =
          match json_field "measurements" expected with
          | `Assoc fields -> fields
          | _ -> assert_failure "truncation measurements"
        in
        let p0 =
          match List.assoc_opt "measurement_Q01_0" measurements with
          | Some value -> json_float value
          | None -> assert_failure "truncation missing measurement_Q01_0"
        in
        p0)
      entries
  in
  let first = List.hd p0_values in
  let last = List.nth p0_values (List.length p0_values - 1) in
  let consecutive_gap =
    let rec loop best = function
      | [] | [ _ ] -> best
      | left :: ((right :: _) as rest) ->
          loop (Float.max best (Float.abs (right -. left))) rest
    in
    loop 0.0 p0_values
  in
  assert_bool "truncation reference converged"
    (consecutive_gap <= Float.abs (first -. last) +. 1e-12)

let clone_json json = Yojson.Safe.from_string (Yojson.Safe.to_string json)

let drop_couplers calibration =
  match calibration with
  | `Assoc fields -> `Assoc (List.remove_assoc "couplers" fields)
  | _ -> assert_failure "calibration must be an object"

let set_frame frame calibration =
  match calibration with
  | `Assoc fields ->
      `Assoc
        (("frame", `String frame)
        :: List.remove_assoc "frame" fields)
  | _ -> assert_failure "calibration must be an object"

let test_rejections _ =
  let fixture = load_fixture () in
  let models = json_field "models" fixture in
  let calibration_for model_name =
    let model_json = json_field model_name models in
    let spec = Frontend.parse_circuit_spec (json_field "circuit" model_json) in
    (spec, model_json, List.length spec.Ast.trunc_ener_level)
  in
  List.iter
    (fun rejection ->
      let model_name = json_string "model" rejection in
      let spec, model_json, num_modes = calibration_for model_name in
      let calibration_json = clone_json (json_field "calibration" model_json) in
      let calibration_json =
        match List.assoc_opt "calibration_mutation" (match rejection with `Assoc fields -> fields | _ -> []) with
        | Some (`String "drop_coupler") -> drop_couplers calibration_json
        | _ -> calibration_json
      in
      let needle = json_string "error_contains" rejection in
      let frame_override =
        match List.assoc_opt "frame" (match rejection with `Assoc fields -> fields | _ -> []) with
        | Some (`String value) -> Some value
        | _ -> None
      in
      let calibration_json =
        match frame_override with
        | Some frame -> set_frame frame calibration_json
        | None -> calibration_json
      in
      let omit_circuit =
        match List.assoc_opt "omit_circuit" (match rejection with `Assoc fields -> fields | _ -> []) with
        | Some (`Bool value) -> value
        | _ -> false
      in
      let program_text = json_string "program" rejection in
      if frame_override <> None then
        expect_input_error ~needle (fun () ->
            Calibration.Table.of_json ~num_modes calibration_json)
      else if omit_circuit then
        expect_input_error ~needle (fun () ->
            let calibration = Calibration.Table.of_json ~num_modes calibration_json in
            let program = Qcis.parse program_text in
            Qcis_compile.compile_from_calibration calibration program)
      else
        expect_input_error ~needle (fun () ->
            let calibration = Calibration.Table.of_json ~num_modes calibration_json in
            let program = Qcis.parse program_text in
            let model = Hamiltonian.of_circuit_spec spec in
            Qcis_compile.compile model calibration program))
    (json_list (json_field "rejections" fixture))

let suite =
  "p96 qcis fixtures"
  >::: [
         "provenance" >:: test_provenance;
         "cases_compile_and_structure" >:: test_cases_compile_and_structure;
         "timing_and_virtual_z" >:: test_timing_and_virtual_z;
         "truncation_compiles_and_converges" >:: test_truncation_compiles_and_converges;
         "rejections" >:: test_rejections;
       ]

let () = run_test_tt_main suite
