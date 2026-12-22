open OUnit2
open Suqu

let fixture_path () =
  try Sys.getenv "SUQU_P125_CNOT_FIXTURE"
  with Not_found -> failwith "SUQU_P125_CNOT_FIXTURE is not set"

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
  | _ -> assert_failure "expected JSON number"

let json_list = function
  | `List values -> values
  | _ -> assert_failure "expected JSON list"

let complex_of_json = function
  | `Assoc fields ->
      let re =
        match List.assoc_opt "re" fields with
        | Some value -> json_float value
        | None -> 0.0
      in
      let im =
        match List.assoc_opt "im" fields with
        | Some value -> json_float value
        | None -> 0.0
      in
      { Linalg.re; im }
  | _ -> assert_failure "expected complex object"

let matrix_of_json json =
  let rows =
    json_list json
    |> List.map (fun row -> json_list row |> List.map complex_of_json)
  in
  Linalg.matrix_of_rows rows

let contains_substring ~needle haystack =
  let needle = String.lowercase_ascii needle in
  let haystack = String.lowercase_ascii haystack in
  let n = String.length needle in
  let h = String.length haystack in
  let rec loop i =
    if i + n > h then false
    else if String.sub haystack i n = needle then true
    else loop (i + 1)
  in
  n = 0 || loop 0

let expect_input_error ~needle action =
  let message =
    try
      ignore (action ());
      assert_failure (Printf.sprintf "expected error containing %S" needle)
    with
    | Frontend.Input_error message -> message
    | Invalid_argument message -> message
  in
  assert_bool
    (Printf.sprintf "expected %S in %S" needle message)
    (contains_substring ~needle message)

let calibration_with_phases fixture phases =
  let template = json_field "calibration_template" fixture in
  let calibration =
    match template with
    | `Assoc fields ->
        let couplers =
          match json_field "couplers" template with
          | `Assoc coupler_fields ->
              let coupler =
                match List.assoc_opt "G0102" coupler_fields with
                | Some (`Assoc coupler) ->
                    `Assoc
                      (("qubit_phases_rad", `List (List.map (fun x -> `Float x) phases))
                      :: List.remove_assoc "qubit_phases_rad" coupler)
                | _ -> assert_failure "missing coupler G0102"
              in
              `Assoc (("G0102", coupler) :: List.remove_assoc "G0102" coupler_fields)
          | _ -> assert_failure "couplers must be an object"
        in
        `Assoc (("couplers", couplers) :: List.remove_assoc "couplers" fields)
    | _ -> assert_failure "calibration_template must be an object"
  in
  Calibration.Table.of_json ~num_modes:2 calibration

let pulse_angle = function
  | Qcis.Gate.X | Qcis.Gate.Y | Qcis.Gate.XY _ -> Float.pi
  | Qcis.Gate.X2P | Qcis.Gate.X2M | Qcis.Gate.Y2P | Qcis.Gate.Y2M | Qcis.Gate.XY2P _ | Qcis.Gate.XY2M _ ->
      Float.pi /. 2.0

let physical_pulse_matrix angle phase =
  let c = Linalg.complex in
  let cos_half = Float.cos (angle /. 2.0) in
  let sin_half = Float.sin (angle /. 2.0) in
  let axis =
    Linalg.matrix_add
      (Linalg.matrix_scale
         (c (Float.sin phase) 0.0)
         Linalg.pauli_x)
      (Linalg.matrix_scale
         (c (Float.cos phase) 0.0)
         Linalg.pauli_y)
  in
  Linalg.matrix_add
    (Linalg.matrix_scale (c cos_half 0.0) (Linalg.matrix_identity 2))
    (Linalg.matrix_scale (c 0.0 sin_half) axis)

let cz_matrix =
  Linalg.matrix_of_rows
    [
      [ Linalg.complex_one; Linalg.complex_zero; Linalg.complex_zero; Linalg.complex_zero ];
      [ Linalg.complex_zero; Linalg.complex_one; Linalg.complex_zero; Linalg.complex_zero ];
      [ Linalg.complex_zero; Linalg.complex_zero; Linalg.complex_one; Linalg.complex_zero ];
      [ Linalg.complex_zero; Linalg.complex_zero; Linalg.complex_zero; Linalg.complex (-1.0) 0.0 ];
    ]

let block_matrix (block : Pulse_schedule.block) =
  List.fold_left
    (fun acc (event : Pulse_schedule.event) ->
      match event.channel, event.kind with
      | Pulse_schedule.Coupler _, Pulse_schedule.Flux ->
          Linalg.matrix_mul cz_matrix acc
      | Pulse_schedule.Qubit qubit, Pulse_schedule.Gate gate ->
          let phase =
            match event.drive_phase_rad with Some p -> p | None -> assert_failure "missing phase"
          in
          let local = physical_pulse_matrix (pulse_angle gate) phase in
          let factor =
            if qubit = "Q01" then Linalg.matrix_kron local (Linalg.matrix_identity 2)
            else if qubit = "Q02" then
              Linalg.matrix_kron (Linalg.matrix_identity 2) local
            else assert_failure ("unexpected qubit " ^ qubit)
          in
          Linalg.matrix_mul factor acc
      | _, _ -> acc)
    (Linalg.matrix_identity 4)
    block.events

let test_cases _ =
  let fixture = load_fixture () in
  let spec = Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture) in
  let model = Hamiltonian.of_circuit_spec spec in
  let tolerance = json_float (json_field "tolerance" fixture) in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let program = Qcis.parse (json_string "program" case) in
      let phases =
        match json_list (json_field "phases" case) with
        | [ a; b ] -> (json_float a, json_float b)
        | _ -> assert_failure "phases must have two entries"
      in
      let calibration = calibration_with_phases fixture [ fst phases; snd phases ] in
      let cnot_count =
        List.length
          (List.filter
             (function Qcis.Cnot _ -> true | _ -> false)
             program.instructions)
      in
      assert_equal ~msg:(name ^ " has one CNOT") 1 cnot_count;
      let expanded, map =
        Qcis_synth.expand_program calibration program
      in
      assert_equal ~msg:(name ^ " final boundary") (List.length expanded.instructions)
        map.(Array.length map - 1);
      assert_bool (name ^ " no CNOT left in expanded program")
        (List.for_all
           (function Qcis.Cnot _ -> false | _ -> true)
           expanded.instructions);
      assert_bool (name ^ " no Rotation left in expanded program")
        (List.for_all
           (function Qcis.Rotation _ -> false | _ -> true)
           expanded.instructions);
      let residual = Qcis_compile.residual_virtual_z_ops calibration expanded in
      let schedule =
        Pulse_schedule.schedule ~virtual_z_ops:residual expanded calibration
      in
      List.iter
        (fun (event : Pulse_schedule.event) ->
          match event.kind with
          | Pulse_schedule.Gate _ -> (
              match event.virtual_z_rad with
              | Some value ->
                  assert_bool
                    (Printf.sprintf "%s: gate virtual-Z %g should cancel" name value)
                    (Float.abs value <= 1e-12)
              | None -> assert_failure (name ^ ": gate without virtual_z_rad"))
          | _ -> ())
        schedule.events;
      List.iter
        (fun (qubit, _) ->
          assert_bool
            (Printf.sprintf "%s: residual virtual-Z on %s should be zero" name qubit)
            (Float.abs (Pulse_schedule.virtual_z_of schedule qubit) <= 1e-12))
        schedule.virtual_z;
      let matrix =
        List.fold_left
          (fun acc block ->
            Linalg.matrix_mul (block_matrix block) acc)
          (Linalg.matrix_identity 4)
          schedule.blocks
      in
      let expected = matrix_of_json (json_field "expected_matrix" case) in
      assert_bool
        (Printf.sprintf "%s: compiled unitary differs from expected CNOT" name)
        (Linalg.matrix_equal_up_to_global_phase ~tolerance expected matrix);
      ignore (Qcis_compile.compile model calibration program))
    (json_list (json_field "cases" fixture))

let test_invalid _ =
  let fixture = load_fixture () in
  let spec = Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture) in
  let model = Hamiltonian.of_circuit_spec spec in
  let calibration = calibration_with_phases fixture [ 0.0; 0.0 ] in
  List.iter
    (fun json ->
      match json with
      | `String text ->
          expect_input_error ~needle:"line"
            (fun () -> Qcis.parse text)
      | _ -> assert_failure "invalid program must be string")
    (json_list (json_field "invalid_programs" fixture));
  expect_input_error ~needle:"coupler"
    (fun () ->
      let program = Qcis.parse "CNOT Q99 Q01\n" in
      Qcis_compile.compile model calibration program);
  let ambiguous =
    match json_field "ambiguous_calibration" fixture with
    | json -> Calibration.Table.of_json ~num_modes:2 json
  in
  expect_input_error ~needle:"multiple"
    (fun () ->
      let program = Qcis.parse "CNOT Q01 Q02\n" in
      Qcis_compile.compile model ambiguous program);
  let missing =
    match json_field "missing_calibration" fixture with
    | json -> Calibration.Table.of_json ~num_modes:2 json
  in
  expect_input_error ~needle:"no calibrated coupler"
    (fun () ->
      let program = Qcis.parse "CNOT Q01 Q02\n" in
      Qcis_compile.compile model missing program)

let test_roundtrip_and_compile _ =
  let fixture = load_fixture () in
  let calibration = calibration_with_phases fixture [ 0.4; -0.25 ] in
  let spec = Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture) in
  let model = Hamiltonian.of_circuit_spec spec in
  let program = Qcis.parse "CNOT Q01 Q02\n" in
  let compilation = Qcis.to_compilation_program program in
  let decoded = Qcis.of_compilation_program compilation in
  assert_equal ~msg:"CNOT roundtrip"
    (List.length program.instructions)
    (List.length decoded.instructions);
  expect_input_error ~needle:"line"
    (fun () -> Qcis.parse "CNOT Q01 Q02\nM Q02\nCNOT Q01 Q02\n");
  ignore (Qcis_compile.compile model calibration program)

let suite =
  "p125"
  >::: [
         "cases" >:: test_cases;
         "invalid" >:: test_invalid;
         "roundtrip" >:: test_roundtrip_and_compile;
       ]

let () = run_test_tt_main suite
