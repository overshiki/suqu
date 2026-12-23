open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P133_SIDEBAND_MODEL_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p133_sideband_model.json"

let load_fixture () =
  let path = fixture_path () in
  try Yojson.Safe.from_file path
  with Yojson.Json_error message ->
    failwith (Printf.sprintf "cannot parse fixture %s: %s" path message)

let failf format = Printf.ksprintf failwith format

let json_field name (json : Yojson.Safe.t) : Yojson.Safe.t =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> failf "missing fixture field %S" name)
  | _ -> failf "fixture value is not an object (expected field %S)" name

let json_string name (json : Yojson.Safe.t) : string =
  match json_field name json with
  | `String value -> value
  | _ -> failf "fixture field %S is not a string" name

let json_bool name (json : Yojson.Safe.t) : bool =
  match json_field name json with
  | `Bool value -> value
  | _ -> failf "fixture field %S is not a boolean" name

let json_int name (json : Yojson.Safe.t) : int =
  match json_field name json with
  | `Int value -> value
  | _ -> failf "fixture field %S is not an integer" name

let float_of_json (json : Yojson.Safe.t) : float =
  match json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> failf "fixture value is not a number"

let json_float name json = float_of_json (json_field name json)

let json_list name json : Yojson.Safe.t list =
  match json_field name json with
  | `List values -> values
  | _ -> failf "fixture field %S is not a list" name

let float_array_of_json json : float array =
  match json with
  | `List values -> Array.of_list (List.map float_of_json values)
  | _ -> failf "fixture list expected for numeric array"

let matrix_of_json json : float array array =
  match json with
  | `List rows ->
      Array.of_list
        (List.map
           (fun row ->
             match row with
             | `List values -> Array.of_list (List.map float_of_json values)
             | _ -> failf "fixture matrix row is not a list")
           rows)
  | _ -> failf "fixture matrix is not a list"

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

let fixture_tolerance fixture =
  json_float "absolute" (json_field "tolerance" fixture)

let assert_close ~eps ~name expected actual =
  let tolerance = eps *. Float.max 1.0 (Float.max (Float.abs expected) (Float.abs actual)) in
  assert_bool
    (Printf.sprintf "%s: expected %.17g, got %.17g" name expected actual)
    (Float.abs (expected -. actual) <= tolerance)

let expect_input_error ~name ~needle thunk =
  match thunk () with
  | _ ->
      assert_failure
        (Printf.sprintf "%s: expected Input_error containing %S" name needle)
  | exception Frontend.Input_error message ->
      assert_bool
        (Printf.sprintf "%s: expected %S in %S" name needle message)
        (contains message needle)

let expect_matrix ~eps ~name expected (actual : Linalg.matrix) =
  let rows = Array.length expected in
  let cols = if rows = 0 then 0 else Array.length expected.(0) in
  assert_equal ~msg:(name ^ " row count") rows (Array.length actual);
  Array.iteri
    (fun row expected_row ->
      assert_equal ~msg:(name ^ " column count") cols (Array.length actual.(row));
      Array.iteri
        (fun col expected_value ->
          let entry = actual.(row).(col) in
          assert_close ~eps ~name:(Printf.sprintf "%s[%d,%d].re" name row col)
            expected_value entry.re;
          assert_close ~eps ~name:(Printf.sprintf "%s[%d,%d].im" name row col)
            0.0 entry.im)
        expected_row)
    expected

let qubit_of_fixture fixture =
  let calibration_json = json_field "calibration" fixture in
  let table = Calibration.Table.of_json ~num_modes:1 calibration_json in
  Calibration.Table.qubit table "Q01"

let update_resonator (qubit : Calibration.qubit) f =
  match qubit.resonator with
  | None -> failwith "fixture qubit has no resonator"
  | Some resonator -> { qubit with resonator = Some (f resonator) }

let update_lru (qubit : Calibration.qubit) f =
  match qubit.lru with
  | None -> failwith "fixture qubit has no lru"
  | Some sideband -> { qubit with lru = Some (f sideband) }

let update_rst (qubit : Calibration.qubit) f =
  match qubit.rst with
  | None -> failwith "fixture qubit has no rst"
  | Some rst -> { qubit with rst = Some (f rst) }

let mutate_qubit (qubit : Calibration.qubit) mutation =
  let set_resonator field value =
    update_resonator qubit (fun resonator -> field resonator value)
  in
  match mutation with
  | "resonator_none" -> { qubit with resonator = None }
  | "levels_1" -> set_resonator (fun r v -> { r with levels = v }) 1
  | "f01_zero" -> { qubit with f01_ghz = 0.0 }
  | "f01_nan" -> { qubit with f01_ghz = Float.nan }
  | "anharmonicity_inf" -> { qubit with anharmonicity_ghz = Float.infinity }
  | "resonator_frequency_zero" ->
      set_resonator (fun r v -> { r with frequency_ghz = v }) 0.0
  | "kappa_zero" -> set_resonator (fun r v -> { r with kappa_per_ns = v }) 0.0
  | "kappa_negative" ->
      set_resonator (fun r v -> { r with kappa_per_ns = v }) (-0.1)
  | "kappa_nan" -> set_resonator (fun r v -> { r with kappa_per_ns = v }) Float.nan
  | "coupling_zero" -> set_resonator (fun r v -> { r with coupling_ghz = v }) 0.0
  | "lru_none" -> { qubit with lru = None }
  | "rst_none" -> { qubit with rst = None }
  | "lru_duration_nonpositive" ->
      update_lru qubit (fun s -> { s with duration_ns = 0.0 })
  | "lru_padding_negative" ->
      update_lru qubit (fun s -> { s with padding_ns = -1.0 })
  | "lru_padding_too_large" ->
      update_lru qubit (fun s -> { s with padding_ns = s.duration_ns /. 2.0 })
  | "lru_frequency_zero" ->
      update_lru qubit (fun s -> { s with frequency_ghz = 0.0 })
  | "lru_coupling_zero" ->
      update_lru qubit (fun s -> { s with effective_coupling_ghz = 0.0 })
  | "lru_erf_rise_zero" ->
      update_lru qubit (fun s ->
          { s with shape = Calibration.Sideband.Erf_flat_top { rise_ns = 0.0 } })
  | "lru_erf_rise_too_large" ->
      update_lru qubit (fun s ->
          { s with shape = Calibration.Sideband.Erf_flat_top { rise_ns = 20.0 } })
  | "lru_erf_rise_nan" ->
      update_lru qubit (fun s ->
          { s with shape = Calibration.Sideband.Erf_flat_top { rise_ns = Float.nan } })
  | "lru_table_short" ->
      update_lru qubit (fun s ->
          { s with shape = Calibration.Sideband.Table [| (0.0, 0.0) |] })
  | "lru_table_unsorted" ->
      update_lru qubit (fun s ->
          {
            s with
            shape =
              Calibration.Sideband.Table
                [| (0.0, 0.0); (5.0, 1.0); (4.0, 0.0); (36.0, 0.0) |];
          })
  | "lru_table_nonfinite" ->
      update_lru qubit (fun s ->
          {
            s with
            shape =
              Calibration.Sideband.Table
                [| (0.0, 0.0); (5.0, Float.nan); (36.0, 0.0) |];
          })
  | "lru_table_start" ->
      update_lru qubit (fun s ->
          {
            s with
            shape =
              Calibration.Sideband.Table [| (1.0, 0.0); (18.0, 1.0); (36.0, 0.0) |];
          })
  | "lru_table_end" ->
      update_lru qubit (fun s ->
          {
            s with
            shape =
              Calibration.Sideband.Table [| (0.0, 0.0); (18.0, 1.0); (35.0, 0.0) |];
          })
  | "rst_f_lru_frequency_zero" ->
      update_rst qubit (fun rst ->
          { rst with f_lru = { rst.f_lru with frequency_ghz = 0.0 } })
  | "rst_e_rst_padding_too_large" ->
      update_rst qubit (fun rst ->
          {
            rst with
            e_rst = { rst.e_rst with padding_ns = rst.e_rst.duration_ns /. 2.0 };
          })
  | other -> failf "unknown fixture mutation %S" other

let test_provenance _ =
  let fixture = load_fixture () in
  let provenance = json_field "provenance" fixture in
  assert_equal (json_string "schema" fixture) "suqu.p133.sideband_model.v1";
  assert_bool "independent fixture" (not (json_bool "imports_pysuqu" provenance));
  assert_bool "independent fixture" (not (json_bool "imports_qutip" provenance));
  assert_bool "independent fixture"
    (not (json_bool "uses_engine_output_as_reference" provenance))

let test_model_matrices _ =
  let fixture = load_fixture () in
  let eps = fixture_tolerance fixture in
  let qubit = qubit_of_fixture fixture in
  let model = Qcis_sideband.create qubit in
  let expected = json_field "model" fixture in
  assert_equal ~msg:"levels" (json_int "levels" expected) model.levels;
  assert_equal ~msg:"dim" (json_int "dim" expected) model.dim;
  assert_equal ~msg:"qubit_name" "Q01" model.qubit_name;
  assert_equal ~msg:"f01" (qubit.f01_ghz) model.qubit_f01_ghz;
  assert_equal ~msg:"anh" qubit.anharmonicity_ghz model.anharmonicity_ghz;
  let resonator =
    match qubit.resonator with
    | Some value -> value
    | None -> failwith "fixture qubit missing resonator"
  in
  assert_equal ~msg:"resonator frequency" resonator.frequency_ghz
    model.resonator_frequency_ghz;
  assert_equal ~msg:"kappa" resonator.kappa_per_ns model.kappa_per_ns;
  assert_equal ~msg:"base coupling" resonator.coupling_ghz model.base_coupling_ghz;
  expect_matrix ~eps ~name:"free_hamiltonian"
    (matrix_of_json (json_field "free_hamiltonian" expected))
    model.free_hamiltonian;
  expect_matrix ~eps ~name:"static_hamiltonian"
    (matrix_of_json (json_field "static_hamiltonian" expected))
    model.static_hamiltonian;
  expect_matrix ~eps ~name:"exchange_f_lru"
    (matrix_of_json (json_field "exchange_f_lru" expected))
    model.f_lru_exchange;
  expect_matrix ~eps ~name:"exchange_e_rst"
    (matrix_of_json (json_field "exchange_e_rst" expected))
    model.e_rst_exchange;
  expect_matrix ~eps ~name:"collapse_operator"
    (matrix_of_json (json_field "collapse_operator" expected))
    model.collapse_operator;
  expect_matrix ~eps ~name:"exchange_operator F_lru"
    (matrix_of_json (json_field "exchange_f_lru" expected))
    (Qcis_sideband.exchange_operator model Qcis_sideband.F_lru);
  expect_matrix ~eps ~name:"exchange_operator E_rst"
    (matrix_of_json (json_field "exchange_e_rst" expected))
    (Qcis_sideband.exchange_operator model Qcis_sideband.E_rst);
  let lru =
    match qubit.lru with
    | Some value -> value
    | None -> failwith "fixture qubit missing lru"
  in
  expect_matrix ~eps ~name:"coupling_operator F_lru"
    (matrix_of_json (json_field "coupling_lru" expected))
    (Qcis_sideband.coupling_operator model ~kind:Qcis_sideband.F_lru lru);
  let rst =
    match qubit.rst with
    | Some value -> value
    | None -> failwith "fixture qubit missing rst"
  in
  expect_matrix ~eps ~name:"coupling_operator E_rst"
    (matrix_of_json (json_field "coupling_rst" expected))
    (Qcis_sideband.coupling_operator model ~kind:Qcis_sideband.E_rst rst.e_rst)

let test_pulses_and_samples _ =
  let fixture = load_fixture () in
  let eps = fixture_tolerance fixture in
  let qubit = qubit_of_fixture fixture in
  let model = Qcis_sideband.create qubit in
  let expected_pulses = json_field "pulses" fixture in
  let lru : Qcis_sideband.pulse = Qcis_sideband.lru_pulse model in
  assert_equal ~msg:"lru kind" Qcis_sideband.F_lru lru.kind;
  assert_equal ~msg:"lru start" 0.0 lru.start_ns;
  assert_close ~eps ~name:"lru active"
    (json_float "lru_active_duration_ns" expected_pulses)
    lru.active_duration_ns;
  assert_close ~eps ~name:"lru frequency" (json_float "lru_frequency_rad_per_ns" expected_pulses)
    lru.frequency_rad_per_ns;
  assert_close ~eps ~name:"lru coupling"
    (json_float "lru_coupling_rad_per_ns" expected_pulses)
    lru.effective_coupling_rad_per_ns;
  let rst_pulses = Qcis_sideband.rst_pulses model in
  let expected_rst = json_list "rst" expected_pulses in
  assert_equal ~msg:"rst pulse count" 2 (List.length rst_pulses);
  List.iteri
    (fun index (pulse : Qcis_sideband.pulse) ->
      let expected = List.nth expected_rst index in
      let expected_kind =
        match json_string "kind" expected with
        | "F_lru" -> Qcis_sideband.F_lru
        | "E_rst" -> Qcis_sideband.E_rst
        | other -> failf "unknown kind %S" other
      in
      assert_equal ~msg:"rst kind" expected_kind pulse.kind;
      assert_close ~eps ~name:(Printf.sprintf "rst start %d" index)
        (json_float "start_ns" expected) pulse.start_ns)
    rst_pulses;
  let e_rst : Qcis_sideband.pulse = List.nth rst_pulses 1 in
  assert_close ~eps ~name:"e_rst active"
    (json_float "e_rst_active_duration_ns" expected_pulses)
    e_rst.active_duration_ns;
  assert_close ~eps ~name:"e_rst frequency"
    (json_float "rst_e_rst_frequency_rad_per_ns" expected_pulses)
    e_rst.frequency_rad_per_ns;
  assert_close ~eps ~name:"e_rst coupling"
    (json_float "rst_e_rst_coupling_rad_per_ns" expected_pulses)
    e_rst.effective_coupling_rad_per_ns;
  let lru_times =
    float_array_of_json (json_field "lru_explicit_times" fixture)
  in
  let lru_samples = Qcis_sideband.sample_pulse lru lru_times in
  let expected_lru =
    float_array_of_json (json_field "lru_explicit_samples" fixture)
  in
  Array.iteri
    (fun index expected ->
      assert_close ~eps ~name:(Printf.sprintf "lru sample %d" index) expected
        lru_samples.(index))
    expected_lru;
  let table_times =
    float_array_of_json (json_field "table_explicit_times" fixture)
  in
  let table_samples = Qcis_sideband.sample_pulse e_rst table_times in
  let expected_table =
    float_array_of_json (json_field "table_explicit_samples" fixture)
  in
  Array.iteri
    (fun index expected ->
      assert_close ~eps ~name:(Printf.sprintf "table sample %d" index) expected
        table_samples.(index))
    expected_table

let check_sequence ~fixture ~eps ~name model pulses =
  let dt = json_float (name ^ "_sequence_sample_dt") fixture in
  let sequence = json_field (name ^ "_sequence") fixture in
  let time_points, samples = Qcis_sideband.sample_pulses ~sample_dt:dt pulses in
  let expected_times =
    float_array_of_json (json_field "time_points" sequence)
  in
  assert_equal ~msg:(name ^ " time point count") (Array.length expected_times)
    (Array.length time_points);
  Array.iteri
    (fun index expected ->
      assert_close ~eps ~name:(Printf.sprintf "%s time %d" name index) expected
        time_points.(index))
    expected_times;
  let expected_rows = json_list "samples" sequence in
  assert_equal ~msg:(name ^ " sample row count") (List.length expected_rows)
    (Array.length samples);
  List.iteri
    (fun row_index row_json ->
      let expected = float_array_of_json row_json in
      let row = samples.(row_index) in
      assert_equal ~msg:(name ^ " row length") (Array.length expected)
        (Array.length row);
      Array.iteri
        (fun index expected_value ->
          assert_close ~eps
            ~name:(Printf.sprintf "%s sample %d,%d" name row_index index)
            expected_value row.(index))
        expected)
    expected_rows;
  ignore model

let test_sequences _ =
  let fixture = load_fixture () in
  let eps = fixture_tolerance fixture in
  let qubit = qubit_of_fixture fixture in
  let model = Qcis_sideband.create qubit in
  check_sequence ~fixture ~eps ~name:"lru" model
    [ Qcis_sideband.lru_pulse model ];
  check_sequence ~fixture ~eps ~name:"rst" model
    (Qcis_sideband.rst_pulses model)

let test_invalid_calibration_mutations _ =
  let fixture = load_fixture () in
  let qubit = qubit_of_fixture fixture in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let mutation = json_string "mutation" case in
      let needle = json_string "error_contains" case in
      let mutated = mutate_qubit qubit mutation in
      expect_input_error ~name ~needle (fun () ->
          let model = Qcis_sideband.create mutated in
          ignore (Qcis_sideband.lru_pulse model);
          ignore (Qcis_sideband.rst_pulses model)))
    (json_list "invalid_cases" fixture)

let test_direct_validation _ =
  let fixture = load_fixture () in
  let qubit = qubit_of_fixture fixture in
  let model = Qcis_sideband.create qubit in
  let lru : Qcis_sideband.pulse = Qcis_sideband.lru_pulse model in
  let sideband =
    match qubit.lru with
    | Some value -> value
    | None -> failwith "fixture qubit missing lru"
  in
  expect_input_error ~name:"negative start"
    ~needle:"sideband pulse start_ns must be a non-negative finite"
    (fun () ->
      ignore
        (Qcis_sideband.pulse_of_sideband ~kind:Qcis_sideband.F_lru
           ~start_ns:(-1.0) sideband));
  expect_input_error ~name:"sample outside window"
    ~needle:"outside pulse window"
    (fun () -> ignore (Qcis_sideband.sample_pulse lru [| -1.0 |]));
  expect_input_error ~name:"sample nonfinite"
    ~needle:"sideband sample time must be finite"
    (fun () -> ignore (Qcis_sideband.sample_pulse lru [| Float.nan |]));
  expect_input_error ~name:"bad sample_dt"
    ~needle:"sideband sample_dt must be a positive finite"
    (fun () -> ignore (Qcis_sideband.sample_pulses ~sample_dt:0.0 [ lru ]));
  expect_input_error ~name:"empty sequence"
    ~needle:"at least one pulse"
    (fun () -> ignore (Qcis_sideband.sample_pulses []));
  let overlapping =
    Qcis_sideband.pulse_of_sideband ~kind:Qcis_sideband.F_lru
      ~start_ns:(lru.duration_ns -. 1.0) sideband
  in
  expect_input_error ~name:"overlap" ~needle:"sideband pulses overlap"
    (fun () -> ignore (Qcis_sideband.sample_pulses [ lru; overlapping ]));
  let gapped =
    Qcis_sideband.pulse_of_sideband ~kind:Qcis_sideband.F_lru
      ~start_ns:(lru.duration_ns +. 1.0) sideband
  in
  expect_input_error ~name:"gap" ~needle:"must be sequential without gaps"
    (fun () -> ignore (Qcis_sideband.sample_pulses [ lru; gapped ]));
  let not_first =
    Qcis_sideband.pulse_of_sideband ~kind:Qcis_sideband.F_lru ~start_ns:1.0
      sideband
  in
  expect_input_error ~name:"not starting at zero"
    ~needle:"sideband pulse sequence must start at 0 ns"
    (fun () -> ignore (Qcis_sideband.sample_pulses [ not_first ]));
  let invalid_direct =
    { sideband with padding_ns = sideband.duration_ns }
  in
  expect_input_error ~name:"direct invalid sideband"
    ~needle:"active window duration_ns - 2*padding_ns must be positive"
    (fun () -> ignore (Qcis_sideband.validate_sideband invalid_direct))

let suite =
  "p133 sideband model"
  >::: [
         "provenance" >:: test_provenance;
         "model matrices" >:: test_model_matrices;
         "pulses and samples" >:: test_pulses_and_samples;
         "sequences" >:: test_sequences;
         "invalid calibration mutations" >:: test_invalid_calibration_mutations;
         "direct validation" >:: test_direct_validation;
       ]

let () = run_test_tt_main suite
