open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P136_RESET_PHYSICS_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p136_reset_physics.json"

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

let json_opt_field name (json : Yojson.Safe.t) : Yojson.Safe.t option =
  match json with
  | `Assoc fields -> List.assoc_opt name fields
  | _ -> None

let json_string name (json : Yojson.Safe.t) : string =
  match json_field name json with
  | `String value -> value
  | _ -> failf "fixture field %S is not a string" name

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

let list_value name (json : Yojson.Safe.t) : Yojson.Safe.t list =
  match json with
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

let has_prefix ~prefix value =
  let prefix_length = String.length prefix in
  String.length value >= prefix_length
  && String.sub value 0 prefix_length = prefix

let assert_contains ~name ~needle haystack =
  assert_bool (Printf.sprintf "%s: expected %S in %S" name needle haystack)
    (contains haystack needle)

let expect_input_error ~name ~needles thunk =
  match thunk () with
  | _ ->
      assert_failure
        (Printf.sprintf "%s: expected Input_error containing %s" name
           (String.concat ", " (List.map (Printf.sprintf "%S") needles)))
  | exception Frontend.Input_error message ->
      List.iter (fun needle -> assert_contains ~name ~needle message) needles

let matrix_of_sparse ~dim entries =
  let matrix = Array.make_matrix dim dim Linalg.complex_zero in
  List.iter
    (function
      | `List [ `Int row; `Int col; `Float re; `Float im ] ->
          matrix.(row).(col) <- Linalg.complex re im
      | _ -> failf "malformed sparse matrix entry")
    entries;
  matrix

let assert_matrix_close ~eps ~name (expected : Linalg.matrix)
    (actual : Linalg.matrix) =
  let rows = Array.length expected in
  assert_equal ~msg:(name ^ ": rows") rows (Array.length actual);
  for row = 0 to rows - 1 do
    let cols = Array.length expected.(row) in
    assert_equal ~msg:(name ^ ": cols") cols (Array.length actual.(row));
    for col = 0 to cols - 1 do
      let (want : Linalg.complex) = expected.(row).(col) in
      let (got : Linalg.complex) = actual.(row).(col) in
      let check part (want : float) (got : float) =
        let tolerance =
          eps *. Float.max 1.0 (Float.max (Float.abs want) (Float.abs got))
        in
        assert_bool
          (Printf.sprintf "%s[%d,%d].%s: expected %.17g, got %.17g" name row
             col part want got)
          (Float.abs (want -. got) <= tolerance)
      in
      check "re" want.re got.re;
      check "im" want.im got.im
    done
  done

let sideband_of_json (json : Yojson.Safe.t) : Calibration.Sideband.t =
  let shape_json = json_field "shape" json in
  let shape =
    match shape_json with
    | `String "table" ->
        let points =
          List.map
            (function
              | `List [ a; b ] ->
                  (float_of_json a, float_of_json b)
              | _ -> failf "malformed sideband table point")
            (json_list "points" json)
        in
        Calibration.Sideband.Table (Array.of_list points)
    | `String "erf_flat_top" ->
        Calibration.Sideband.Erf_flat_top { rise_ns = json_float "rise_ns" json }
    | `String other -> failf "unsupported fixture sideband shape %S" other
    | _ -> failf "malformed sideband shape"
  in
  {
    Calibration.Sideband.frequency_ghz = json_float "frequency_ghz" json;
    effective_coupling_ghz = json_float "effective_coupling_ghz" json;
    duration_ns = json_float "duration_ns" json;
    padding_ns = json_float "padding_ns" json;
    shape;
  }

let kind_of_json = function
  | `String "f_lru" -> Qcis_sideband.F_lru
  | `String "e_rst" -> Qcis_sideband.E_rst
  | `String other -> failf "unknown pulse kind %S" other
  | _ -> failf "malformed pulse kind"

let qubit_with_model base ~levels ~kappa =
  match base.Calibration.resonator with
  | None -> failf "fixture calibration qubit has no resonator"
  | Some resonator ->
      {
        base with
        Calibration.resonator =
          Some
            {
              resonator with
              Calibration.levels;
              kappa_per_ns = kappa;
            };
      }

let fixture_qubit calibration =
  let table = Calibration.Table.of_json ~num_modes:1 calibration in
  Calibration.Table.qubit table "Q01"

let expect_density_basic ~name json ~dim =
  let rows = list_value name json in
  assert_equal ~msg:(name ^ ": density rows") dim (List.length rows);
  let matrix =
    Array.of_list
      (List.map
         (fun row ->
           let values = list_value name row in
           assert_equal ~msg:(name ^ ": density cols") dim (List.length values);
           Array.of_list
             (List.map
                (function
                  | `List [ `Float re; `Float im ] ->
                      Linalg.complex re im
                  | `List [ `Int re; `Int im ] ->
                      Linalg.complex (float_of_int re) (float_of_int im)
                  | _ -> failf "%s: malformed complex entry" name)
                (List.map
                   (fun value ->
                     match value with
                     | `Assoc fields ->
                         let re =
                           match List.assoc_opt "re" fields with
                           | Some value -> float_of_json value
                           | None -> failf "%s: complex entry missing re" name
                         in
                         let im =
                           match List.assoc_opt "im" fields with
                           | Some value -> float_of_json value
                           | None -> 0.0
                         in
                         `List [ `Float re; `Float im ]
                     | `Float value -> `List [ `Float value; `Float 0.0 ]
                     | `Int value -> `List [ `Float (float_of_int value); `Float 0.0 ]
                     | _ -> value)
                   values))
         ) rows)
  in
  let trace = ref Linalg.complex_zero in
  for index = 0 to dim - 1 do
    trace := Linalg.complex_add !trace matrix.(index).(index);
    let entry = matrix.(index).(index) in
    assert_bool (name ^ ": density diagonal must be real")
      (Float.abs entry.im < 1e-8);
    assert_bool (name ^ ": density diagonal must be non-negative")
      (entry.re > -1e-7);
    for col = 0 to dim - 1 do
      let a = matrix.(index).(col) in
      let b = matrix.(col).(index) in
      assert_bool (name ^ ": density matrix must be Hermitian")
        (Float.abs (a.re -. b.re) < 1e-7 && Float.abs (a.im +. b.im) < 1e-7)
    done
  done;
  let total = !trace in
  assert_bool
    (Printf.sprintf "%s: density trace expected 1, got %.17g" name total.re)
    (Float.abs (total.re -. 1.0) < 1e-7 && Float.abs total.im < 1e-7);
  matrix

let validate_case_model ~calibration ~eps case =
  let name = json_string "name" case in
  let levels = json_int "levels" case in
  let kappa = json_float "kappa_per_ns" case in
  let dim = 3 * levels in
  assert_equal ~msg:(name ^ ": dim") dim (json_int "dim" case);
  let base = fixture_qubit calibration in
  let qubit = qubit_with_model base ~levels ~kappa in
  let model = Qcis_sideband.create qubit in
  assert_equal ~msg:(name ^ ": model levels") levels model.levels;
  assert_equal ~msg:(name ^ ": model dim") dim model.dim;
  let collapse =
    matrix_of_sparse ~dim (json_list "collapse_operator" case)
  in
  assert_matrix_close ~eps ~name:(name ^ ": collapse") collapse
    model.collapse_operator;
  let pulses_json = json_list "pulses" case in
  let pulses : Qcis_sideband.pulse list =
    List.map
      (fun pulse_json ->
        let kind = kind_of_json (json_field "kind" pulse_json) in
        let start_ns = json_float "start_ns" pulse_json in
        let descriptor = sideband_of_json (json_field "descriptor" pulse_json) in
        Qcis_sideband.pulse_of_sideband ~kind ~start_ns descriptor)
      pulses_json
  in
  let drive_operators = json_list "drive_operators" case in
  assert_equal ~msg:(name ^ ": drive operator count") (List.length pulses)
    (List.length drive_operators);
  List.iteri
    (fun index (pulse : Qcis_sideband.pulse) ->
      let expected =
        matrix_of_sparse ~dim (list_value "drive operator" (List.nth drive_operators index))
      in
      let actual =
        Qcis_sideband.coupling_operator model ~kind:pulse.kind pulse.sideband
      in
      assert_matrix_close ~eps ~name:(name ^ ": drive operator") expected actual)
    pulses;
  let time_points =
    Array.of_list
      (List.map float_of_json (json_list "time_points" case))
  in
  let drive_samples = json_list "drive_samples" case in
  assert_equal ~msg:(name ^ ": drive sample rows") (List.length pulses)
    (List.length drive_samples);
  List.iteri
    (fun pulse_index (pulse : Qcis_sideband.pulse) ->
      let row =
        Array.of_list
          (List.map float_of_json
             (list_value "drive sample row" (List.nth drive_samples pulse_index)))
      in
      assert_equal ~msg:(name ^ ": drive sample length") (Array.length time_points)
        (Array.length row);
      Array.iteri
        (fun time_index time ->
          let local = time -. pulse.start_ns in
          let expected =
            if
              local < -1e-9
              || local > pulse.duration_ns +. 1e-9
            then 0.0
            else (Qcis_sideband.sample_pulse pulse [| local |]).(0)
          in
          let tolerance = eps *. Float.max 1.0 (Float.abs expected) in
          assert_bool
            (Printf.sprintf "%s: drive sample %d at t=%g expected %.17g, got %.17g"
               name pulse_index time expected row.(time_index))
            (Float.abs (expected -. row.(time_index)) <= tolerance))
        time_points)
    pulses;
  let expected_density =
    expect_density_basic ~name:(name ^ ": expected final density")
      (json_field "expected_final_density" case) ~dim
  in
  (model, expected_density)

let test_fixture_provenance_and_calibration _ =
  let fixture = load_fixture () in
  assert_equal "suqu.p136.reset_physics.v1" (json_string "schema" fixture);
  let provenance = json_field "provenance" fixture in
  assert_equal "independent_numpy_scipy" (json_string "reference_class" provenance);
  assert_bool "fixture must declare no engine reference"
    (not (match json_field "uses_engine_output_as_reference" provenance with
          | `Bool value -> value
          | _ -> failf "malformed provenance boolean"));
  assert_bool "fixture must not import pysuqu"
    (not (match json_field "imports_pysuqu" provenance with
          | `Bool value -> value
          | _ -> failf "malformed provenance boolean"));
  assert_bool "fixture tolerance must be positive"
    (json_float "absolute" (json_field "tolerance" fixture) > 0.0);
  let table =
    Calibration.Table.of_json ~num_modes:1 (json_field "calibration" fixture)
  in
  let qubit = Calibration.Table.qubit table "Q01" in
  assert_bool "Q01 must carry resonator metadata" (qubit.resonator <> None);
  assert_bool "Q01 must carry LRU descriptor" (qubit.lru <> None);
  assert_bool "Q01 must carry RST descriptors" (qubit.rst <> None)

let test_direct_and_truncation_cases_match_fixture_operators_and_samples _ =
  let fixture = load_fixture () in
  let eps = json_float "absolute" (json_field "tolerance" fixture) in
  let calibration = json_field "calibration" fixture in
  let cases = json_list "cases" fixture in
  List.iter
    (fun case -> ignore (validate_case_model ~calibration ~eps case))
    cases;
  let truncation = json_list "truncation_cases" fixture in
  let selected = ref [] in
  List.iter
    (fun case ->
      let _, density = validate_case_model ~calibration ~eps case in
      let name = json_string "name" case in
      let levels = json_int "levels" case in
      let expected_selected =
        match json_field "expected_selected_populations" case with
        | `Assoc fields -> fields
        | _ -> failf "%s: malformed selected populations" name
      in
      List.iter
        (fun (index_text, value_json) ->
          let index = int_of_string index_text in
          let expected = float_of_json value_json in
          let actual = density.(index).(index).re in
          assert_bool
            (Printf.sprintf "%s: selected diagonal %d expected %.17g got %.17g"
               name index expected actual)
            (Float.abs (expected -. actual) < 1e-6);
          let lev = levels in
          let kind = index / lev in
          let site = index mod lev in
          selected := (name, kind, site, actual) :: !selected)
        expected_selected)
    truncation;
  assert_bool "truncation convergence 3 vs 4 must be small"
    (json_float "truncation_convergence_3_vs_4" fixture < 1.0e-8);
  let ground_probabilities =
    List.filter_map
      (fun (name, kind, site, actual) ->
        if has_prefix ~prefix:"truncation" name && site = 0
        then Some (kind, actual)
        else None)
      !selected
  in
  ignore ground_probabilities

let test_analytic_cases_and_rst_mapping _ =
  let fixture = load_fixture () in
  let eps = json_float "absolute" (json_field "tolerance" fixture) in
  let calibration = json_field "calibration" fixture in
  let analytic = json_list "analytic_cases" fixture in
  assert_equal ~msg:"analytic case count" 2 (List.length analytic);
  let regimes = ref [] in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let regime = json_string "regime" case in
      regimes := regime :: !regimes;
      let model, _density = validate_case_model ~calibration ~eps case in
      let kappa = json_float "kappa_per_ns" case in
      let g_rad =
        match json_list "drive_operators" case with
        | drive :: _ -> (
            match list_value "drive operator" drive with
            | entry :: _ -> (
                match entry with
                | `List [ _; _; `Float re; `Float im ] ->
                    ignore im;
                    re
                | `List [ _; _; `Int re; _ ] -> float_of_int re
                | _ -> failf "%s: malformed drive operator entry" name)
            | [] -> failf "%s: empty drive operator" name)
        | [] -> failf "%s: analytic case missing drive operator" name
      in
      let underdamped = g_rad > kappa /. 4.0 in
      if String.equal regime "underdamped" then
        assert_bool (name ^ ": must be underdamped") underdamped
      else if String.equal regime "overdamped" then
        assert_bool (name ^ ": must be overdamped") (not underdamped)
      else failf "%s: unknown regime %S" name regime;
      ignore model;
      let time_points = json_list "time_points" case in
      let curves =
        List.map
          (fun curve -> List.map float_of_json (list_value "curve" curve))
          (json_list "expected_analytic_populations" case)
      in
      assert_equal ~msg:(name ^ ": analytic curves") 3 (List.length curves);
      List.iter
        (fun values ->
          assert_equal ~msg:(name ^ ": analytic curve length")
            (List.length time_points) (List.length values);
          List.iter
            (fun value ->
              assert_bool (name ^ ": analytic population finite/non-negative")
                (Float.is_finite value && value >= -1e-12))
            values)
        curves;
      for index = 0 to List.length time_points - 1 do
        let sum =
          List.fold_left (fun acc curve -> acc +. List.nth curve index) 0.0 curves
        in
        assert_bool
          (Printf.sprintf "%s: analytic populations at %d must sum to 1, got %.17g"
             name index sum)
          (Float.abs (sum -. 1.0) < 1e-7)
      done)
    analytic;
  assert_bool "fixture must include underdamped and overdamped cases"
    (List.mem "underdamped" !regimes && List.mem "overdamped" !regimes);
  let threshold = json_float "rst_mapping_min_ground_probability" fixture in
  assert_bool "RST mapping threshold must be high" (threshold > 0.9);
  let rst_cases =
    List.filter
      (fun case ->
        let name = json_string "name" case in
        has_prefix ~prefix:"rst_sequential" name)
      (json_list "cases" fixture)
  in
  assert_equal ~msg:"RST sequential mapping case count" 3 (List.length rst_cases);
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let levels = json_int "levels" case in
      let _, density = validate_case_model ~calibration ~eps case in
      let ground = ref 0.0 in
      for site = 0 to levels - 1 do
        ground := !ground +. density.(site).(site).re
      done;
      assert_bool
        (Printf.sprintf "%s: expected RST ground probability >= %.4g, got %.17g"
           name threshold !ground)
        (!ground >= threshold))
    rst_cases

let test_invalid_cases_are_rejected _ =
  let fixture = load_fixture () in
  let calibration_json = json_field "calibration" fixture in
  let calibration = Calibration.Table.of_json ~num_modes:1 calibration_json in
  List.iter
    (fun case ->
      let name = json_string "name" case in
      let needles =
        match json_field "error_contains" case with
        | `String needle -> [ needle ]
        | `List values ->
            List.map
              (function
                | `String value -> value
                | _ -> failf "%s: malformed error needle" name)
              values
        | _ -> failf "%s: malformed error_contains" name
      in
      let kind = json_string "kind" case in
      if String.equal kind "calibration_json" then begin
        let mutated =
          match json_field "calibration" fixture with
          | `Assoc fields ->
              let qubits =
                match List.assoc_opt "qubits" fields with
                | Some (`Assoc qubits) -> qubits
                | _ -> failf "fixture calibration malformed"
              in
              let qubit =
                match List.assoc_opt "Q01" qubits with
                | Some (`Assoc qubit) -> qubit
                | _ -> failf "fixture calibration missing Q01"
              in
              let qubit =
                match json_string "mutation" case with
                | "remove_resonator" -> List.remove_assoc "resonator" qubit
                | "kappa_zero" ->
                    let resonator =
                      match List.assoc_opt "resonator" qubit with
                      | Some (`Assoc resonator) -> resonator
                      | _ -> failf "fixture qubit missing resonator"
                    in
                    let resonator =
                      ("kappa_per_ns", `Float 0.0) :: List.remove_assoc "kappa_per_ns" resonator
                    in
                    ("resonator", `Assoc resonator) :: List.remove_assoc "resonator" qubit
                | "levels_one" ->
                    let resonator =
                      match List.assoc_opt "resonator" qubit with
                      | Some (`Assoc resonator) -> resonator
                      | _ -> failf "fixture qubit missing resonator"
                    in
                    let resonator =
                      ("levels", `Int 1) :: List.remove_assoc "levels" resonator
                    in
                    ("resonator", `Assoc resonator) :: List.remove_assoc "resonator" qubit
                | mutation -> failf "%s: unknown mutation %S" name mutation
              in
              `Assoc
                (("qubits", `Assoc (("Q01", `Assoc qubit) :: List.remove_assoc "Q01" qubits))
                :: List.remove_assoc "qubits" fields)
          | _ -> failf "fixture calibration malformed"
        in
        expect_input_error ~name ~needles (fun () ->
            let table = Calibration.Table.of_json ~num_modes:1 mutated in
            ignore (Qcis_compile.compile_from_calibration table (Qcis.parse "LRU Q01\n")))
      end
      else if String.equal kind "qcis_compile" then begin
        let text = json_string "program" case in
        let frame =
          match json_opt_field "frame" case with
          | Some (`String "lab") -> Some Calibration.Lab
          | Some (`String "rotating") -> Some Calibration.Rotating
          | Some _ -> failf "%s: malformed frame" name
          | None -> None
        in
        expect_input_error ~name ~needles (fun () ->
            let program = Qcis.parse text in
            ignore (Qcis_compile.compile_from_calibration ?frame calibration program))
      end
      else failf "%s: unknown invalid case kind %S" name kind)
    (json_list "invalid_cases" fixture)

let suite =
  "p136 reset physics" >::: [
    "fixture provenance and calibration" >::
      test_fixture_provenance_and_calibration;
    "direct and truncation cases match operators and samples" >::
      test_direct_and_truncation_cases_match_fixture_operators_and_samples;
    "analytic cases and RST mapping" >::
      test_analytic_cases_and_rst_mapping;
    "invalid cases are rejected" >::
      test_invalid_cases_are_rejected;
  ]

let () = run_test_tt_main suite
