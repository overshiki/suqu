(* P138: optional flux-modulated transmon-resonator LRU/RST model with
   explicit calibration metadata, explicit resonator truncation, and strict
   rejection checks; the default effective-RWA model must stay unchanged. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P138_FLUX_MODULATED_RESET_FIXTURE" with
  | Some path -> path
  | None -> Filename.concat (Sys.getcwd ()) "fixtures/p138_flux_modulated_reset.json"

let fixture = lazy (Yojson.Safe.from_file (fixture_path ()))

let failf fmt = Printf.ksprintf failwith fmt

let json_field name (json : Yojson.Safe.t) : Yojson.Safe.t =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> failf "fixture missing field %S" name)
  | _ -> failf "fixture value is not an object (expected field %S)" name

let json_opt_field name (json : Yojson.Safe.t) : Yojson.Safe.t option =
  match json with
  | `Assoc fields -> List.assoc_opt name fields
  | _ -> None

let string_value name (json : Yojson.Safe.t) =
  match json with
  | `String value -> value
  | _ -> failf "fixture field %S is not a string" name

let number_value name (json : Yojson.Safe.t) =
  match json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> failf "fixture field %S is not a number" name

let int_value name (json : Yojson.Safe.t) =
  match json with
  | `Int value -> value
  | _ -> failf "fixture field %S is not an int" name

let list_value name (json : Yojson.Safe.t) : Yojson.Safe.t list =
  match json with
  | `List values -> values
  | _ -> failf "fixture field %S is not a list" name

let json_string name json = string_value name (json_field name json)
let json_number name json = number_value name (json_field name json)
let json_int name json = int_value name (json_field name json)
let json_list name json = list_value name (json_field name json)

let json_strings name json = List.map (string_value name) (json_list name json)

let tolerance () = json_number "tolerance" (Lazy.force fixture)

let assert_close ~eps ~message actual expected =
  let scale = Float.max 1.0 (Float.max (Float.abs actual) (Float.abs expected)) in
  if Float.abs (actual -. expected) > eps *. scale then
    assert_failure
      (Printf.sprintf "%s: expected %.17g, got %.17g" message expected actual)

let expect_input_error ~name ~needles thunk =
  try
    ignore (thunk ());
    assert_failure (name ^ ": expected Frontend.Input_error")
  with
  | Frontend.Input_error message ->
      List.iter
        (fun needle ->
          assert_bool
            (Printf.sprintf "%s: expected %S in error %S" name needle message)
            (let lowered = String.lowercase_ascii message in
             let needle_lower = String.lowercase_ascii needle in
             let length = String.length needle_lower in
             let rec search index =
               if index + length > String.length lowered then false
               else if String.sub lowered index length = needle_lower then true
               else search (index + 1)
             in
             search 0))
        needles

let calibration_of_json ?num_modes json =
  Calibration.Table.of_json ?num_modes json

let expected_sparse_matrix ~dim ~(entries : Yojson.Safe.t list) :
    Linalg.matrix =
  let matrix = Array.make_matrix dim dim (Linalg.complex 0.0 0.0) in
  List.iter
    (function
      | `List [ `Int row; `Int col; `Float re; `Float im ] ->
          matrix.(row).(col) <- Linalg.complex re im
      | _ -> failwith "malformed sparse matrix fixture entry")
    entries;
  matrix

let linalg_of_ir (matrix : Ir.matrix) : Linalg.matrix =
  Array.map
    (fun row -> Array.map (fun (c : Ir.complex) -> Linalg.complex c.re c.im) row)
    matrix

let assert_matrix_close ~eps ~name (actual : Linalg.matrix)
    (expected : Linalg.matrix) =
  let rows = Array.length expected in
  assert_equal ~msg:(name ^ ": rows") rows (Array.length actual);
  for row = 0 to rows - 1 do
    let cols = Array.length expected.(row) in
    assert_equal ~msg:(name ^ ": cols") cols (Array.length actual.(row));
    for col = 0 to cols - 1 do
      let got : Linalg.complex = actual.(row).(col) in
      let want : Linalg.complex = expected.(row).(col) in
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].re" name row col)
        got.re want.re;
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].im" name row col)
        got.im want.im
    done
  done

let evolve_of_program (program : Ir.program) =
  let found = ref None in
  List.iteri
    (fun index op ->
      match op with
      | Ir.Evolve
          {
            static_hamiltonian;
            static_hamiltonian_operand;
            drive_operators;
            drive_operands;
            drive_samples;
            time_points;
            initial_state;
            initial_state_operand;
            collapse_operators;
            collapse_operands;
          } ->
          if !found <> None then assert_failure "expected a single Evolve op";
          found :=
            Some
              ( index,
                static_hamiltonian,
                static_hamiltonian_operand,
                drive_operators,
                drive_operands,
                drive_samples,
                time_points,
                initial_state,
                initial_state_operand,
                collapse_operators,
                collapse_operands )
      | _ -> ())
    program.Ir.ops;
  match !found with
  | Some value -> value
  | None -> failwith "expected an Evolve op"

let float_values name value =
  List.map (number_value name) (list_value name value)

let float_list name json = float_values name (json_field name json)

let sparse_rows name json =
  List.map
    (fun row ->
      match row with
      | `List entries -> entries
      | _ -> failf "%s is not a sparse matrix" name)
    (json_list name json)

let sample_row_values (samples : Ir.scalar list) =
  List.map (fun (sample : Ir.scalar) -> sample.re) samples

let test_provenance _ =
  let fixture = Lazy.force fixture in
  assert_equal ~msg:"schema" "suqu.p138_flux_modulated_reset.v1"
    (json_string "schema" fixture);
  let provenance = json_field "provenance" fixture in
  assert_equal (json_string "reference_class" provenance)
    "independent_numpy_scipy";
  assert_bool "fixture must not import qutip"
    (not
       (match json_opt_field "imports_qutip" provenance with
       | Some (`Bool value) -> value
       | _ -> false));
  assert_bool "fixture must not use engine output as reference"
    (not
       (match json_opt_field "uses_engine_output_as_reference" provenance with
       | Some (`Bool value) -> value
       | _ -> false))

let test_flux_model _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration =
    calibration_of_json ~num_modes:1 (json_field "calibration" fixture)
  in
  let model = json_field "flux_model" fixture in
  let dim = json_int "dim" model in
  let product =
    Qcis_sideband.create_product ~mode_count:1 calibration [ "Q01" ]
  in
  assert_equal ~msg:"product dim" dim product.p_dim;
  assert_equal ~msg:"subsystem levels" [ 3; 2 ] product.p_subsystem_levels;
  let pq = Qcis_sideband.product_qubit product "Q01" in
  let flux =
    match pq.pq_flux with
    | Some flux -> flux
    | None -> failwith "expected flux-modulated model for Q01"
  in
  assert_equal ~msg:"workspace dim" (json_int "workspace_dim" model)
    flux.transmon_workspace_dim;
  let energies = json_list "transmon_energies_rad" model in
  assert_equal ~msg:"transmon eigenenergy count"
    (Array.length flux.transmon_energies_rad)
    (List.length energies);
  List.iteri
    (fun index value ->
      assert_close ~eps
        ~message:(Printf.sprintf "transmon energy %d" index)
        flux.transmon_energies_rad.(index)
        (number_value "transmon energy" value))
    energies;
  let static_expected =
    expected_sparse_matrix ~dim
      ~entries:(json_list "static_hamiltonian_sparse" model)
  in
  assert_matrix_close ~eps ~name:"product static Hamiltonian"
    product.p_static_hamiltonian static_expected;
  let free_expected =
    expected_sparse_matrix ~dim
      ~entries:(json_list "free_hamiltonian_sparse" model)
  in
  assert_matrix_close ~eps ~name:"product free Hamiltonian"
    product.p_free_hamiltonian free_expected;
  let collapse_expected =
    expected_sparse_matrix ~dim
      ~entries:(json_list "collapse_operator_sparse" model)
  in
  assert_equal ~msg:"collapse count" 1
    (List.length product.p_collapse_operators);
  assert_matrix_close ~eps ~name:"product collapse"
    (List.hd product.p_collapse_operators)
    collapse_expected;
  let flux_expected = sparse_rows "flux_operators_sparse" model in
  assert_equal ~msg:"flux operator count" 4
    (List.length flux.flux_operators);
  assert_equal ~msg:"fixture flux operator count" 4
    (List.length flux_expected);
  List.iteri
    (fun index entries ->
      let expected = expected_sparse_matrix ~dim ~entries in
      assert_matrix_close ~eps
        ~name:(Printf.sprintf "flux operator %d" index)
        (List.nth flux.flux_operators index)
        expected)
    flux_expected;
  let program = Qcis.parse (json_string "program" fixture) in
  let compiled =
    Qcis_compile.compile_from_calibration calibration program
  in
  let ( _evolve_index,
        static_hamiltonian,
        static_hamiltonian_operand,
        drive_operators,
        drive_operands,
        drive_samples,
        time_points,
        initial_state,
        initial_state_operand,
        collapse_operators,
        collapse_operands ) =
    evolve_of_program compiled
  in
  assert_bool "static literal present" (Option.is_some static_hamiltonian);
  assert_equal ~msg:"no static operand" None static_hamiltonian_operand;
  assert_equal ~msg:"no drive operands" [] drive_operands;
  assert_equal ~msg:"no collapse operands" [] collapse_operands;
  assert_equal ~msg:"no initial state operand" None initial_state_operand;
  assert_matrix_close ~eps ~name:"emitted static Hamiltonian"
    (linalg_of_ir (Option.get static_hamiltonian))
    static_expected;
  let expected_time_points = float_list "time_points" model in
  assert_equal ~msg:"time point count"
    (List.length expected_time_points)
    (Array.length time_points);
  List.iteri
    (fun index value ->
      assert_close ~eps
        ~message:(Printf.sprintf "time_points[%d]" index)
        time_points.(index) value)
    expected_time_points;
  let drive_expected = sparse_rows "drive_operators_sparse" model in
  assert_equal ~msg:"drive operator count" 4 (List.length drive_operators);
  assert_equal ~msg:"fixture drive operator count" 4
    (List.length drive_expected);
  assert_equal ~msg:"drive samples rows" 4 (List.length drive_samples);
  let flux_samples =
    List.map
      (fun row -> float_values "flux_samples" row)
      (json_list "flux_samples" model)
  in
  assert_equal ~msg:"fixture flux sample rows" 4 (List.length flux_samples);
  List.iteri
    (fun index entries ->
      let expected = expected_sparse_matrix ~dim ~entries in
      assert_matrix_close ~eps
        ~name:(Printf.sprintf "emitted drive %d" index)
        (linalg_of_ir (List.nth drive_operators index))
        expected;
      let got_samples = List.nth drive_samples index in
      let want_samples = List.nth flux_samples index in
      assert_equal ~msg:(Printf.sprintf "sample row %d count" index)
        (Array.length time_points) (List.length got_samples);
      assert_equal ~msg:(Printf.sprintf "fixture sample row %d count" index)
        (List.length want_samples) (List.length got_samples);
      List.iteri
        (fun time_index (got : Ir.scalar) ->
          assert_close ~eps
            ~message:
              (Printf.sprintf "drive %d sample[%d].im" index time_index)
            got.im 0.0;
          assert_close ~eps
            ~message:
              (Printf.sprintf "drive %d sample[%d].re" index time_index)
            got.re
            (List.nth want_samples time_index))
        got_samples)
    drive_expected;
  assert_equal ~msg:"collapse operator count" 1
    (List.length collapse_operators);
  assert_equal ~msg:"initial state length" dim
    (Array.length (Option.get initial_state));
  Array.iteri
    (fun index (value : Ir.scalar) ->
      assert_close ~eps
        ~message:(Printf.sprintf "initial state[%d].re" index)
        value.re (if index = 0 then 1.0 else 0.0);
      assert_close ~eps
        ~message:(Printf.sprintf "initial state[%d].im" index)
        value.im 0.0)
    (Option.get initial_state)

let test_default_rwa_model _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration =
    calibration_of_json ~num_modes:1
      (json_field "default_calibration" fixture)
  in
  let model = json_field "default_model" fixture in
  let dim = json_int "dim" model in
  let product =
    Qcis_sideband.create_product ~mode_count:1 calibration [ "Q01" ]
  in
  assert_equal ~msg:"default product dim" dim product.p_dim;
  let pq = Qcis_sideband.product_qubit product "Q01" in
  assert_equal ~msg:"default qubit has no flux metadata" None pq.pq_flux;
  let zero_static =
    expected_sparse_matrix ~dim
      ~entries:(json_list "static_hamiltonian_sparse" model)
  in
  assert_matrix_close ~eps ~name:"default product static Hamiltonian"
    product.p_static_hamiltonian zero_static;
  let program = Qcis.parse (json_string "program" fixture) in
  let compiled =
    Qcis_compile.compile_from_calibration calibration program
  in
  let ( _evolve_index,
        static_hamiltonian,
        _static_operand,
        drive_operators,
        _drive_operands,
        drive_samples,
        time_points,
        _initial_state,
        _initial_state_operand,
        _collapse_operators,
        _collapse_operands ) =
    evolve_of_program compiled
  in
  assert_matrix_close ~eps ~name:"default emitted static Hamiltonian"
    (linalg_of_ir (Option.get static_hamiltonian))
    zero_static;
  let drive_expected =
    expected_sparse_matrix ~dim
      ~entries:(json_list "drive_operator_sparse" model)
  in
  assert_equal ~msg:"default drive count" 1 (List.length drive_operators);
  assert_matrix_close ~eps ~name:"default drive operator"
    (linalg_of_ir (List.hd drive_operators))
    drive_expected;
  let expected_time_points = float_list "time_points" model in
  assert_equal ~msg:"default time point count"
    (List.length expected_time_points)
    (Array.length time_points);
  List.iteri
    (fun index value ->
      assert_close ~eps
        ~message:(Printf.sprintf "default time_points[%d]" index)
        time_points.(index) value)
    expected_time_points;
  let expected_samples = float_list "drive_samples" model in
  assert_equal ~msg:"default drive sample rows" 1 (List.length drive_samples);
  let got_samples = sample_row_values (List.hd drive_samples) in
  assert_equal ~msg:"default sample count"
    (List.length expected_samples)
    (List.length got_samples);
  List.iteri
    (fun index value ->
      assert_close ~eps
        ~message:(Printf.sprintf "default sample[%d]" index)
        (List.nth got_samples index) value)
    expected_samples

let test_rejections _ =
  let fixture = Lazy.force fixture in
  let calibrations = json_field "rejection_calibrations" fixture in
  List.iter
    (fun rejection ->
      let name = json_string "name" rejection in
      let calibration_name = json_string "calibration" rejection in
      let raw_calibration = json_field calibration_name calibrations in
      let program = Qcis.parse (json_string "program" rejection) in
      let needles = json_strings "error_contains" rejection in
      expect_input_error ~name ~needles (fun () ->
          let calibration =
            calibration_of_json ~num_modes:1 raw_calibration
          in
          Qcis_compile.compile_from_calibration calibration program))
    (json_list "rejections" fixture)

let suite =
  "p138_flux_modulated_reset"
  >::: [
         "provenance" >:: test_provenance;
         "flux_model" >:: test_flux_model;
         "default_rwa_model" >:: test_default_rwa_model;
         "rejections" >:: test_rejections;
       ]

let () = run_test_tt_main suite
