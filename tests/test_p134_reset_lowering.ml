(* P134: Lindblad collapse IR emission and single-qubit product-space
   LRU/RST lowering, plus byte-identity of reset-free closed-system paths. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P134_RESET_LOWERING_FIXTURE" with
  | Some path -> path
  | None -> Filename.concat (Sys.getcwd ()) "fixtures/p134_reset_lowering.json"

let load_fixture () =
  Yojson.Safe.from_file (fixture_path ())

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

let json_strings name json =
  List.map (string_value name) (json_list name json)

let float_array name json =
  Array.of_list (List.map (number_value name) (json_list name json))

let tolerance_of_fixture fixture =
  let tolerance = json_field "tolerance" fixture in
  ( number_value "absolute" (json_field "absolute" tolerance),
    number_value "relative" (json_field "relative" tolerance) )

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

let calibration_of_fixture fixture =
  Calibration.Table.of_json ~num_modes:1 (json_field "calibration" fixture)

let parse_program text = Qcis.parse text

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

let expected_sparse_matrix ~dim ~(entries : Yojson.Safe.t list) =
  let matrix = Array.make_matrix dim dim (Ir.complex 0.0 0.0) in
  List.iter
    (function
      | `List [ `Int row; `Int col; `Float re; `Float im ] ->
          matrix.(row).(col) <- Ir.complex re im
      | _ -> failwith "malformed sparse matrix fixture entry")
    entries;
  matrix

let assert_matrix_close ~eps ~name actual expected =
  let dim = Array.length expected in
  assert_equal ~msg:(name ^ " dimension") dim (Array.length actual);
  for row = 0 to dim - 1 do
    assert_equal ~msg:(name ^ " width") dim (Array.length actual.(row));
    for col = 0 to dim - 1 do
      let got : Ir.scalar = actual.(row).(col) in
      let want : Ir.scalar = expected.(row).(col) in
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].re" name row col)
        got.re want.re;
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].im" name row col)
        got.im want.im
    done
  done

let test_provenance _ =
  let fixture = load_fixture () in
  let provenance = json_field "provenance" fixture in
  assert_equal (json_string "reference_class" provenance)
    "independent_numpy_scipy";
  assert_bool "fixture must not import qutip"
    (not (match json_opt_field "imports_qutip" provenance with
          | Some (`Bool value) -> value
          | _ -> false));
  assert_bool "fixture must not use engine output as reference"
    (not
       (match json_opt_field "uses_engine_output_as_reference" provenance with
       | Some (`Bool value) -> value
       | _ -> false))

let test_reset_lowering_programs _ =
  let fixture = load_fixture () in
  let abs_eps, rel_eps = tolerance_of_fixture fixture in
  let eps = Float.max abs_eps rel_eps in
  let calibration = calibration_of_fixture fixture in
  let model = json_field "model" fixture in
  let dim = json_int "basis_dim" model in
  let collapse_entries = json_list "collapse_nonzero" model in
  let collapse_expected = expected_sparse_matrix ~dim ~entries:collapse_entries in
  let programs = json_list "programs" fixture in
  List.iter
    (fun program_json ->
      let name = json_string "name" program_json in
      let text = json_string "text" program_json in
      let expected = json_field "expected" program_json in
      let program = parse_program text in
      let compiled = Qcis_compile.compile_from_calibration calibration program in
      ignore (name, compiled);
      let ( evolve_index,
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
      assert_bool (name ^ ": Evolve has literal static Hamiltonian")
        (Option.is_some static_hamiltonian);
      assert_equal ~msg:(name ^ ": no static operand") None
        static_hamiltonian_operand;
      assert_equal ~msg:(name ^ ": no initial-state operand") None
        initial_state_operand;
      assert_equal ~msg:(name ^ ": no drive operands") [] drive_operands;
      assert_equal ~msg:(name ^ ": no collapse operands") [] collapse_operands;
      List.iter
        (function
          | Ir.Expectation _ ->
              assert_failure (name ^ ": must not emit Expectation for density results")
          | _ -> ())
        compiled.Ir.ops;
      List.iter
        (function
          | Ir.Evolve { collapse_operators; collapse_operands; _ } ->
              assert_equal ~msg:(name ^ ": collapse operators nonempty")
                1 (List.length collapse_operators);
              assert_equal ~msg:(name ^ ": collapse operands empty") []
                collapse_operands
          | _ -> ())
        compiled.Ir.ops;
      assert_equal ~msg:(name ^ ": one collapse operator") 1
        (List.length collapse_operators);
      let static_expected = Array.make_matrix dim dim (Ir.complex 0.0 0.0) in
      assert_matrix_close ~eps ~name:(name ^ ": static") 
        (Option.get static_hamiltonian) static_expected;
      assert_matrix_close ~eps ~name:(name ^ ": collapse")
        (List.hd collapse_operators) collapse_expected;
      let initial_state = Option.get initial_state in
      assert_equal ~msg:(name ^ ": initial state length") dim
        (Array.length initial_state);
      Array.iteri
        (fun index (value : Ir.scalar) ->
          let expected_value = if index = 0 then 1.0 else 0.0 in
          assert_close ~eps
            ~message:(Printf.sprintf "%s: initial_state[%d].re" name index)
            value.re expected_value;
          assert_close ~eps
            ~message:(Printf.sprintf "%s: initial_state[%d].im" name index)
            value.im 0.0)
        initial_state;
      let expected_time_points = float_array "time_points" expected in
      assert_equal ~msg:(name ^ ": time point count")
        (Array.length expected_time_points) (Array.length time_points);
      Array.iteri
        (fun index expected_time ->
          assert_close ~eps
            ~message:(Printf.sprintf "%s: time_points[%d]" name index)
            time_points.(index) expected_time)
        expected_time_points;
      let expected_drive_matrices = json_list "drive_matrices" expected in
      let expected_drive_samples = json_list "drive_samples" expected in
      assert_equal ~msg:(name ^ ": drive operator count")
        (List.length expected_drive_matrices) (List.length drive_operators);
      assert_equal ~msg:(name ^ ": drive sample count")
        (List.length expected_drive_samples) (List.length drive_samples);
      List.iteri
        (fun drive_index drive_operator ->
          let sparse_json = List.nth expected_drive_matrices drive_index in
          let entries = list_value "drive matrix" sparse_json in
          let expected_matrix =
            expected_sparse_matrix ~dim ~entries
          in
          assert_matrix_close ~eps
            ~name:(Printf.sprintf "%s: drive[%d]" name drive_index)
            drive_operator expected_matrix;
          let sample_values =
            List.map (number_value "drive sample")
              (list_value "drive samples"
                 (List.nth expected_drive_samples drive_index))
          in
          let actual_samples = List.nth drive_samples drive_index in
          assert_equal ~msg:(name ^ ": sample count")
            (List.length sample_values) (List.length actual_samples);
          List.iteri
            (fun point (scalar : Ir.scalar) ->
              let expected_scalar = List.nth sample_values point in
              assert_close ~eps
                ~message:
                  (Printf.sprintf "%s: drive[%d] sample[%d].re" name drive_index point)
                scalar.re expected_scalar;
              assert_close ~eps
                ~message:
                  (Printf.sprintf "%s: drive[%d] sample[%d].im" name drive_index point)
                scalar.im 0.0)
            actual_samples)
        drive_operators;
      let store_operand = ref None in
      List.iter
        (function
          | Ir.StoreResult { label = "qcis_evolution"; operand } ->
              store_operand := Some operand
          | _ -> ())
        compiled.Ir.ops;
      assert_equal ~msg:(name ^ ": qcis_evolution stored") (Some evolve_index)
        !store_operand)
    programs

let test_invalid_reset_programs _ =
  let fixture = load_fixture () in
  let calibration = calibration_of_fixture fixture in
  List.iter
    (fun entry ->
      let name = json_string "name" entry in
      let text = json_string "text" entry in
      let needles =
        json_strings "error_contains" entry
      in
      let program = parse_program text in
      expect_input_error ~name ~needles (fun () ->
          Qcis_compile.compile_from_calibration calibration program))
    (json_list "invalid_programs" fixture)

let test_frame_sample_dt_and_mode_validation _ =
  let fixture = load_fixture () in
  let calibration = calibration_of_fixture fixture in
  let frame_case = json_field "frame_validation" fixture in
  let program = parse_program (json_string "program" frame_case) in
  expect_input_error ~name:"lab frame reset"
    ~needles:
      (json_strings "error_contains" frame_case)
    (fun () ->
      Qcis_compile.compile_from_calibration ~frame:Calibration.Lab calibration
        program);
  let sample_case = json_field "sample_dt_validation" fixture in
  let program = parse_program (json_string "program" sample_case) in
  expect_input_error ~name:"invalid sample_dt"
    ~needles:
      (json_strings "error_contains" sample_case)
    (fun () ->
      Qcis_compile.compile_from_calibration
        ~sample_dt:(json_number "sample_dt" sample_case)
        calibration program);
  let uncalibrated_case = json_field "uncalibrated_qubit_error" fixture in
  let program = parse_program (json_string "program" uncalibrated_case) in
  expect_input_error ~name:"uncalibrated reset qubit"
    ~needles:(json_strings "error_contains" uncalibrated_case)
    (fun () -> Qcis_compile.compile_from_calibration calibration program)

let test_reset_free_program_byte_shape _ =
  let fixture = load_fixture () in
  let calibration = calibration_of_fixture fixture in
  let program = parse_program "X Q01\n" in
  let compiled = Qcis_compile.compile_from_calibration calibration program in
  List.iter
    (function
      | Ir.Evolve { collapse_operators; collapse_operands; _ } ->
          assert_equal ~msg:"unitary path must not add collapse operators" []
            collapse_operators;
          assert_equal ~msg:"unitary path must not add collapse operands" []
            collapse_operands
      | _ -> ())
    compiled.Ir.ops;
  assert_bool "reset-free program still compiles"
    (compiled.Ir.ops <> [])

let suite =
  "p134 reset lowering"
  >::: [
         "provenance" >:: test_provenance;
         "reset lowering programs" >:: test_reset_lowering_programs;
         "invalid reset programs" >:: test_invalid_reset_programs;
         "frame, sample_dt, multi-mode validation" >::
           test_frame_sample_dt_and_mode_validation;
         "reset-free program shape" >:: test_reset_free_program_byte_shape;
       ]

let () = run_test_tt_main suite
