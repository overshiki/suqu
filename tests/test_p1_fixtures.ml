(** Load independently generated NumPy/SciPy fixtures and compare the complete
    P1 circuit implementation with absolute-plus-relative tolerances.  The
    fixture is checked in, so this test does not invoke Python or pysuqu. *)

open OUnit2
open Suqu

exception Fixture_error of string

let fixture_error fmt = Printf.ksprintf (fun message -> raise (Fixture_error message)) fmt

let field name = function
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> fixture_error "missing fixture field %S" name)
  | _ -> fixture_error "fixture value must be an object"

let expect_string = function
  | `String value -> value
  | _ -> fixture_error "expected a string"

let expect_float = function
  | `Float value -> value
  | `Int value -> float_of_int value
  | `Intlit value -> (
      match float_of_string_opt value with
      | Some value when Float.is_finite value -> value
      | _ -> fixture_error "numeric literal is outside finite float range")
  | _ -> fixture_error "expected a finite number"

let expect_int = function
  | `Int value -> value
  | _ -> fixture_error "expected an integer"

let expect_list = function
  | `List values -> values
  | _ -> fixture_error "expected a list"

let matrix json =
  Array.of_list
    (List.map
       (fun row -> Array.of_list (List.map expect_float (expect_list row)))
       (expect_list json))

let vector json = Array.of_list (List.map expect_float (expect_list json))

let int_list json = List.map expect_int (expect_list json)

let tolerance json =
  let relative = expect_float (field "relative" json) in
  let absolute = expect_float (field "absolute" json) in
  if relative <= 0.0 || absolute < 0.0 then fixture_error "invalid tolerances";
  (absolute, relative)

let assert_close ~case ~label ~absolute ~relative expected actual =
  let difference = abs_float (expected -. actual) in
  let allowed = absolute +. (relative *. max (abs_float expected) (abs_float actual)) in
  assert_bool
    (Printf.sprintf "%s/%s: expected %.17g, got %.17g, error %.3g > %.3g"
       case label expected actual difference allowed)
    (difference <= allowed)

let assert_vector_close ~case ~label ~absolute ~relative expected actual =
  assert_equal ~msg:(case ^ "/" ^ label ^ " length")
    ~printer:string_of_int (Array.length expected) (Array.length actual);
  Array.iteri
    (fun index expected_value ->
      assert_close ~case ~label:(Printf.sprintf "%s[%d]" label index)
        ~absolute ~relative expected_value actual.(index))
    expected

let assert_matrix_close ~case ~label ~absolute ~relative expected actual =
  assert_equal ~msg:(case ^ "/" ^ label ^ " row count")
    ~printer:string_of_int (Array.length expected) (Array.length actual);
  Array.iteri
    (fun row expected_row ->
      assert_vector_close ~case
        ~label:(Printf.sprintf "%s[%d]" label row) ~absolute ~relative
        expected_row actual.(row))
    expected

let test_circuit_case json =
  let case = expect_string (field "name" json) in
  let structure = int_list (field "structure_index" json) in
  let structure_array = Array.of_list structure in
  let input = field "input" json in
  let expected = field "expected" json in
  let absolute, relative = tolerance (field "tolerance" json) in
  let capacitance = matrix (field "capacitance" input) in
  let inductance = matrix (field "inductance" input) in
  let resistance = matrix (field "resistance" input) in
  let maxwell, ec, el, ej0 =
    Circuit.convert_elements_to_energy_matrices capacitance inductance resistance
      (Circuit.assemble_s_matrix structure)
      (Circuit.build_retain_nodes structure)
      structure_array
  in
  List.iter
    (fun (label, actual_values) ->
      assert_matrix_close ~case ~label ~absolute ~relative
        (matrix (field label expected)) actual_values)
    [
      ("maxwell_capac", maxwell.Ast.capac);
      ("maxwell_induc", maxwell.Ast.induc);
      ("ec", ec);
      ("el", el);
      ("ej0", ej0);
    ]

let test_projection_case json =
  let case = expect_string (field "name" json) in
  let structure = Array.of_list (int_list (field "structure_index" json)) in
  let retained = int_list (field "retain_nodes" json) in
  let input = matrix (field "matrix" json) in
  let expected = field "expected" json in
  let absolute, relative = tolerance (field "tolerance" json) in
  (match Circuit.project_transformed_flux (Matrix input) structure retained with
   | Matrix actual ->
       assert_matrix_close ~case ~label:"matrix_flux" ~absolute ~relative
         (matrix (field "matrix" expected)) actual
   | _ -> assert_failure (case ^ ": matrix flux did not produce a matrix"));
  (match Circuit.project_transformed_junction_ratio (Matrix input) structure retained with
   | Matrix actual ->
       assert_matrix_close ~case ~label:"matrix_ratio" ~absolute ~relative
         (matrix (field "matrix" expected)) actual
   | _ -> assert_failure (case ^ ": matrix ratio did not produce a matrix"));
  match Circuit.project_transformed_flux
          (Scalar (expect_float (field "scalar" json))) structure retained with
  | Vector actual ->
      assert_vector_close ~case ~label:"scalar_flux" ~absolute ~relative
        (vector (field "scalar_vector" expected)) actual
  | _ -> assert_failure (case ^ ": scalar flux did not broadcast to a vector")

let test_drive_case json =
  let case = expect_string (field "name" json) in
  let couple_term =
    match field "couple_term" json with
    | `List [ inductive; capacitive ] ->
        Circuit.Coupling_pair (Some (expect_float inductive), Some (expect_float capacitive))
    | scalar -> Circuit.Coupling (Some (expect_float scalar))
  in
  let ec = matrix (field "ec" json) in
  let absolute, relative = tolerance (field "tolerance" json) in
  let actual =
    Circuit.estimate_drive_line_t1_ns
      ~qubit_frequency_ghz:(expect_float (field "qubit_frequency_ghz" json))
      ~couple_term ~couple_type:(expect_string (field "couple_type" json)) ~ec ()
  in
  assert_close ~case ~label:"t1_ns" ~absolute ~relative
    (expect_float (field "expected_t1_ns" json)) actual

let validate_provenance json =
  assert_equal ~msg:"fixture schema" ~printer:Fun.id
    "suqu.p1-fixtures.v1" (expect_string (field "schema" json));
  assert_equal ~msg:"fixture energy units" ~printer:Fun.id
    "2*pi*GHz" (expect_string (field "energy_units" json));
  let provenance = field "provenance" json in
  assert_equal ~msg:"fixture must not import pysuqu" false (Yojson.Safe.Util.to_bool (field "imports_pysuqu" provenance));
  assert_equal ~msg:"fixture must not import qutip" false (Yojson.Safe.Util.to_bool (field "imports_qutip" provenance));
  ignore (expect_string (field "numpy_version" provenance));
  ignore (expect_string (field "scipy_version" provenance));
  ignore (tolerance (field "tolerance" json))

let load_suite () =
  let path =
    match Sys.getenv_opt "SUQU_P1_FIXTURE" with
    | Some path -> path
    | None -> fixture_error "SUQU_P1_FIXTURE must point to the checked-in JSON fixture"
  in
  let fixture =
    try Yojson.Safe.from_file path with
    | Yojson.Json_error message -> fixture_error "invalid fixture JSON: %s" message
    | Sys_error message -> fixture_error "%s" message
  in
  validate_provenance fixture;
  "trusted_p1_numpy_scipy_fixtures"
  >::: List.map
         (fun case ->
           let name = expect_string (field "name" case) in
           name >:: fun _ ->
             match expect_string (field "kind" case) with
             | "circuit_matrices" -> test_circuit_case case
             | "projection" -> test_projection_case case
             | "drive_t1" -> test_drive_case case
             | kind -> fixture_error "unknown fixture kind %S" kind)
         (expect_list (field "cases" fixture))

let () =
  try run_test_tt_main (load_suite ()) with
  | Fixture_error message ->
      prerr_endline ("fixture error: " ^ message);
      exit 1
  | Yojson.Safe.Util.Type_error (message, _) ->
      prerr_endline ("fixture type error: " ^ message);
      exit 1
