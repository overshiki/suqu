(** P3 Ej(phi, ratio) parity tests using independently evaluated NumPy values. *)

open OUnit2
open Suqu
open Circuit

exception Fixture_error of string

let fixture_error message = raise (Fixture_error message)

let field name = function
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> fixture_error ("missing field " ^ name))
  | _ -> fixture_error "expected JSON object"

let string_value = function `String value -> value | _ -> fixture_error "expected string"
let list_value = function `List values -> values | _ -> fixture_error "expected list"

let float_value = function
  | `Float value -> value
  | `Int value -> float_of_int value
  | `Intlit value -> float_of_string value
  | _ -> fixture_error "expected number"

let input_of_json json =
  match string_value (field "shape" json) with
  | "scalar" -> Scalar (float_value (field "data" json))
  | "vector" -> Vector (Array.of_list (List.map float_value (list_value (field "data" json))))
  | "matrix" ->
      Matrix
        (Array.of_list
           (List.map
              (fun row -> Array.of_list (List.map float_value (list_value row)))
              (list_value (field "data" json))))
  | shape -> fixture_error ("unknown value shape " ^ shape)

let float_matrix json =
  Array.of_list
    (List.map
       (fun row -> Array.of_list (List.map float_value (list_value row)))
       (list_value json))

let assert_close ~label ~absolute ~relative expected actual =
  match (classify_float expected, classify_float actual) with
  | FP_nan, FP_nan -> ()
  | FP_infinite, FP_infinite when expected = actual -> ()
  | _ ->
      let error = abs_float (expected -. actual) in
      let allowed = absolute +. (relative *. max (abs_float expected) (abs_float actual)) in
      assert_bool
        (Printf.sprintf "%s: expected %.17g, got %.17g, error %.3g > %.3g"
           label expected actual error allowed)
        (error <= allowed)

let assert_input_close ~label ~absolute ~relative expected actual =
  match (expected, actual) with
  | Scalar expected, Scalar actual -> assert_close ~label ~absolute ~relative expected actual
  | Vector expected, Vector actual ->
      assert_equal ~msg:(label ^ " length") (Array.length expected) (Array.length actual);
      Array.iteri
        (fun index expected_value ->
          assert_close ~label:(Printf.sprintf "%s[%d]" label index)
            ~absolute ~relative expected_value actual.(index))
        expected
  | Matrix expected, Matrix actual ->
      assert_equal ~msg:(label ^ " rows") (Array.length expected) (Array.length actual);
      Array.iteri
        (fun row expected_row ->
          assert_equal ~msg:(label ^ " columns") (Array.length expected_row)
            (Array.length actual.(row));
          Array.iteri
            (fun column expected_value ->
              assert_close ~label:(Printf.sprintf "%s[%d][%d]" label row column)
                ~absolute ~relative expected_value actual.(row).(column))
            expected_row)
        expected
  | _ -> assert_failure (label ^ ": result shape differs")

let tolerance json = (float_value (field "absolute" json), float_value (field "relative" json))

let parse_int_list json = List.map (function `Int value -> value | _ -> fixture_error "expected integer") (list_value json)

let spec_of_json json : Ast.circuit_spec =
  let field name = field name json in
  {
    structure_index = parse_int_list (field "structure_index");
    capacitance = float_matrix (field "capacitance");
    inductance = float_matrix (field "inductance");
    resistance = float_matrix (field "resistance");
    flux = float_matrix (field "flux");
    trunc_ener_level = parse_int_list (field "trunc_ener_level");
    junc_ratio = float_matrix (field "junc_ratio");
  }

let test_case case =
  let name = string_value (field "name" case) in
  let absolute, relative = tolerance (field "tolerance" case) in
  let expected = input_of_json (field "expected" case) in
  match string_value (field "kind" case) with
  | "ej_phi" ->
      let actual = Qubit.ej_phi (input_of_json (field "ej0" case))
          (input_of_json (field "flux" case)) (input_of_json (field "ratio" case)) in
      assert_input_close ~label:name ~absolute ~relative expected actual
  | "ej_from_spec" ->
      let spec = spec_of_json (field "spec" case) in
      let qubit = Qubit.make spec in
      let structure = Array.of_list spec.structure_index in
      let retained = Circuit.build_retain_nodes spec.structure_index in
      let projected_flux = Circuit.project_transformed_flux
          (Circuit.transformed_input_of_spec ~structure spec.flux) structure retained in
      let projected_ratio = Circuit.project_transformed_junction_ratio
          (Circuit.transformed_input_of_spec ~structure spec.junc_ratio) structure retained in
      let _, _, _, ej0 = Qubit.energy_matrices qubit in
      assert_input_close ~label:(name ^ "/flux") ~absolute ~relative
        (input_of_json (field "expected_flux" case)) projected_flux;
      assert_input_close ~label:(name ^ "/ratio") ~absolute ~relative
        (input_of_json (field "expected_ratio" case)) projected_ratio;
      assert_input_close ~label:(name ^ "/ej0") ~absolute ~relative
        (input_of_json (field "expected_ej0" case)) (Matrix ej0);
      if Yojson.Safe.Util.to_bool (field "expected_shape_error" case) then
        (match Qubit.ej_from_spec qubit with
         | _ -> assert_failure (name ^ ": incompatible empty flux/ratio shapes must be rejected")
         | exception Invalid_argument _ -> ())
      else
        assert_input_close ~label:name ~absolute ~relative expected (Qubit.ej_from_spec qubit)
  | kind -> fixture_error ("unknown case kind " ^ kind)

let test_shape_rejections _ =
  let expect_invalid actual = match actual () with
    | _ -> assert_failure "expected invalid Ej shape"
    | exception Invalid_argument _ -> ()
  in
  expect_invalid (fun () -> Qubit.ej_phi (Vector [|80.; 60.|])
      (Vector [|0.; 0.1; 0.2|]) (Scalar 1.));
  expect_invalid (fun () -> Qubit.ej_phi
      (Matrix [| [|80.; 0.|]; [|0.; 60.|] |])
      (Matrix [| [|0.; 0.1|] |]) (Scalar 1.));
  expect_invalid (fun () -> Qubit.ej_phi
      (Matrix [| [|80.; 0.; 0.|]; [|0.; 60.; 0.|] |])
      (Matrix [| [|0.; 0.1|]; [|0.2; 0.3|]; [|0.4; 0.5|] |]) (Scalar 1.));
  expect_invalid (fun () -> Qubit.ej_phi (Scalar 80.)
      (Matrix [| [|0.; 0.1|]; [|0.2; 0.3|] |])
      (Vector [|1.; 1.2; 1.3|]))

let load_suite () =
  let path =
    match Sys.getenv_opt "SUQU_P3_EJ_FIXTURE" with
    | Some path -> path
    | None -> fixture_error "SUQU_P3_EJ_FIXTURE is not set"
  in
  let fixture = Yojson.Safe.from_file path in
  assert_equal ~msg:"fixture schema" "suqu.p3-ej-fixtures.v1" (string_value (field "schema" fixture));
  let cases = List.map (fun case ->
      string_value (field "name" case) >:: fun _ -> test_case case)
      (list_value (field "cases" fixture)) in
  "p3_ej_numpy_fixtures" >::: cases @ ["shape_rejections" >:: test_shape_rejections]

let () =
  try run_test_tt_main (load_suite ()) with
  | Fixture_error message -> prerr_endline ("fixture error: " ^ message); exit 1
