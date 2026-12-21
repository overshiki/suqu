open OUnit2
open Suqu

let fixture () =
  match Sys.getenv_opt "SUQU_P106_AShN_FIXTURE" with
  | Some path -> Yojson.Safe.from_file path
  | None -> assert_failure "SUQU_P106_AShN_FIXTURE is not set"

let assoc = function
  | `Assoc fields -> fields
  | _ -> assert_failure "expected JSON object"

let field name fields =
  match List.assoc_opt name fields with
  | Some value -> value
  | None -> assert_failure ("fixture is missing field " ^ name)

let string_field name fields =
  match field name fields with
  | `String value -> value
  | _ -> assert_failure ("fixture field " ^ name ^ " must be a string")

let list_field name fields =
  match field name fields with
  | `List value -> value
  | _ -> assert_failure ("fixture field " ^ name ^ " must be a list")

let float_of_json = function
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> assert_failure "expected JSON number"

let float_field name fields = float_of_json (field name fields)

let complex_of_json = function
  | `Assoc fields ->
      Compilation.complex (float_field "re" fields) (float_field "im" fields)
  | _ -> assert_failure "expected complex object"

let matrix_of_json = function
  | `List rows ->
      Array.of_list
        (List.map
           (function
             | `List row -> Array.of_list (List.map complex_of_json row)
             | _ -> assert_failure "matrix row must be a list")
           rows)
  | _ -> assert_failure "matrix must be a list of rows"

let weyl_of_json = function
  | `List [ a; b; c ] ->
      (float_of_json a, float_of_json b, float_of_json c)
  | _ -> assert_failure "weyl must be a three-number array"

let approx ~tolerance a b = abs_float (a -. b) <= tolerance

let contains text needle =
  let text_length = String.length text in
  let needle_length = String.length needle in
  let rec scan index =
    if needle_length = 0 then true
    else if index + needle_length > text_length then false
    else if String.sub text index needle_length = needle then true
    else scan (index + 1)
  in
  scan 0

let controls_of_json json =
  let fields = assoc json in
  let mhz name =
    Ashn_model.angular_from_cyclic_mhz (float_field name fields)
  in
  Ashn_model.controls
    ~detuning:(mhz "detuning_over_2pi_mhz")
    ~omega2:(mhz "omega2_over_2pi_mhz")
    ~exchange:(mhz "exchange_over_2pi_mhz")
    ~omega1:(mhz "omega1_over_2pi_mhz")
    ~duration_ns:(float_field "duration_ns" fields)
    ()

let model_tolerances data =
  let fields = assoc data in
  let tols = assoc (field "model_tolerances" fields) in
  fun name -> float_field name tols

let assert_matrix_equal ~tolerance ~name actual expected =
  assert_bool
    (Printf.sprintf "%s: matrix differs (max abs tolerance %.3g)" name tolerance)
    (Compilation.matrix_equal ~tolerance actual expected)

let assert_weyl_equal ~tolerance ~name (a, b, c) (wa, wb, wc) =
  assert_bool
    (Printf.sprintf
       "%s: weyl [%.12g, %.12g, %.12g] expected [%.12g, %.12g, %.12g]" name a b
       c wa wb wc)
    (approx ~tolerance a wa && approx ~tolerance b wb
   && approx ~tolerance c wc)

let expected_invalid_argument ~name ~needle thunk =
  match thunk () with
  | () ->
      assert_failure
        (Printf.sprintf "%s: expected Invalid_argument containing %S" name needle)
  | exception Invalid_argument message ->
      assert_bool
        (Printf.sprintf "%s: error %S does not contain %S" name message needle)
        (contains message needle)

let test_conventions_and_constants _ =
  let data = fixture () in
  let fields = assoc data in
  let conventions = assoc (field "conventions" fields) in
  assert_equal "qubit0_left_tensor_qubit1_right"
    (string_field "tensor_order" conventions);
  assert_equal "2*pi*GHz (rad/ns)" (string_field "angular_units" conventions);
  assert_equal "U(tau) = exp(-i H tau)"
    (string_field "evolution" conventions);
  assert_equal "suqu.ashn.v1" (string_field "schema" fields);
  assert_bool "pi/4 angular_from_cyclic_mhz"
    (approx ~tolerance:1e-15
       (Ashn_model.angular_from_cyclic_mhz 125.0)
       (Float.pi /. 4.0));
  assert_bool "2 GHz angular conversion"
    (approx ~tolerance:1e-15
       (Ashn_model.angular_from_cyclic_ghz 2.0)
       (4.0 *. Float.pi));
  let b_gate = assoc (field "b_gate" fields) in
  assert_bool "B ratio constant"
    (approx ~tolerance:1e-15 (float_field "omega_over_exchange" b_gate)
       Ashn_model.b_omega_over_exchange);
  let target = weyl_of_json (field "weyl_target" b_gate) in
  assert_weyl_equal ~tolerance:1e-15 ~name:"B weyl target" target
    Ashn_model.b_weyl_target;
  let paper = assoc (field "paper_reference" b_gate) in
  assert_bool "paper g/2pi constant"
    (approx ~tolerance:1e-15
       (float_field "exchange_over_2pi_mhz" paper *. 1.0e-3)
       Ashn_model.paper_exchange_over_2pi_ghz);
  assert_bool "paper B duration constant"
    (approx ~tolerance:1e-15
       (float_field "duration_ns" paper)
       Ashn_model.paper_b_duration_ns);
  let truncation = assoc (field "truncation" fields) in
  (match field "supported_levels" truncation with
  | `List [ `Int q0; `Int q1 ] ->
      let s0, s1 = Ashn_model.supported_levels in
      assert_equal ~msg:"supported_levels q0" q0 s0;
      assert_equal ~msg:"supported_levels q1" q1 s1
  | _ -> assert_failure "supported_levels must be [q0,q1]")

let test_hamiltonian_samples _ =
  let data = fixture () in
  let fields = assoc data in
  let tolerance = model_tolerances data "hamiltonian_abs" in
  let samples = list_field "hamiltonian_samples" fields in
  List.iter
    (fun sample ->
      let case = assoc sample in
      let name = string_field "name" case in
      let controls = controls_of_json (field "controls" case) in
      let expected = matrix_of_json (field "matrix" case) in
      let actual = Ashn_model.effective_hamiltonian controls in
      assert_matrix_equal ~tolerance ~name:("hamiltonian:" ^ name) actual
        expected)
    samples

let test_b_gate_propagators _ =
  let data = fixture () in
  let fields = assoc data in
  let tolerance = model_tolerances data "propagator_abs" in
  let weyl_tolerance = model_tolerances data "weyl_coord_abs" in
  let target_tolerance = model_tolerances data "b_weyl_target_abs" in
  let b_gate = assoc (field "b_gate" fields) in
  let target = weyl_of_json (field "weyl_target" b_gate) in
  let cases = list_field "cases" b_gate in
  let reference_prop = ref None in
  List.iter
    (fun item ->
      let case = assoc item in
      let name = string_field "name" case in
      let controls = controls_of_json (field "controls" case) in
      Ashn_model.validate_b_point controls;
      let propagator = Ashn_model.propagator controls in
      let expected_propagator = matrix_of_json (field "propagator" case) in
      assert_matrix_equal ~tolerance
        ~name:("B propagator:" ^ name)
        propagator expected_propagator;
      let kak = Kak.decompose ~tolerance:1e-10 propagator in
      let expected_weyl = weyl_of_json (field "weyl_reference" case) in
      assert_weyl_equal ~tolerance:weyl_tolerance
        ~name:("B weyl:" ^ name)
        (kak.weyl.a, kak.weyl.b, kak.weyl.c)
        expected_weyl;
      assert_bool (name ^ ": reconstructs")
        (Compilation.matrix_equal_up_to_global_phase ~tolerance:1e-8 propagator
           (Kak.reconstruct kak));
      let target_a, target_b, target_c = target in
      let deviation =
        List.fold_left max 0.0
          [
            abs_float (kak.weyl.a -. target_a);
            abs_float (kak.weyl.b -. target_b);
            abs_float (kak.weyl.c -. target_c);
          ]
      in
      assert_bool
        (Printf.sprintf "%s: deviation %.3g exceeds B tolerance %.3g" name
           deviation target_tolerance)
        (deviation <= target_tolerance);
      (match !reference_prop with
      | None -> reference_prop := Some propagator
      | Some first ->
          assert_matrix_equal ~tolerance ~name:("B scaling invariance:" ^ name)
            propagator first))
    cases;
  let b_controls =
    Ashn_model.b_controls
      ~exchange:
        (Ashn_model.angular_from_cyclic_ghz
           Ashn_model.paper_exchange_over_2pi_ghz)
      ~duration_ns:Ashn_model.paper_b_duration_ns ()
  in
  Ashn_model.validate_b_point b_controls;
  assert_bool "B controls ratio"
    (approx ~tolerance:1e-15 b_controls.omega1
       (Ashn_model.b_omega_over_exchange *. b_controls.exchange));
  assert_bool "B angle g*tau"
    (approx ~tolerance:1e-12 (Ashn_model.angle_of_controls b_controls)
       (Float.pi /. 2.0))

let test_table_controls _ =
  let data = fixture () in
  let fields = assoc data in
  let tolerance = model_tolerances data "propagator_abs" in
  let weyl_tolerance = model_tolerances data "weyl_coord_abs" in
  let reconstruction_tolerance = model_tolerances data "weyl_reconstruction_abs" in
  let paper_tolerance = model_tolerances data "table_paper_weyl_abs" in
  let cases = list_field "table_controls" fields in
  assert_bool "table controls nonempty" (cases <> []);
  List.iter
    (fun item ->
      let case = assoc item in
      let name = string_field "name" case in
      let controls = controls_of_json (field "controls" case) in
      Ashn_model.validate_controls controls;
      let propagator = Ashn_model.propagator controls in
      let expected_propagator = matrix_of_json (field "propagator" case) in
      assert_matrix_equal ~tolerance ~name:("table propagator:" ^ name)
        propagator expected_propagator;
      let kak = Kak.decompose ~tolerance:1e-10 propagator in
      let expected_weyl = weyl_of_json (field "weyl_reference" case) in
      assert_weyl_equal ~tolerance:weyl_tolerance ~name:("table weyl:" ^ name)
        (kak.weyl.a, kak.weyl.b, kak.weyl.c)
        expected_weyl;
      let reconstruction_error =
        ref
          (Compilation.matrix_equal_up_to_global_phase
             ~tolerance:reconstruction_tolerance propagator
             (Kak.reconstruct kak))
      in
      assert_bool (name ^ ": KAK reconstructs physical propagator")
        !reconstruction_error;
      let paper_a, paper_b, paper_c = weyl_of_json (field "paper_weyl" case) in
      let paper_error =
        List.fold_left max 0.0
          [
            abs_float (kak.weyl.a -. paper_a);
            abs_float (kak.weyl.b -. paper_b);
            abs_float (abs_float kak.weyl.c -. abs_float paper_c);
          ]
      in
      assert_bool
        (Printf.sprintf "%s: paper target error %.3g exceeds %.3g" name
           paper_error paper_tolerance)
        (paper_error <= paper_tolerance);
      if name = "b_table_theory" then Ashn_model.validate_b_point controls)
    cases

let test_lab_rotating _ =
  let data = fixture () in
  let fields = assoc data in
  let tolerance = model_tolerances data "propagator_abs" in
  let lab_tolerance = model_tolerances data "lab_propagator_abs" in
  let ham_tolerance = model_tolerances data "hamiltonian_abs" in
  let laboratory = assoc (field "laboratory" fields) in
  let agreement_tolerance = float_field "agreement_tolerance" laboratory in
  let cases = list_field "cases" laboratory in
  assert_bool "lab cases nonempty" (cases <> []);
  List.iter
    (fun item ->
      let case = assoc item in
      let name = string_field "name" case in
      let controls = controls_of_json (field "controls" case) in
      let carrier_angular =
        Ashn_model.angular_from_cyclic_ghz
          (float_field "carrier_over_2pi_ghz" case)
      in
      assert_bool (name ^ ": fixture integration agreement")
        (float_field "agreement_error" case <= agreement_tolerance);
      let rotating = Ashn_model.propagator controls in
      assert_matrix_equal ~tolerance ~name:("lab rotating:" ^ name) rotating
        (matrix_of_json (field "rotating_propagator" case));
      let lab = Ashn_model.lab_propagator controls ~carrier_angular in
      assert_matrix_equal ~tolerance:lab_tolerance ~name:("lab direct:" ^ name)
        lab
        (matrix_of_json (field "lab_propagator" case));
      assert_matrix_equal ~tolerance:lab_tolerance
        ~name:("lab from rotating:" ^ name)
        lab
        (matrix_of_json (field "lab_from_rotating" case));
      List.iter
        (fun sample_json ->
          let sample = assoc sample_json in
          let time_ns = float_field "time_ns" sample in
          let expected = matrix_of_json (field "matrix" sample) in
          let actual =
            Ashn_model.lab_hamiltonian controls ~carrier_angular ~time_ns
          in
          assert_matrix_equal ~tolerance:ham_tolerance
            ~name:(Printf.sprintf "%s: lab H(t=%.6g)" name time_ns)
            actual expected)
        (list_field "lab_hamiltonian_samples" case))
    cases

let test_truncation_and_leakage _ =
  let data = fixture () in
  let fields = assoc data in
  let truncation = assoc (field "truncation" fields) in
  let leakage = string_field "leakage_treatment" truncation in
  assert_bool "leakage treatment documented"
    (contains leakage "no leakage");
  Ashn_model.validate_levels ~q0:2 ~q1:2;
  List.iter
    (function
      | `List [ `Int q0; `Int q1 ] ->
          expected_invalid_argument
            ~name:(Printf.sprintf "unsupported truncation (%d,%d)" q0 q1)
            ~needle:"unsupported truncation"
            (fun () -> Ashn_model.validate_levels ~q0 ~q1)
      | _ -> assert_failure "unsupported_examples entry must be [q0,q1]")
    (list_field "unsupported_examples" truncation)

let test_rejections _ =
  let data = fixture () in
  let fields = assoc data in
  let cases = list_field "rejections" fields in
  assert_bool "rejections nonempty" (cases <> []);
  List.iter
    (fun item ->
      let case = assoc item in
      let name = string_field "name" case in
      let needle = string_field "message" case in
      match string_field "kind" case with
      | "levels" ->
          let q0 = int_of_float (float_field "q0" case) in
          let q1 = int_of_float (float_field "q1" case) in
          expected_invalid_argument ~name ~needle (fun () ->
              Ashn_model.validate_levels ~q0 ~q1)
      | "controls" ->
          let controls = controls_of_json (field "controls" case) in
          expected_invalid_argument ~name ~needle (fun () ->
              Ashn_model.validate_controls controls)
      | "b_point" ->
          let controls = controls_of_json (field "controls" case) in
          expected_invalid_argument ~name ~needle (fun () ->
              Ashn_model.validate_b_point controls)
      | kind -> assert_failure ("unknown rejection kind " ^ kind))
    cases

let suite =
  "p106_ashn_model"
  >::: [
         "conventions_and_constants" >:: test_conventions_and_constants;
         "hamiltonian_samples" >:: test_hamiltonian_samples;
         "b_gate_propagators" >:: test_b_gate_propagators;
         "table_controls" >:: test_table_controls;
         "lab_rotating" >:: test_lab_rotating;
         "truncation_and_leakage" >:: test_truncation_and_leakage;
         "rejections" >:: test_rejections;
       ]

let () = run_test_tt_main suite
