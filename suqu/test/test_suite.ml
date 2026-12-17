open OUnit2
open Suqu

let assert_float_equal ~eps expected actual =
  assert_bool
    (Printf.sprintf "expected %g, got %g" expected actual)
    (abs_float (expected -. actual) < eps)

let assert_matrix_equal ~eps expected actual =
  assert_equal (Array.length expected) (Array.length actual) ~printer:string_of_int ~msg:"matrix row count";
  for i = 0 to Array.length expected - 1 do
    assert_equal (Array.length expected.(i)) (Array.length actual.(i)) ~printer:string_of_int ~msg:"matrix col count";
    for j = 0 to Array.length expected.(i) - 1 do
      assert_float_equal ~eps expected.(i).(j) actual.(i).(j)
    done
  done

let test_build_retain_nodes _ =
  assert_equal [0; 1] (Circuit.build_retain_nodes [1; 1]);
  assert_equal [0; 2] (Circuit.build_retain_nodes [2; 1]);
  assert_equal [0; 2; 3] (Circuit.build_retain_nodes [2; 1; 1])

let test_assemble_s_matrix _ =
  let s = Circuit.assemble_s_matrix [2; 1] in
  let expected = [|
    [| 1.0; -1.0; 0.0 |];
    [| 1.0; 1.0; 0.0 |];
    [| 0.0; 0.0; 1.0 |]
  |] in
  assert_matrix_equal ~eps:1e-12 expected s

let test_convert_resistance_to_ej0 _ =
  let ej0 = Circuit.convert_resistance_to_ej0 1000.0 in
  assert_float_equal ~eps:1e-35 9.214967397312694e-23 ej0

let test_convert_elements_single_node _ =
  let capac = [| [| 80e-15 |] |] in
  let induc = [| [| 1.2e-9 |] |] in
  let resis = [| [| 1000.0 |] |] in
  let s = Circuit.assemble_s_matrix [1] in
  let retain = Circuit.build_retain_nodes [1] in
  let maxwell, ec, el, ej =
    Circuit.convert_elements_to_energy_matrices capac induc resis s retain [|1|]
  in
  assert_matrix_equal ~eps:1e-14 [| [| 1.521334253617467 |] |] ec;
  assert_matrix_equal ~eps:1e-10 [| [| 855.8824796307625 |] |] el;
  assert_matrix_equal ~eps:1e-10 [| [| 873.8112704245069 |] |] ej;
  assert_matrix_equal ~eps:1e-25 [| [| 80e-15 |] |] maxwell.capac;
  assert_matrix_equal ~eps:1e-10 [| [| 833333333.3333334 |] |] maxwell.induc

let test_convert_elements_transmon _ =
  let cj = 3e-15 in
  let csh = 80e-15 in
  let lj = 1.2e-9 in
  let capac = [|
    [| csh; cj |];
    [| cj; csh |]
  |] in
  let induc = [|
    [| 1e20; lj |];
    [| lj; 1e20 |]
  |] in
  let resis = [|
    [| 1e20; 1000.0 |];
    [| 1000.0; 1e20 |]
  |] in
  let s = Circuit.assemble_s_matrix [2] in
  let retain = Circuit.build_retain_nodes [2] in
  let _maxwell, ec, el, ej =
    Circuit.convert_elements_to_energy_matrices capac induc resis s retain [|2|]
  in
  assert_equal 1 (Array.length ec) ~printer:string_of_int;
  assert_equal 1 (Array.length ec.(0)) ~printer:string_of_int;
  assert_bool "Ec positive" (ec.(0).(0) > 0.0);
  assert_bool "El positive" (el.(0).(0) > 0.0);
  assert_bool "Ej positive" (ej.(0).(0) > 0.0)

let test_transmon_effective_capacitance _ =
  let ec = [| [| 2.0 *. Float.pi *. 0.22 |] |] in
  let c = Circuit.transmon_effective_capacitance_from_ec ec in
  assert_float_equal ~eps:1e-25 8.804649693026873e-14 c

let test_convert_elements_mixed_nodes _ =
  let capac = [|
    [| 1.8; -0.25; -0.1 |];
    [| -0.25; 1.6; -0.15 |];
    [| -0.1; -0.15; 1.4 |];
  |] in
  let induc = [|
    [| 40.0; 90.0; 100.0 |];
    [| 90.0; 45.0; 95.0 |];
    [| 100.0; 95.0; 50.0 |];
  |] in
  let resis = [|
    [| 1e20; 11.0; 1e20 |];
    [| 11.0; 1e20; 12.0 |];
    [| 1e20; 12.0; 13.0 |];
  |] in
  let maxwell, ec, el, ej =
    Circuit.convert_elements_to_energy_matrices capac induc resis
      (Circuit.assemble_s_matrix [2; 1]) [0; 2] [| 2; 1 |]
  in
  assert_matrix_equal ~eps:1e-13
    [| [| 1.45; 0.25; 0.1 |]; [| 0.25; 1.2; 0.15 |]; [| 0.1; 0.15; 1.15 |] |]
    maxwell.capac;
  assert_matrix_equal ~eps:1e-14
    [|
      [| 0.04611111111111112; -0.011111111111111112; -0.01 |];
      [| -0.011111111111111112; 0.043859649122807015; -0.010526315789473684 |];
      [| -0.01; -0.010526315789473684; 0.04052631578947369 |];
    |] maxwell.induc;
  assert_matrix_equal ~eps:1e-24
    [|
      [| 2.2900422591451087e-13; 7.0759732726393786e-15 |];
      [| 7.075973272639377e-15; 1.0790859240775057e-13 |];
    |] ec;
  assert_matrix_equal ~eps:1e-20
    [|
      [| 2.8807202406519625e-08; 2.7027867777813656e-10 |];
      [| 2.7027867777813656e-10; 4.162291637783289e-08 |];
    |] el;
  assert_matrix_equal ~eps:1e-9
    [| [| 79437.38822040972; 0.0 |]; [| 0.0; 67216.25157111592 |] |] ej

let test_flux_and_ratio_projection _ =
  let full = [|
    [| 0.11; 9.0; 8.0; 7.0 |];
    [| 6.0; 0.0; 0.22; 5.0 |];
    [| 4.0; 0.22; 3.0; 2.0 |];
    [| 1.0; 1.0; 1.0; 0.33 |];
  |] in
  let expected =
    [| [| 0.11; 0.0; 0.0 |]; [| 0.0; 0.22; 0.0 |]; [| 0.0; 0.0; 0.33 |] |]
  in
  (match Circuit.project_transformed_flux (Matrix full) [| 1; 2; 1 |] [0; 1; 3] with
   | Matrix projected -> assert_matrix_equal ~eps:1e-14 expected projected
   | _ -> assert_failure "matrix flux must project to a matrix");
  (match Circuit.project_transformed_flux (Scalar 0.44) [| 1; 2; 1 |] [0; 1; 3] with
   | Vector projected -> assert_equal [| 0.44; 0.44; 0.44 |] projected
   | _ -> assert_failure "scalar flux must broadcast to a vector");
  (match Circuit.project_transformed_junction_ratio
           (Matrix (Array.map Array.copy full)) [| 1; 2; 1 |] [0; 1; 3] with
   | Matrix projected -> assert_matrix_equal ~eps:1e-14 expected projected
   | _ -> assert_failure "matrix junction ratio must project to a matrix");
  let vector = [| 1.1; 1.2; 1.3 |] in
  match Circuit.project_transformed_junction_ratio (Vector vector) [| 1; 2; 1 |] [0; 1; 3] with
  | Vector projected -> assert_equal vector projected
  | _ -> assert_failure "vector junction ratio must remain a vector"

let test_transformed_input_of_spec _ =
  (match Circuit.transformed_input_of_spec ~structure:[| 1; 2; 1 |] [| [| 0.125 |] |] with
   | Scalar value -> assert_float_equal ~eps:1e-14 0.125 value
   | _ -> assert_failure "one scalar matrix entry denotes a scalar specification");
  (match Circuit.transformed_input_of_spec ~structure:[| 1; 2 |] [| [| 0.1; 0.2 |] |] with
   | Vector values -> assert_equal [| 0.1; 0.2 |] values
   | _ -> assert_failure "a single multi-value row denotes a vector");
  match Circuit.transformed_input_of_spec ~structure:[| 1; 1 |] [| [| 0.1; 0.2 |]; [| 0.2; 0.3 |] |] with
  | Matrix values -> assert_matrix_equal ~eps:1e-14
      [| [| 0.1; 0.2 |]; [| 0.2; 0.3 |] |] values
  | _ -> assert_failure "multi-row input denotes a matrix"

let test_projection_rejects_invalid_layout _ =
  let full = [| [| 0.1; 0.2 |]; [| 0.2; 0.3 |] |] in
  assert_raises (Invalid_argument "projection: floating structure needs a paired node")
    (fun () -> Circuit.project_transformed_flux (Matrix full) [| 2 |] [1] |> ignore);
  assert_raises (Invalid_argument "projection: structure and retained-node counts differ")
    (fun () -> Circuit.project_transformed_junction_ratio (Matrix full) [| 1; 1 |] [0] |> ignore)

let test_fractional_drive_couplings _ =
  let ec = [| [| 2.0 *. Float.pi *. 0.22 |] |] in
  let t1 = Circuit.estimate_drive_line_t1_ns
      ~qubit_frequency_ghz:5.2 ~couple_term:(Coupling (Some 2.5e-15))
      ~couple_type:"capac" ~ec () in
  assert_float_equal ~eps:1e-10 263.938582340713 t1;
  let t1 = Circuit.estimate_drive_line_t1_ns
      ~qubit_frequency_ghz:5.2 ~couple_term:(Coupling (Some 12e-15))
      ~couple_type:"induc" ~ec () in
  assert_float_equal ~eps:1e-3 3460689081.2329874 t1

let test_mixed_drive_couplings _ =
  let ec = [| [| 2.0 *. Float.pi *. 0.22 |] |] in
  let induc = Some 12e-15 and capac = Some 2.5e-15 in
  List.iter (fun couple_type ->
    let t1 = Circuit.estimate_drive_line_t1_ns
        ~qubit_frequency_ghz:5.2 ~couple_term:(Coupling_pair (induc, capac))
        ~couple_type ~ec () in
    assert_float_equal ~eps:1e-10 263.93856221074225 t1)
    ["inducap"; "ind_cap"];
  let t1 = Circuit.estimate_drive_line_t1_ns
      ~qubit_frequency_ghz:5.2 ~couple_term:(Coupling_pair (capac, induc))
      ~couple_type:"capacinduc" ~ec () in
  assert_float_equal ~eps:1e-10 263.93856221074225 t1;
  let t1 = Circuit.estimate_drive_line_t1_ns
      ~qubit_frequency_ghz:5.2 ~couple_term:(Coupling None)
      ~couple_type:"capac" ~ec () in
  assert_equal infinity t1

let test_waveform_envelopes _ =
  let open Suqu.Waveform in
  let time_points = Array.init 20 float_of_int in
  let base = { default_envelope with duration = 20.0; peak_amp = 1.0; sigma = Some 2.5 } in
  let re_of env = Array.map (fun (_, c) -> c.Suqu.Ir.re) (sample env time_points) in
  (* Values cross-checked against pysuqu WaveformGenerator._generate_baseband. *)
  let gauss = re_of { base with shape = Gaussian } in
  assert_float_equal ~eps:1e-6 0.000335 gauss.(0);
  assert_float_equal ~eps:1e-6 1.0 gauss.(10);
  let cosine = re_of { base with shape = Cosine } in
  assert_float_equal ~eps:1e-6 0.0 cosine.(0);
  assert_float_equal ~eps:1e-6 0.5 cosine.(5);
  assert_float_equal ~eps:1e-6 1.0 cosine.(10);
  let square = re_of { base with shape = Square } in
  assert_float_equal ~eps:1e-12 1.0 square.(7);
  let triangle = re_of { base with shape = Triangle } in
  assert_float_equal ~eps:1e-6 0.7 triangle.(7);
  (* DRAG adds a quadrature derivative term. *)
  let drag = sample { base with shape = Gaussian; drag_coeff = 0.5 } time_points in
  let im = Array.map (fun (_, c) -> c.Suqu.Ir.im) drag in
  assert_float_equal ~eps:1e-6 (-0.002397) im.(0);
  assert_float_equal ~eps:1e-6 (-0.221903) im.(5)

let test_hamiltonian_scaling_and_truncation _ =
  let spec : Ast.circuit_spec =
    {
      structure_index = [1];
      capacitance = [| [| 80e-15 |] |];
      inductance = [| [| 1e20 |] |];
      resistance = [| [| 10000.0 |] |];
      flux = [| [| 0.125 |] |];
      trunc_ener_level = [3];
      junc_ratio = [| [| 1.2 |] |];
    }
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let result = Hamiltonian.build ~store_intermediates:true model in
  assert_equal [11] result.workspace_nlevel;
  assert_float_equal ~eps:1e-12 2.2699772726279663 result.ns_scale.(0);
  assert_float_equal ~eps:1e-12 0.4405330450037035 result.phi_scale.(0);
  assert_bool "final Hamiltonian must be truncated"
    (List.exists (function
       | Ir.Truncate { old_nlevel = [11]; new_nlevel = [3]; _ } -> true
       | _ -> false) result.program.Ir.ops);
  let expected_positive_eighth = model.ej.(0).(0) /. 40320.0 in
  let operations = Array.of_list result.program.Ir.ops in
  let rec has_signed_eighth index =
    if index + 1 >= Array.length operations then false
    else
      match (operations.(index), operations.(index + 1)) with
      | Ir.Scale { operand = eighth_power; factor = coefficient },
        Ir.Scale { operand; factor = negation } ->
          (abs_float (coefficient.re -. expected_positive_eighth) < 1e-12
          && negation.re = -1.0 && negation.im = 0.0 && operand = index
          && eighth_power >= 0)
          || has_signed_eighth (index + 1)
      | _ -> has_signed_eighth (index + 1)
  in
  assert_bool "full cosine eighth power and negative sign must be present"
    (has_signed_eighth 0);
  assert_bool "stored final matrix must have explicit energy units"
    (List.exists (function
       | Ir.StoreResult { label = "hamiltonian_2pi_GHz"; _ } -> true
       | _ -> false) result.program.Ir.ops);
  let spectrum_program = (Hamiltonian.build ~spectrum:true model).program in
  assert_bool "spectrum mode must diagonalize the truncated Hamiltonian operand"
    (List.exists (function Ir.DiagonalizeOperand { matrix = _ } -> true | _ -> false)
       spectrum_program.Ir.ops);
  assert_bool "spectrum mode must store analysis"
    (List.exists (function
       | Ir.StoreResult { label = "analysis"; _ } -> true
       | _ -> false) spectrum_program.Ir.ops)

let test_hamiltonian_rejects_invalid_model _ =
  let base : Hamiltonian.t =
    {
      nlevel = [2];
      charges = [| 0.0 |];
      ec = [| [| 0.2 |] |];
      el = [| [| 1.0 |] |];
      ej = [| [| 10.0 |] |];
    }
  in
  assert_raises (Invalid_argument "Hamiltonian requires positive diagonal Ec")
    (fun () -> Hamiltonian.build { base with ec = [| [| 0.0 |] |] } |> ignore);
  assert_raises (Invalid_argument "Hamiltonian charges must have one entry per mode")
    (fun () -> Hamiltonian.build { base with charges = [| 0.0; 0.1 |] } |> ignore);
  assert_raises (Invalid_argument "Hamiltonian nlevel must be positive")
    (fun () -> Hamiltonian.build { base with nlevel = [0] } |> ignore)

let test_parameterized_rebuild_isolation _ =
  let base : Ast.circuit_spec =
    {
      structure_index = [1];
      capacitance = [| [| 80e-15 |] |];
      inductance = [| [| 1.2e-9 |] |];
      resistance = [| [| 1000.0 |] |];
      flux = [| [| 0.0 |] |];
      trunc_ener_level = [3];
      junc_ratio = [| [| 1.2 |] |];
    }
  in
  let workflow = Parameterized.make base in
  let first = Parameterized.snapshot workflow in
  let original_ec = Array.map Array.copy first.ec in
  let second = Parameterized.rebuild_flux workflow (Circuit.Scalar 0.125) in
  assert_equal 1 (Parameterized.rebuild_count workflow);
  assert_bool "flux rebuild must change Ej" (first.ej.(0).(0) <> second.ej.(0).(0));
  assert_matrix_equal ~eps:1e-20 original_ec second.ec;
  assert_matrix_equal ~eps:1e-20 original_ec first.ec;
  let saved_ej = second.ej.(0).(0) in
  second.ej.(0).(0) <- -1.0;
  let copied = Parameterized.snapshot workflow in
  assert_bool "snapshots must not alias current matrices" (copied.ej.(0).(0) = saved_ej);
  let old_current = Parameterized.current_spec workflow in
  let invalid = { Parameterized.empty_patch with capac = Some [| [| 1.0; 2.0 |] |] } in
  (match Parameterized.rebuild workflow invalid with
   | _ -> assert_failure "invalid patch should be rejected"
   | exception Invalid_argument _ -> ());
  assert_equal 1 (Parameterized.rebuild_count workflow);
  assert_equal old_current (Parameterized.current_spec workflow);
  let capac_patch = { Parameterized.empty_patch with capac = Some [| [| 90e-15 |] |] } in
  let third = Parameterized.rebuild workflow capac_patch in
  assert_equal 2 (Parameterized.rebuild_count workflow);
  assert_bool "element rebuild must change Ec" (third.ec.(0).(0) <> second.ec.(0).(0));
  assert_bool "element rebuild must retain updated flux"
    (third.spec.flux = [| [| 0.125 |] |])

let test_ir_roundtrip _ =
  let open Ir in
  let p =
    {
      ops =
        [
          Diagonalize
            {
              matrix =
                [|
                  [| complex 1.0 0.25; real 0.0 |];
                  [| real 0.0; real 2.0 |];
                |];
            };
          BuildOperator { kind = Charge; nlevel = [3; 11]; qubit_index = 0 };
          Identity { nlevel = [2; 3] };
          KroneckerProduct { operands = [1; 2] };
          Matmul { operands = [3; 3] };
          Scale { operand = 4; factor = imaginary (-0.5) };
          Add { operands = [4; 5] };
          Truncate { operand = 6; old_nlevel = [11; 12]; new_nlevel = [3; 4] };
          Expectation { state = 7; operator = 1 };
          StoreResult { label = "energy_2pi_GHz"; operand = 8 };
        ];
    }
  in
  let p' = Ir.of_string (Ir.to_string p) in
  assert_equal p p'

let test_ir_legacy_real_matrix _ =
  let program = Ir.of_string
      "{\"version\":1,\"operations\":[{\"op\":\"diagonalize\",\"index\":0,\"matrix\":[[1,0],[0,2]]}]}"
  in
  match program.Ir.ops with
  | [ Ir.Diagonalize { matrix } ] ->
      assert_equal (Ir.real 2.0) matrix.(1).(1)
  | _ -> assert_failure "legacy real diagonalize operation did not parse"

let test_ir_evolve_samples_roundtrip _ =
  let open Ir in
  let program =
    {
      ops =
        [
          Evolve
            {
              static_hamiltonian = Some [| [| real 1.0 |] |];
              static_hamiltonian_operand = None;
              drive_operators = [ [| [| complex 0.0 (-1.0) |] |] ];
              drive_operands = [];
              drive_samples = [ [ real 0.0; complex 0.5 0.25 ] ];
              time_points = [| 0.0; 10.0 |];
              initial_state = Some [| real 1.0 |];
              initial_state_operand = None;
              collapse_operators = [ [| [| real 0.0; real 1.0 |]; [| real 0.0; real 0.0 |] |] ];
              collapse_operands = [];
            };
          StoreResult { label = "driven_state"; operand = 0 };
        ];
    }
  in
  assert_equal program (Ir.of_string (Ir.to_string program))

let test_ir_rejects_invalid_contract _ =
  let expect_parse_error json =
    match Ir.of_string json with
    | _ -> assert_failure ("expected IR parse error for " ^ json)
    | exception Ir.Parse_error _ -> ()
  in
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"diagonalize\",\"matrix\":[[1]]}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"add\",\"index\":0,\"operands\":[0]}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[0]}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[3]},\
     {\"op\":\"truncate\",\"index\":1,\"operand\":0,\"old_nlevel\":[3],\"new_nlevel\":[4]}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"diagonalize\",\"index\":0}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"scale\",\"index\":0,\"operand\":0,\"factor\":{\"re\":1}}]}";
  let duplicate_labels =
    {
      Ir.ops =
        [
          Ir.Identity { nlevel = [1] };
          Ir.StoreResult { label = "result"; operand = 0 };
          Ir.StoreResult { label = "result"; operand = 0 };
        ];
    }
  in
  (match Ir.to_string duplicate_labels with
   | _ -> assert_failure "duplicate result labels must be rejected"
   | exception Ir.Parse_error _ -> ())

let test_ir_frame_operations_roundtrip _ =
  let open Ir in
  let matrix = [| [| complex 1.0 0.0; complex 0.5 0.5 |]; [| complex 0.5 (-0.5); complex 2.0 0.0 |] |] in
  let ket = [| real 1.0; complex 0.0 0.0 |] in
  let program =
    {
      ops =
        [
          Diagonalize { matrix };
          Eigenvectors { spectrum = 0 };
          Eigenvalues { spectrum = 0 };
          Adjoint { operand = 1 };
          Band { operand = 1; offset = 1 };
          ApplyMatrix { operator = 3; vector = ket };
          Evolve
            {
              static_hamiltonian = Some matrix;
              static_hamiltonian_operand = None;
              drive_operators = [];
              drive_operands = [];
              drive_samples = [];
              time_points = [| 0.0; 1.0 |];
              initial_state = None;
              initial_state_operand = Some 5;
              collapse_operators = [];
              collapse_operands = [];
            };
          GateFidelity
            {
              static_hamiltonian_operand = 0;
              drive_operand = 1;
              drive_samples = [ real 0.0; real 0.0 ];
              time_points = [| 0.0; 1.0 |];
              basis = [||];
              basis_operands = [ 5; 5 ];
              target_unitary = matrix;
              phase_shift_rad = 0.0;
            };
          StoreResult { label = "ket"; operand = 5 };
        ];
    }
  in
  assert_equal program (Ir.of_string (Ir.to_string program));
  let expect_parse_error json =
    match Ir.of_string json with
    | _ -> assert_failure ("expected IR parse error for " ^ json)
    | exception Ir.Parse_error _ -> ()
  in
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"apply_matrix\",\"index\":0,\
     \"operator\":0,\"vector\":[1]}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"literal_matrix\",\"index\":0,\"matrix\":[[1]]},\
     {\"op\":\"apply_matrix\",\"index\":1,\"operator\":0,\"vector\":[1]},\
     {\"op\":\"evolve\",\"index\":2,\"static_hamiltonian\":[[1]],\"drive_operators\":[],\
     \"drive_samples\":[],\"time_points\":[0,1],\"initial_state\":[1],\
     \"initial_state_operand\":1}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"literal_matrix\",\"index\":0,\"matrix\":[[0,0],[0,0]]},\
     {\"op\":\"literal_matrix\",\"index\":1,\"matrix\":[[0,1],[1,0]]},\
     {\"op\":\"gate_fidelity\",\"index\":2,\"static_hamiltonian_operand\":0,\
     \"drive_operand\":1,\"drive_samples\":[[0,0]],\"time_points\":[0,1],\
     \"basis\":[[1,0],[0,1]],\"basis_operands\":[0,0],\
     \"target_unitary\":[[1,0],[0,1]],\"phase_shift_rad\":0}]}";
  expect_parse_error
    "{\"version\":1,\"operations\":[{\"op\":\"literal_matrix\",\"index\":0,\"matrix\":[[0,0],[0,0]]},\
     {\"op\":\"literal_matrix\",\"index\":1,\"matrix\":[[0,1],[1,0]]},\
     {\"op\":\"gate_fidelity\",\"index\":2,\"static_hamiltonian_operand\":0,\
     \"drive_operand\":1,\"drive_samples\":[[0,0]],\"time_points\":[0,1],\
     \"basis\":[],\"basis_operands\":[0],\
     \"target_unitary\":[[1,0],[0,1]],\"phase_shift_rad\":0}]}"

let test_backend_capabilities _ =
  let open Backend_capabilities in
  assert_equal "cpu-eigen" (for_target "cpu").target_name;
  assert_equal 512 (for_target "cuda").max_ket_dim;
  (match for_target "tpu" with
   | _ -> assert_failure "unknown target must be rejected"
   | exception Invalid_argument _ -> ());
  let json =
    Yojson.Safe.from_string
      {|{"target_name":"test-gpu","max_batch_cases":4,"sm_count":170,"unknown_future_field":123}|}
  in
  let caps = with_json cuda_default json in
  assert_equal "test-gpu" caps.target_name;
  assert_equal 4 caps.max_batch_cases;
  assert_equal 512 caps.max_ket_dim;
  assert_equal (Some 170) caps.sm_count;
  assert_bool "supports evolve" (supports caps "evolve");
  (match with_json cuda_default (Yojson.Safe.from_string {|{"max_ket_dim":0}|}) with
   | _ -> assert_failure "non-positive limit must be rejected"
   | exception Invalid_argument _ -> ());
  (match with_json cuda_default (Yojson.Safe.from_string {|{"ir_version":2}|}) with
   | _ -> assert_failure "unsupported IR version must be rejected"
   | exception Invalid_argument _ -> ())

let test_fuse_cse_and_labels _ =
  let prog factor =
    {
      Ir.ops =
        [
          Ir.BuildOperator { kind = Number; nlevel = [3]; qubit_index = 0 };
          Ir.Identity { nlevel = [3] };
          Ir.Scale { operand = 0; factor = Ir.real factor };
          Ir.StoreResult { label = "x"; operand = 2 };
        ];
    }
  in
  let fused = Fuse.fuse_programs [ ("a", prog (-0.0)); ("b", prog 0.0) ] in
  assert_equal 5 (List.length fused.Ir.ops);
  (match List.rev fused.Ir.ops with
   | Ir.StoreResult { label = "b/x"; operand = 2 } :: Ir.StoreResult { label = "a/x"; operand = 2 } :: _ ->
       ()
   | _ -> assert_failure "unexpected fused store_result labels");
  let unfused = Fuse.fuse_programs ~cse:false [ ("a", prog 1.0); ("b", prog 1.0) ] in
  assert_equal 8 (List.length unfused.Ir.ops);
  (match Fuse.fuse_programs [ ("a", { Ir.ops = [ Ir.LiteralMatrix { matrix = [| [| Ir.real nan |] |] } ] }) ] with
   | _ -> assert_failure "NaN literal must be rejected"
   | exception Invalid_argument _ -> ())

let grid_circuit_json () =
  `Assoc
    [
      ("structure_index", `List [ `Int 1 ]);
      ("capacitance", `List [ `List [ `Float 80e-15 ] ]);
      ("inductance", `List [ `List [ `Float 1.2e-9 ] ]);
      ("resistance", `List [ `List [ `Float 1000.0 ] ]);
      ("flux", `List [ `List [ `Float 0.125 ] ]);
      ("trunc_ener_level", `List [ `Int 3 ]);
      ("junc_ratio", `List [ `List [ `Float 1.0 ] ]);
    ]

let test_grid_compiler_expansion_and_chunking _ =
  let device name =
    `Assoc
      [
        ("name", `String name);
        ("circuit", grid_circuit_json ());
        ( "experiment",
          `Assoc
            [
              ("kind", `String "drive");
              ( "base",
                `Assoc
                  [
                    ("duration", `Float 10.0);
                    ("sample_dt", `Float 0.1);
                    ("shape", `String "cosine");
                    ("peak_amp", `Float 0.05);
                  ] );
              ("axes", `Assoc [ ("peak_amp", `List [ `Float 0.02; `Float 0.04; `Float 0.06 ]) ]);
              ("shots", `Int 2);
            ] );
      ]
  in
  let grid = `Assoc [ ("devices", `List [ device "q0"; device "q1" ]) ] in
  let caps = { Backend_capabilities.cuda_default with max_batch_cases = 5 } in
  let out = Grid_compiler.compile ~base_dir:"." ~capabilities:caps grid in
  assert_equal 12 out.branch_count;
  assert_equal 3 out.chunk_count;
  (match out.ir_json with
   | `Assoc fields -> (
       match List.assoc_opt "programs" fields with
       | Some (`List programs) ->
           assert_equal 3 (List.length programs);
           List.iter
             (fun p ->
               let ops = match p with `Assoc f -> (match List.assoc_opt "operations" f with Some (`List l) -> l | _ -> []) | _ -> [] in
               let build_ops =
                 List.fold_left
                   (fun acc -> function
                     | `Assoc f -> (match List.assoc_opt "op" f with Some (`String "build_operator") -> acc + 1 | _ -> acc)
                     | _ -> acc)
                   0 ops
               in
               assert_equal 5 build_ops)
             programs
       | _ -> assert_failure "expected multi-program envelope")
   | _ -> assert_failure "expected envelope object");
  (match out.manifest_json with
   | `Assoc fields -> (
       match List.assoc_opt "chunks" fields with
       | Some (`List [ `Assoc c0; `Assoc c1; `Assoc c2 ]) ->
           let count_results c = match List.assoc_opt "results" c with Some (`List r) -> List.length r | _ -> 0 in
           assert_equal (10, 10, 4)
             (count_results c0, count_results c1, count_results c2)
       | _ -> assert_failure "expected three manifest chunks")
   | _ -> assert_failure "expected manifest object");
  let strict_caps = { Backend_capabilities.cuda_default with max_ket_dim = 2 } in
  (match Grid_compiler.compile ~base_dir:"." ~capabilities:strict_caps ~strict:true grid with
   | _ -> assert_failure "strict target must reject d=3 > max_ket_dim=2"
   | exception Frontend.Input_error _ -> ());
  (* Distinct flux patches must produce distinct drive Hamiltonians, while
     repeated shots at the same patch must deduplicate via CSE. *)
  let patched =
    `Assoc
      [
        ( "devices",
          `List
            [
              `Assoc
                [
                  ("name", `String "q0");
                  ("circuit", grid_circuit_json ());
                  ( "patches",
                    `List
                      [
                        `Assoc [ ("flux", `List [ `List [ `Float 0.10 ] ]) ];
                        `Assoc [ ("flux", `List [ `List [ `Float 0.20 ] ]) ];
                      ] );
                  ( "experiment",
                    `Assoc
                      [
                        ("kind", `String "drive");
                        ( "base",
                          `Assoc
                            [
                              ("duration", `Float 10.0);
                              ("sample_dt", `Float 0.1);
                              ("peak_amp", `Float 0.05);
                            ] );
                        ("shots", `Int 2);
                      ] );
                ];
            ] );
      ]
  in
  let patched_out = Grid_compiler.compile ~base_dir:"." ~capabilities:Backend_capabilities.cuda_default patched in
  let evolve_count =
    match patched_out.ir_json with
    | `Assoc fields -> (
        match List.assoc_opt "operations" fields with
        | Some (`List ops) ->
            List.fold_left
              (fun acc -> function
                | `Assoc f -> (match List.assoc_opt "op" f with Some (`String "evolve") -> acc + 1 | _ -> acc)
                | _ -> acc)
              0 ops
        | Some _ | None -> 0)
    | _ -> 0
  in
  assert_equal 2 evolve_count

let carrier_test_spec : Ast.circuit_spec =
  {
    structure_index = [1];
    capacitance = [| [| 80e-15 |] |];
    inductance = [| [| 1e20 |] |];
    resistance = [| [| 10000.0 |] |];
    flux = [| [| 0.125 |] |];
    trunc_ener_level = [3];
    junc_ratio = [| [| 1.2 |] |];
  }

let expect_input_error thunk =
  match thunk () with
  | _ -> assert_failure "expected Frontend.Input_error"
  | exception Frontend.Input_error _ -> ()

let carrier_drive_json extra =
  `Assoc
    ([
       ("duration", `Float 1.0);
       ("sample_dt", `Float 0.01);
       ("shape", `String "square");
       ("peak_amp", `Float 0.4);
     ]
    @ extra)

type evolve_info = {
  static_operand : int option;
  drive_operands : int list;
  drive_samples : Ir.scalar list list;
  initial_state : Ir.vector option;
  initial_state_operand : int option;
}

type gate_info = {
  phase_shift_rad : float;
  basis : Ir.vector array;
  basis_operands : int list;
  drive_operand : int;
  drive_samples : Ir.scalar list;
}

let find_evolve program =
  List.find_map
    (function
      | Ir.Evolve evolve ->
          Some
            {
              static_operand = evolve.static_hamiltonian_operand;
              drive_operands = evolve.drive_operands;
              drive_samples = evolve.drive_samples;
              initial_state = evolve.initial_state;
              initial_state_operand = evolve.initial_state_operand;
            }
      | _ -> None)
    program.Ir.ops
  |> Option.get

let find_gate program =
  List.find_map
    (function
      | Ir.GateFidelity gate ->
          Some
            {
              phase_shift_rad = gate.phase_shift_rad;
              basis = gate.basis;
              basis_operands = gate.basis_operands;
              drive_operand = gate.drive_operand;
              drive_samples = gate.drive_samples;
            }
      | _ -> None)
    program.Ir.ops
  |> Option.get

let op_at program index = List.nth program.Ir.ops index

let assert_scalar_close ~eps expected actual =
  assert_float_equal ~eps expected.Ir.re actual.Ir.re;
  assert_float_equal ~eps expected.Ir.im actual.Ir.im

let test_carrier_frame_validation_and_baseband _ =
  let base = carrier_drive_json [] in
  let default_program = Frontend.compile_drive_json carrier_test_spec base in
  let explicit_program =
    Frontend.compile_drive_json carrier_test_spec
      (carrier_drive_json
         [ ("carrier_ghz", `Float 0.0); ("phase", `Float 0.0); ("frame", `String "lab") ])
  in
  assert_equal (Ir.to_string default_program) (Ir.to_string explicit_program)
    ~msg:"explicit lab/zero defaults must match omitted carrier fields byte-for-byte";
  let legacy = find_evolve default_program in
  assert_equal 1 (List.length legacy.drive_operands);
  assert_equal 1 (List.length legacy.drive_samples);
  let legacy_row = List.nth legacy.drive_samples 0 in
  assert_equal 101 (List.length legacy_row);
  assert_scalar_close ~eps:1e-14 (Ir.complex 0.4 0.0) (List.nth legacy_row 0);
  assert_equal None legacy.initial_state;
  expect_input_error (fun () ->
      ignore
        (Frontend.compile_drive_json carrier_test_spec
           (carrier_drive_json [ ("carrier_ghz", `Float (-1.0)) ])));
  expect_input_error (fun () ->
      ignore
        (Frontend.compile_drive_json carrier_test_spec
           (carrier_drive_json [ ("frame", `String "other") ])));
  expect_input_error (fun () ->
      ignore
        (Frontend.compile_drive_json carrier_test_spec
           (carrier_drive_json [ ("frame", `String "rotating"); ("carrier_ghz", `Float 0.0) ])));
  expect_input_error (fun () ->
      ignore
        (Frontend.compile_drive_json carrier_test_spec
           (carrier_drive_json [ ("carrier_ghz", `Float 10.0); ("frame", `String "lab") ])))

let test_carrier_lab_and_rotating_programs _ =
  let omega = 2.0 *. Float.pi *. 1.0 in
  let phi = 0.3 in
  let lab =
    Frontend.compile_drive_json carrier_test_spec
      (carrier_drive_json
         [ ("carrier_ghz", `Float 1.0); ("phase", `Float phi); ("frame", `String "lab") ])
  in
  let lab_evolve = find_evolve lab in
  assert_equal 1 (List.length lab_evolve.drive_operands);
  let lab_row = List.nth lab_evolve.drive_samples 0 in
  assert_equal 101 (List.length lab_row);
  List.iteri
    (fun i sample ->
      let t = float_of_int i *. 0.01 in
      let expected = 0.4 *. Float.cos (omega *. t +. phi) in
      assert_float_equal ~eps:1e-12 expected sample.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 sample.Ir.im)
    lab_row;
  let rotating =
    Frontend.compile_drive_json carrier_test_spec
      (carrier_drive_json
         [ ("carrier_ghz", `Float 1.0); ("phase", `Float phi); ("frame", `String "rotating") ])
  in
  let rotating_evolve = find_evolve rotating in
  assert_equal 2 (List.length rotating_evolve.drive_operands);
  assert_equal 2 (List.length rotating_evolve.drive_samples);
  let x_row = List.nth rotating_evolve.drive_samples 0 in
  let y_row = List.nth rotating_evolve.drive_samples 1 in
  assert_equal 101 (List.length x_row);
  assert_equal 101 (List.length y_row);
  List.iter
    (fun sample ->
      assert_float_equal ~eps:1e-12 (0.2 *. Float.cos phi) sample.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 sample.Ir.im)
    x_row;
  List.iter
    (fun sample ->
      assert_float_equal ~eps:1e-12 (-.0.2 *. Float.sin phi) sample.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 sample.Ir.im)
    y_row;
  let expected_initial = Array.init 3 (fun i -> Ir.real (if i = 0 then 1.0 else 0.0)) in
  assert_equal (Some expected_initial) rotating_evolve.initial_state;
  assert_equal None rotating_evolve.initial_state_operand;
  assert_bool "rotating static Hamiltonian is an emitted operand"
    (match rotating_evolve.static_operand with Some _ -> true | None -> false);
  assert_bool "rotating program uses diagonalize_operand"
    (List.exists (function Ir.DiagonalizeOperand _ -> true | _ -> false) rotating.Ir.ops);
  assert_bool "rotating program uses eigenvalues"
    (List.exists (function Ir.Eigenvalues _ -> true | _ -> false) rotating.Ir.ops);
  assert_bool "rotating program uses eigenvectors"
    (List.exists (function Ir.Eigenvectors _ -> true | _ -> false) rotating.Ir.ops);
  assert_bool "rotating program bands the transformed charge to +1"
    (List.exists
       (function Ir.Band { offset = 1; _ } -> true | _ -> false)
       rotating.Ir.ops);
  let expected_operator =
    List.find_map (function Ir.Expectation { operator; _ } -> Some operator | _ -> None)
      rotating.Ir.ops
    |> Option.get
  in
  assert_bool "rotating observable is transformed, not the raw number operator"
    (match op_at rotating expected_operator with Ir.Matmul _ -> true | _ -> false)

let test_carrier_rotating_drag _ =
  let duration = 2.0 in
  let dt = 0.01 in
  let peak = 0.7 in
  let drag = 0.5 in
  let phi = 0.7 in
  let json =
    `Assoc
      [
        ("duration", `Float duration);
        ("sample_dt", `Float dt);
        ("shape", `String "cosine");
        ("peak_amp", `Float peak);
        ("drag_coeff", `Float drag);
        ("carrier_ghz", `Float 1.0);
        ("phase", `Float phi);
        ("frame", `String "rotating");
      ]
  in
  let envelope : Waveform.envelope =
    {
      shape = Waveform.Cosine;
      duration;
      peak_amp = peak;
      sigma = None;
      drag_coeff = drag;
      anharmonicity = -0.25;
    }
  in
  let time_points = Array.init 201 (fun i -> float_of_int i *. dt) in
  let baseband = Waveform.samples envelope time_points in
  let program = Frontend.compile_drive_json carrier_test_spec json in
  let evolve = find_evolve program in
  let x_row = List.nth evolve.drive_samples 0 in
  let y_row = List.nth evolve.drive_samples 1 in
  List.iteri
    (fun i (_, z) ->
      let expected_x = 0.5 *. (z.Ir.re *. Float.cos phi -. z.Ir.im *. Float.sin phi) in
      let expected_y = -0.5 *. (z.Ir.re *. Float.sin phi +. z.Ir.im *. Float.cos phi) in
      let x = List.nth x_row i in
      let y = List.nth y_row i in
      assert_float_equal ~eps:1e-12 expected_x x.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 x.Ir.im;
      assert_float_equal ~eps:1e-12 expected_y y.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 y.Ir.im)
    (List.combine (Array.to_list time_points) (Array.to_list baseband))

let test_carrier_gate_programs _ =
  let gate_fields extra =
    carrier_drive_json
      ([
         ("f01_ghz", `Float 4.7);
         ("target_unitary", `List [ `List [ `Int 0; `Int 1 ]; `List [ `Int 1; `Int 0 ] ]);
         ("basis",
          `List
            [
              `List [ `Int 1; `Int 0; `Int 0 ];
              `List [ `Int 0; `Int 1; `Int 0 ];
            ]);
       ]
      @ extra)
  in
  let legacy =
    Frontend.compile_gate_json carrier_test_spec
      (gate_fields [ ("frame", `String "rotating") ])
  in
  let legacy_gate = find_gate legacy in
  assert_float_equal ~eps:1e-12 (2.0 *. Float.pi *. 4.7) legacy_gate.phase_shift_rad;
  assert_equal 2 (Array.length legacy_gate.basis);
  assert_equal [] legacy_gate.basis_operands;
  assert_bool "legacy baseband gate emits no diagonalize_operand"
    (not (List.exists (function Ir.DiagonalizeOperand _ -> true | _ -> false) legacy.Ir.ops));
  expect_input_error (fun () ->
      ignore
        (Frontend.compile_gate_json carrier_test_spec
           (gate_fields
              [ ("frame", `String "rotating"); ("phase", `Float 0.2); ("carrier_ghz", `Float 0.0) ])));
  let lab =
    Frontend.compile_gate_json carrier_test_spec
      (gate_fields [ ("frame", `String "lab"); ("carrier_ghz", `Float 1.0); ("phase", `Float 0.2) ])
  in
  let lab_gate = find_gate lab in
  assert_float_equal ~eps:1e-12 0.0 lab_gate.phase_shift_rad;
  assert_equal 2 (Array.length lab_gate.basis);
  assert_equal [] lab_gate.basis_operands;
  assert_bool "lab gate drives the charge operator"
    (match op_at lab (lab_gate.drive_operand) with
     | Ir.BuildOperator { kind = Ir.Charge; _ } -> true
     | _ -> false);
  let lab_row = lab_gate.drive_samples in
  List.iteri
    (fun i sample ->
      let t = float_of_int i *. 0.01 in
      assert_float_equal ~eps:1e-12 (0.4 *. Float.cos (2.0 *. Float.pi *. t +. 0.2)) sample.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 sample.Ir.im)
    lab_row;
  let rotating =
    Frontend.compile_gate_json carrier_test_spec
      (gate_fields
         [ ("frame", `String "rotating"); ("carrier_ghz", `Float 1.0); ("phase", `Float 0.4) ])
  in
  let rotating_gate = find_gate rotating in
  assert_float_equal ~eps:1e-12 0.0 rotating_gate.phase_shift_rad;
  assert_equal 0 (Array.length rotating_gate.basis);
  assert_equal 2 (List.length rotating_gate.basis_operands);
  assert_bool "rotating gate drive operator is a quadrature combination"
    (match op_at rotating rotating_gate.drive_operand with
     | Ir.Add _ -> true
     | _ -> false);
  List.iter
    (fun index ->
      match op_at rotating index with
      | Ir.ApplyMatrix _ -> ()
      | _ -> assert_failure "gate basis operand must be an apply_matrix op")
    rotating_gate.basis_operands;
  List.iter
    (fun sample ->
      assert_float_equal ~eps:1e-12 0.2 sample.Ir.re;
      assert_float_equal ~eps:1e-12 0.0 sample.Ir.im)
    rotating_gate.drive_samples;
  expect_input_error (fun () ->
      ignore
        (Frontend.compile_gate_json carrier_test_spec
           (`Assoc
              [
                ("duration", `Float 1.0);
                ("sample_dt", `Float 0.01);
                ("shape", `String "cosine");
                ("peak_amp", `Float 0.4);
                ("drag_coeff", `Float 0.5);
                ("f01_ghz", `Float 4.7);
                ("carrier_ghz", `Float 1.0);
                ("frame", `String "rotating");
                ("target_unitary", `List [ `List [ `Int 0; `Int 1 ]; `List [ `Int 1; `Int 0 ] ]);
                ("basis", `List [ `List [ `Int 1; `Int 0; `Int 0 ]; `List [ `Int 0; `Int 1; `Int 0 ] ]);
              ])))

let suite =
  "suqu test suite"
  >::: [
         "build_retain_nodes" >:: test_build_retain_nodes;
         "assemble_s_matrix" >:: test_assemble_s_matrix;
         "convert_resistance_to_ej0" >:: test_convert_resistance_to_ej0;
         "convert_elements_single_node" >:: test_convert_elements_single_node;
         "convert_elements_transmon" >:: test_convert_elements_transmon;
         "convert_elements_mixed_nodes" >:: test_convert_elements_mixed_nodes;
         "flux_and_ratio_projection" >:: test_flux_and_ratio_projection;
         "transformed_input_of_spec" >:: test_transformed_input_of_spec;
         "projection_rejects_invalid_layout" >:: test_projection_rejects_invalid_layout;
         "transmon_effective_capacitance" >:: test_transmon_effective_capacitance;
         "fractional_drive_couplings" >:: test_fractional_drive_couplings;
         "mixed_drive_couplings" >:: test_mixed_drive_couplings;
         "waveform_envelopes" >:: test_waveform_envelopes;
         "hamiltonian_scaling_and_truncation" >:: test_hamiltonian_scaling_and_truncation;
         "hamiltonian_rejects_invalid_model" >:: test_hamiltonian_rejects_invalid_model;
         "parameterized_rebuild_isolation" >:: test_parameterized_rebuild_isolation;
         "ir_roundtrip" >:: test_ir_roundtrip;
         "ir_legacy_real_matrix" >:: test_ir_legacy_real_matrix;
         "ir_evolve_samples_roundtrip" >:: test_ir_evolve_samples_roundtrip;
         "ir_rejects_invalid_contract" >:: test_ir_rejects_invalid_contract;
         "ir_frame_operations_roundtrip" >:: test_ir_frame_operations_roundtrip;
         "backend_capabilities" >:: test_backend_capabilities;
         "fuse_cse_and_labels" >:: test_fuse_cse_and_labels;
         "grid_compiler_expansion_and_chunking" >:: test_grid_compiler_expansion_and_chunking;
         "carrier_frame_validation_and_baseband" >:: test_carrier_frame_validation_and_baseband;
         "carrier_lab_and_rotating_programs" >:: test_carrier_lab_and_rotating_programs;
         "carrier_rotating_drag" >:: test_carrier_rotating_drag;
         "carrier_gate_programs" >:: test_carrier_gate_programs;
       ]

let () = run_test_tt_main suite
