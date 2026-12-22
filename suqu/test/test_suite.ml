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
  let open Envelope in
  let open Shape in
  let time_points = Array.init 20 float_of_int in
  let base = { default with duration = 20.0; peak_amp = 1.0; sigma = Some 2.5 } in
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
  let envelope : Waveform.Envelope.t =
    {
      shape = Waveform.Shape.Cosine;
      duration;
      peak_amp = peak;
      sigma = None;
      drag_coeff = drag;
      anharmonicity = -0.25;
    }
  in
  let time_points = Array.init 201 (fun i -> float_of_int i *. dt) in
  let baseband = Waveform.Envelope.samples envelope time_points in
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


let qcis_error_contains source needle =
  match Qcis.parse source with
  | program ->
      ignore program;
      assert_failure ("expected QCIS input error containing " ^ needle)
  | exception Frontend.Input_error message ->
      let rec contains_at index =
        if index + String.length needle > String.length message then false
        else if String.sub message index (String.length needle) = needle then true
        else contains_at (index + 1)
      in
      assert_bool
        (Printf.sprintf "expected error containing %S, got %S" needle message)
        (contains_at 0)

let test_qcis_parser_accepts_subset _ =
  let source =
    String.concat "\n"
      [
        "# QCIS v1 sample";
        "X Q01";
        "X2P Q02";
        "X2M Q02";
        "Y Q03";
        "Y2P Q03";
        "Y2M Q03";
        "B Q01 Q02 Q03 R01";
        "I Q01 20";
        "CZ G0201";
        "B Q01 Q02 R02";
        "# CIRQ_CONTEXT_START";
        "# Gate: qciscirq.CPMG(num_pi_pair=4, total_duration_ns=2000)";
        "# Targets: ['Q01']";
        "X Q01";
        "# CIRQ_CONTEXT_END";
        "M Q01 Q02";
        "B Q01 Q02 R01";
      ]
  in
  let program = Qcis.parse source in
  let instructions = program.instructions in
  assert_equal 13 (List.length instructions) ~printer:string_of_int;
  let first = List.nth instructions 0 in
  assert_equal (Qcis.Gate { line = 2; gate = Qcis.Gate.X; qubit = "Q01" }) first;
  let barrier = List.nth instructions 6 in
  assert_equal (Qcis.Barrier { line = 8; targets = [ "Q01"; "Q02"; "Q03"; "R01" ] }) barrier;
  let idle = List.nth instructions 7 in
  assert_equal (Qcis.Idle { line = 9; qubit = "Q01"; duration_ns = 20.0 }) idle;
  let cz = List.nth instructions 8 in
  assert_equal (Qcis.Cz { line = 10; coupler = "G0201" }) cz;
  let measure = List.nth instructions 11 in
  assert_equal (Qcis.Measure { line = 17; qubits = [ "Q01"; "Q02" ] }) measure;
  assert_equal 3 (List.length program.blocks) ~printer:string_of_int;
  let block0 = List.nth program.blocks 0 in
  assert_equal 6 (List.length block0.instructions) ~printer:string_of_int;
  assert_bool "first block has barrier"
    (match block0.barrier with Some { line = 8; _ } -> true | _ -> false);
  let block1 = List.nth program.blocks 1 in
  assert_equal 2 (List.length block1.instructions) ~printer:string_of_int;
  assert_bool "second block has barrier"
    (match block1.barrier with Some { line = 11; _ } -> true | _ -> false);
  let block2 = List.nth program.blocks 2 in
  assert_equal
    [ Qcis.Gate { line = 15; gate = Qcis.Gate.X; qubit = "Q01" };
      Qcis.Measure { line = 17; qubits = [ "Q01"; "Q02" ] } ]
    block2.instructions;
  assert_bool "third block has barrier"
    (match block2.barrier with Some { line = 18; _ } -> true | _ -> false);
  (* An empty or comment-only program is a valid identity program. *)
  let empty = Qcis.parse "# nothing\n\n   " in
  assert_equal [] empty.instructions;
  assert_equal [] empty.blocks

let test_qcis_parser_rejects_invalid_programs _ =
  qcis_error_contains "X Q01 Q02\n" "line 1";
  qcis_error_contains "X G0201\n" "line 1";
  qcis_error_contains "X Q1a\n" "line 1";
  qcis_error_contains "CZ Q01\n" "line 1";
  qcis_error_contains "CZ G0201 Q02\n" "line 1";
  qcis_error_contains "M\n" "line 1";
  qcis_error_contains "M G0201\n" "line 1";
  qcis_error_contains "M R01\n" "line 1";
  qcis_error_contains "M Q01 Q01\n" "line 1";
  qcis_error_contains "B\n" "line 1";
  qcis_error_contains "B Q01 Q01\n" "line 1";
  qcis_error_contains "B X01\n" "line 1";
  qcis_error_contains "I Q01\n" "line 1";
  qcis_error_contains "I Q01 0\n" "line 1";
  qcis_error_contains "I Q01 -5\n" "line 1";
  qcis_error_contains "I Q01 nan\n" "line 1";
  qcis_error_contains "I Q01 12 ns\n" "line 1";
  qcis_error_contains "X90 Q01\n" "X90";
  qcis_error_contains "XY Q01\n" "XY";
  qcis_error_contains "x Q01\n" "line 1";
  qcis_error_contains "M Q01\nX Q02\n" "line 2";
  qcis_error_contains "M Q01\nM Q02\n" "line 2";
  qcis_error_contains "M Q01\nI Q01 10\n" "line 2"

let calibration_fixture =
  {|{
  "frame": "rotating",
  "qubits": {
    "Q01": {
      "mode": 0,
      "f01_ghz": 5.0,
      "anharmonicity_ghz": -0.25,
      "pi": {"shape": "cosine", "duration_ns": 20.0, "peak_amp": 0.5},
      "pi_half": {"shape": "gaussian", "duration_ns": 10.0, "peak_amp": 0.5, "sigma": 2.5, "drag_coeff": 0.1}
    },
    "Q02": {
      "mode": 1,
      "f01_ghz": 5.2,
      "anharmonicity_ghz": -0.3,
      "pi": {"shape": "cosine", "duration_ns": 20.0, "peak_amp": 0.5},
      "pi_half": {"shape": "cosine", "duration_ns": 10.0, "peak_amp": 0.5}
    }
  },
  "couplers": {
    "G0102": {
      "qubits": ["Q01", "Q02"],
      "target_mode": 2,
      "flux": {"shape": "square", "duration_ns": 30.0, "peak_amp": 0.02}
    }
  },
  "readout": {"line": "R01", "qubits": ["Q01", "Q02"], "duration_ns": 100.0, "frequency_ghz": 7.0}
}|}

let replace_once text needle replacement =
  let n = String.length text and m = String.length needle in
  let rec find i =
    if i + m > n then None
    else if String.sub text i m = needle then Some i
    else find (i + 1)
  in
  match find 0 with
  | None -> failwith ("test needle not found: " ^ needle)
  | Some i ->
      String.sub text 0 i ^ replacement ^ String.sub text (i + m) (n - i - m)

let test_calibration_accepts_two_qubit_table _ =
  let table = Calibration.Table.of_string ~num_modes:3 calibration_fixture in
  assert_equal Calibration.Rotating table.frame;
  assert_equal 2 (List.length table.qubits) ~printer:string_of_int;
  assert_equal 1 (List.length table.couplers) ~printer:string_of_int;
  let q01 = Calibration.Table.qubit table "Q01" in
  assert_equal "Q01" q01.name;
  assert_equal 0 q01.mode ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 5.0 q01.f01_ghz;
  assert_float_equal ~eps:1e-12 (-0.25) q01.anharmonicity_ghz;
  assert_equal Waveform.Shape.Cosine q01.pi.shape;
  assert_float_equal ~eps:1e-12 20.0 q01.pi.duration_ns;
  assert_float_equal ~eps:1e-12 0.5 q01.pi.peak_amp;
  assert_equal Waveform.Shape.Gaussian q01.pi_half.shape;
  assert_float_equal ~eps:1e-12 2.5
    (match q01.pi_half.sigma_ns with Some value -> value | None -> nan);
  assert_float_equal ~eps:1e-12 0.1 q01.pi_half.drag_coeff;
  let coupler = Calibration.Table.coupler table "G0102" in
  assert_equal ("Q01", "Q02") coupler.qubits;
  assert_equal 2 coupler.target_mode ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 0.02 coupler.flux.peak_amp;
  assert_equal Waveform.Shape.Square coupler.flux.shape;
  let waveform =
    Calibration_common.Envelope.to_waveform ~anharmonicity_ghz:q01.anharmonicity_ghz
      q01.pi_half
  in
  assert_float_equal ~eps:1e-12 10.0 waveform.duration;
  assert_equal 2 (List.length (Calibration.Table.qubit_names table))
    ~printer:string_of_int;
  assert_bool "readout present" (table.readout <> None);
  (match table.readout with
  | Some readout ->
      assert_equal (Some "R01") readout.line;
      assert_equal 2 (List.length readout.qubits) ~printer:string_of_int
  | None -> assert_failure "missing readout");
  let default_frame =
    Calibration.Table.of_string
      (replace_once calibration_fixture {|  "frame": "rotating",
|} "")
  in
  assert_equal Calibration.Rotating default_frame.frame;
  let custom_frame = Calibration.frame_of_string "lab" in
  assert_equal Calibration.Lab custom_frame;
  assert_equal "lab" (Calibration.frame_to_string custom_frame)

let test_calibration_rejects_invalid_tables _ =
  let base = calibration_fixture in
  let reject ?(num_modes = 3) source expected =
    match Calibration.Table.of_string ~num_modes source with
    | _ -> assert_failure ("expected calibration error containing " ^ expected)
    | exception Frontend.Input_error message ->
        assert_bool
          (Printf.sprintf "expected %S in error message %S" expected message)
          (let rec contains_at index =
             if index + String.length expected > String.length message then
               false
             else if
               String.sub message index (String.length expected) = expected
             then true
             else contains_at (index + 1)
           in
           contains_at 0)
  in
  reject (replace_once base {|"frame": "rotating"|} {|"frame": "sideways"|})
    {|"frame"|};
  reject (replace_once base {|"f01_ghz": 5.0|} {|"f01_ghz": 5.0, "freq_ghz": 5.0|})
    {|qubits.Q01.freq_ghz|};
  reject
    (replace_once base {|"f01_ghz": 5.2,|} {|"f01_ghz": 5.2, "f01_ghz": 5.3,|})
    {|appears more than once|};
  reject (replace_once base {|"mode": 1|} {|"mode": 0|}) {|qubits.Q02.mode|};
  reject (replace_once base {|"mode": 1|} {|"mode": 3|}) {|num_modes 3|};
  reject
    (replace_once base
       {|"pi": {"shape": "cosine", "duration_ns": 20.0, "peak_amp": 0.5},|} "")
    {|qubits.Q01.pi|};
  reject (replace_once base {|"shape": "cosine"|} {|"shape": "sinc"|})
    {|qubits.Q01.pi.shape|};
  reject (replace_once base {|"duration_ns": 20.0|} {|"duration_ns": -20.0|})
    {|qubits.Q01.pi.duration_ns|};
  reject (replace_once base {|"peak_amp": 0.5|} {|"peak_amp": 0.0|})
    {|qubits.Q01.pi.peak_amp|};
  reject (replace_once base {|"sigma": 2.5|} {|"sigma": 0.0|})
    {|qubits.Q01.pi_half.sigma|};
  reject
    (replace_once base {|"anharmonicity_ghz": -0.25|}
       {|"anharmonicity_ghz": 0.0|})
    {|qubits.Q01.pi_half.drag_coeff|};
  reject
    (replace_once base {|"line": "R01", "qubits": ["Q01", "Q02"]|}
       {|"line": "R01", "qubits": ["Q01", "Q03"]|})
    {|readout.qubits|};
  reject
    (replace_once base {|"line": "R01", "qubits": ["Q01", "Q02"]|}
       {|"line": "R01", "qubits": ["Q01", "Q01"]|})
    {|readout.qubits|};
  reject (replace_once base {|"line": "R01"|} {|"line": "Q01"|})
    {|readout.line|};
  reject (replace_once base {|"qubits": ["Q01", "Q02"]|} {|"qubits": ["Q01", "Q03"]|})
    {|couplers.G0102.qubits|};
  reject (replace_once base {|"qubits": ["Q01", "Q02"]|} {|"qubits": ["Q01", "Q01"]|})
    {|couplers.G0102.qubits|};
  reject (replace_once base {|"qubits": ["Q01", "Q02"]|} {|"qubits": ["Q01"]|})
    {|couplers.G0102.qubits|};
  reject (replace_once base {|"target_mode": 2|} {|"target_mode": 3|})
    {|couplers.G0102.target_mode|};
  reject
    (replace_once base {|"peak_amp": 0.02|}
       {|"peak_amp": 0.02, "drag_coeff": 0.05|})
    {|couplers.G0102.flux.drag_coeff|};
  reject (replace_once base {|"shape": "square"|} {|"shape": "hann"|})
    {|couplers.G0102.flux.shape|};
  reject (replace_once base {|"G0102": {|} {|"C0102": {|}) {|couplers.C0102|};
  reject (replace_once base {|"Q02": {|} {|"qubit2": {|}) {|qubits.qubit2|};
  reject "{|not json" {|invalid calibration JSON|};
  reject {|{"frame":"rotating"}|} {|qubits|};
  reject (replace_once base {|"mode": 0|} {|"mode": -1|}) {|qubits.Q01.mode|};
  reject
    (replace_once base {|"drag_coeff": 0.1|} {|"drag_coeff": "fast"|})
    {|qubits.Q01.pi_half.drag_coeff|}

let contains_substring ~needle text =
  let n = String.length text and m = String.length needle in
  let rec loop i =
    if i + m > n then false
    else if String.sub text i m = needle then true
    else loop (i + 1)
  in
  loop 0

let schedule_error_contains ?table ?virtual_z_ops program expected =
  let table =
    match table with
    | Some table -> table
    | None -> Calibration.Table.of_string ~num_modes:3 calibration_fixture
  in
  match Pulse_schedule.schedule ?virtual_z_ops program table with
  | _ ->
      assert_failure
        (Printf.sprintf "expected pulse schedule error containing %S" expected)
  | exception Frontend.Input_error message ->
      assert_bool
        (Printf.sprintf "expected %S in error %S" expected message)
        (contains_substring ~needle:expected message)

let pulse_error_contains ?virtual_z_ops source expected =
  schedule_error_contains ?virtual_z_ops (Qcis.parse source) expected

let test_pulse_schedule_blocks_idle_and_channels _ =
  let program =
    Qcis.parse
      {|X Q01
I Q02 15
CZ G0102
B Q01 Q02 G0102 R01
Y2P Q02
X2M Q01
B Q01 Q02 R01
M Q01 Q02
|}
  in
  let table = Calibration.Table.of_string ~num_modes:3 calibration_fixture in
  let schedule : Pulse_schedule.t = Pulse_schedule.schedule program table in
  assert_equal 3 (List.length schedule.blocks) ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 40.0 schedule.total_duration_ns;
  assert_equal [ "Q01"; "Q02" ] schedule.measurements;
  assert_bool "measurement present" (schedule.measurement <> None);
  (match schedule.measurement with
  | Some measurement ->
      assert_equal [ "Q01"; "Q02" ] measurement.qubits;
      assert_float_equal ~eps:1e-12 40.0 measurement.time_ns;
      assert_equal
        [ ("Q01", 0.0); ("Q02", 0.0) ]
        measurement.basis_virtual_z_rad
  | None -> assert_failure "missing measurement record");
  let block0 = List.nth schedule.blocks 0 in
  assert_equal 0 block0.index ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 0.0 block0.start_ns;
  assert_float_equal ~eps:1e-12 30.0 block0.end_ns;
  assert_float_equal ~eps:1e-12 30.0 block0.duration_ns;
  assert_equal 3 (List.length block0.events) ~printer:string_of_int;
  assert_bool "first barrier recorded"
    (match block0.barrier with Some { line = 4; _ } -> true | _ -> false);
  let event0 = List.nth block0.events 0 in
  assert_equal (Pulse_schedule.Qubit "Q01") event0.channel;
  assert_equal (Pulse_schedule.Gate Qcis.Gate.X) event0.kind;
  assert_float_equal ~eps:1e-12 0.0 event0.start_ns;
  assert_float_equal ~eps:1e-12 20.0 event0.end_ns;
  assert_float_equal ~eps:1e-12 10.0 event0.idle_after_ns;
  assert_float_equal ~eps:1e-12 0.0 (Option.get event0.drive_phase_rad);
  let idle_event = List.nth block0.events 1 in
  assert_equal (Pulse_schedule.Qubit "Q02") idle_event.channel;
  assert_equal Pulse_schedule.Idle idle_event.kind;
  assert_float_equal ~eps:1e-12 15.0 idle_event.end_ns;
  assert_float_equal ~eps:1e-12 15.0 idle_event.idle_after_ns;
  let flux_event = List.nth block0.events 2 in
  assert_equal (Pulse_schedule.Coupler "G0102") flux_event.channel;
  assert_equal Pulse_schedule.Flux flux_event.kind;
  assert_float_equal ~eps:1e-12 30.0 flux_event.end_ns;
  assert_float_equal ~eps:1e-12 0.0 flux_event.idle_after_ns;
  assert_bool "flux has no drive phase" (flux_event.drive_phase_rad = None);
  let block1 = List.nth schedule.blocks 1 in
  assert_float_equal ~eps:1e-12 30.0 block1.start_ns;
  assert_float_equal ~eps:1e-12 40.0 block1.end_ns;
  assert_float_equal ~eps:1e-12 10.0 block1.duration_ns;
  let y2p = List.nth block1.events 0 in
  assert_float_equal ~eps:1e-12 (Float.pi /. 2.0)
    (Option.get y2p.drive_phase_rad);
  let x2m = List.nth block1.events 1 in
  assert_float_equal ~eps:1e-12 Float.pi (Option.get x2m.drive_phase_rad);
  let block2 = List.nth schedule.blocks 2 in
  assert_float_equal ~eps:1e-12 0.0 block2.duration_ns;
  assert_float_equal ~eps:1e-12 40.0 block2.start_ns;
  assert_float_equal ~eps:1e-12 40.0 block2.end_ns;
  assert_bool "final block has no barrier" (block2.barrier = None);
  assert_equal 3
    (List.length (Pulse_schedule.events_on schedule (Pulse_schedule.Qubit "Q01")))
    ~printer:string_of_int;
  assert_equal 1
    (List.length
       (Pulse_schedule.events_on schedule (Pulse_schedule.Coupler "G0102")))
    ~printer:string_of_int;
  List.iter
    (fun name ->
      assert_float_equal ~eps:1e-12 0.0
        (Pulse_schedule.virtual_z_of schedule name))
    [ "Q01"; "Q02" ]

let test_pulse_schedule_barrier_semantics _ =
  let program =
    Qcis.parse
      {|X Q01
B Q01 Q02 R01
X Q01
B R01
B R01
I Q01 5
|}
  in
  let table = Calibration.Table.of_string ~num_modes:3 calibration_fixture in
  let schedule : Pulse_schedule.t = Pulse_schedule.schedule program table in
  assert_equal 3 (List.length schedule.blocks) ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 45.0 schedule.total_duration_ns;
  let block0 = List.nth schedule.blocks 0 in
  let block1 = List.nth schedule.blocks 1 in
  let block2 = List.nth schedule.blocks 2 in
  assert_float_equal ~eps:1e-12 20.0 block0.end_ns;
  assert_float_equal ~eps:1e-12 20.0 block1.start_ns;
  assert_float_equal ~eps:1e-12 40.0 block1.end_ns;
  assert_float_equal ~eps:1e-12 40.0 block2.start_ns;
  assert_float_equal ~eps:1e-12 5.0 block2.duration_ns;
  assert_bool "barrier does not consume physical time"
    (block0.end_ns = block1.start_ns);
  assert_equal 2 block2.index ~printer:string_of_int;
  assert_bool "empty barrier blocks are omitted" (block2.barrier = None);
  let sequential =
    Qcis.parse "X Q01\nB Q01 Q02 R01\nX Q01\nB Q01 Q02 R01\nM Q01\n"
  in
  let sequential_schedule : Pulse_schedule.t =
    Pulse_schedule.schedule sequential table
  in
  assert_equal 3 (List.length sequential_schedule.blocks) ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 40.0 sequential_schedule.total_duration_ns;
  (match sequential_schedule.measurement with
  | Some measurement ->
      assert_float_equal ~eps:1e-12 40.0 measurement.time_ns;
      assert_equal [ "Q01" ] measurement.qubits
  | None -> assert_failure "missing measurement record")

let test_pulse_schedule_rejects_invalid_schedules _ =
  pulse_error_contains "X Q01\nI Q01 5\n" "overlaps";
  pulse_error_contains "X Q01\nY Q01\n" "overlaps";
  pulse_error_contains "I Q01 5\nI Q01 7\n" "overlaps";
  pulse_error_contains "CZ G0102\nCZ G0102\n" "overlaps";
  pulse_error_contains "X Q01\nM Q01\n" "terminal measurement";
  pulse_error_contains "X Q03\n" {|qubit "Q03" is not in the calibration table|};
  pulse_error_contains "CZ G0103\n" "coupler \"G0103\"";
  pulse_error_contains "M Q03\n" "qubit \"Q03\"";
  let after_measurement =
    {
      Qcis.instructions =
        [
          Qcis.Measure { line = 1; qubits = [ "Q01" ] };
          Qcis.Gate { line = 2; gate = Qcis.Gate.X; qubit = "Q02" };
        ];
      blocks = [];
    }
  in
  schedule_error_contains after_measurement "instruction after terminal measurement";
  let duplicate_measure_targets =
    {
      Qcis.instructions =
        [ Qcis.Measure { line = 1; qubits = [ "Q01"; "Q01" ] } ];
      blocks = [];
    }
  in
  schedule_error_contains duplicate_measure_targets "duplicate qubit";
  let duplicate_measurement =
    {
      Qcis.instructions =
        [
          Qcis.Measure { line = 1; qubits = [ "Q01" ] };
          Qcis.Measure { line = 2; qubits = [ "Q02" ] };
        ];
      blocks = [];
    }
  in
  schedule_error_contains duplicate_measurement "only one terminal measurement";
  let table = Calibration.Table.of_string ~num_modes:3 calibration_fixture in
  let coupler = Calibration.Table.coupler table "G0102" in
  let broken_pair =
    {
      table with
      Calibration.Table.couplers =
        [ { coupler with Calibration.qubits = ("Q01", "Q99") } ];
    }
  in
  schedule_error_contains ~table:broken_pair (Qcis.parse "CZ G0102\n")
    {|coupler "G0102" references unknown qubit "Q99"|};
  let self_pair =
    {
      table with
      Calibration.Table.couplers =
        [ { coupler with Calibration.qubits = ("Q01", "Q01") } ];
    }
  in
  schedule_error_contains ~table:self_pair (Qcis.parse "CZ G0102\n")
    "pairs the same qubit";
  let program = Qcis.parse "X Q01\n" in
  let op index qubit radians : Pulse_schedule.virtual_z_op =
    { at_instruction_index = index; qubit; radians }
  in
  schedule_error_contains ~virtual_z_ops:[ op 3 "Q01" 0.5 ] program
    "outside the program";
  schedule_error_contains ~virtual_z_ops:[ op 0 "Q03" 0.5 ] program
    "unknown qubit";
  schedule_error_contains
    ~virtual_z_ops:[ op 0 "Q01" (0.0 /. 0.0) ]
    program "must be finite";
  assert_bool "valid single-qubit schedule accepted"
    (match Pulse_schedule.schedule program table with
    | _ -> true
    | exception Frontend.Input_error _ -> false)

let test_pulse_schedule_virtual_z_accumulation _ =
  let program =
    Qcis.parse
      {|X Q01
B Q01 Q02 R01
Y Q01
B Q01 Q02 R01
X2P Q01
Y2P Q02
B Q01 Q02 R01
M Q01 Q02
|}
  in
  let op index qubit radians : Pulse_schedule.virtual_z_op =
    { at_instruction_index = index; qubit; radians }
  in
  let virtual_z_ops =
    [
      op 0 "Q01" 0.25;
      op 2 "Q01" 0.5;
      op 4 "Q01" (-0.2);
      op 5 "Q02" 0.75;
      op 5 "Q02" 0.25;
    ]
  in
  let table = Calibration.Table.of_string ~num_modes:3 calibration_fixture in
  let schedule : Pulse_schedule.t =
    Pulse_schedule.schedule ~virtual_z_ops program table
  in
  assert_equal 4 (List.length schedule.blocks) ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 50.0 schedule.total_duration_ns;
  let gate_event block_index event_index =
    List.nth (List.nth schedule.blocks block_index).events event_index
  in
  let x_gate = gate_event 0 0 in
  assert_float_equal ~eps:1e-12 0.25 (Option.get x_gate.drive_phase_rad);
  assert_float_equal ~eps:1e-12 0.25 (Option.get x_gate.virtual_z_rad);
  let y_gate = gate_event 1 0 in
  assert_float_equal ~eps:1e-12 (Float.pi /. 2.0 +. 0.75)
    (Option.get y_gate.drive_phase_rad);
  assert_float_equal ~eps:1e-12 0.75 (Option.get y_gate.virtual_z_rad);
  let x2p_gate = gate_event 2 0 in
  assert_float_equal ~eps:1e-12 0.55 (Option.get x2p_gate.drive_phase_rad);
  let y2p_gate = gate_event 2 1 in
  assert_float_equal ~eps:1e-12 (Float.pi /. 2.0 +. 1.0)
    (Option.get y2p_gate.drive_phase_rad);
  assert_float_equal ~eps:1e-12 1.0 (Option.get y2p_gate.virtual_z_rad);
  assert_float_equal ~eps:1e-12 0.55
    (Pulse_schedule.virtual_z_of schedule "Q01");
  assert_float_equal ~eps:1e-12 1.0
    (Pulse_schedule.virtual_z_of schedule "Q02");
  assert_equal 5 (List.length schedule.virtual_z_steps) ~printer:string_of_int;
  let steps = Array.of_list schedule.virtual_z_steps in
  let expected_steps =
    [
      (0, "Q01", 0.25, 0.25);
      (2, "Q01", 0.5, 0.75);
      (4, "Q01", -0.2, 0.55);
      (5, "Q02", 0.75, 0.75);
      (5, "Q02", 0.25, 1.0);
    ]
  in
  List.iteri
    (fun index (before, qubit, delta, accumulated) ->
      let step = steps.(index) in
      assert_equal before step.before_instruction_index ~printer:string_of_int;
      assert_equal qubit step.qubit;
      assert_float_equal ~eps:1e-12 delta step.delta_rad;
      assert_float_equal ~eps:1e-12 accumulated step.accumulated_rad)
    expected_steps;
  (match schedule.measurement with
  | Some measurement ->
      assert_float_equal ~eps:1e-12 50.0 measurement.time_ns;
      assert_equal [ ("Q01", 0.55); ("Q02", 1.0) ]
        measurement.basis_virtual_z_rad
  | None -> assert_failure "missing measurement");
  assert_bool "unknown qubit lookup rejected"
    (match Pulse_schedule.virtual_z_of schedule "Q03" with
    | _ -> false
    | exception Frontend.Input_error message ->
        contains_substring ~needle:"not in the schedule" message);
  (* A parsed program without virtual-Z insertions keeps every accumulator at
     zero. *)
  let plain = Pulse_schedule.schedule (Qcis.parse "Y Q01\n") table in
  assert_float_equal ~eps:1e-12 0.0 (Pulse_schedule.virtual_z_of plain "Q01");
  assert_float_equal ~eps:1e-12 0.0
    (Pulse_schedule.virtual_z_of plain "Q02")

let single_qubit_calibration =
  {|{
  "frame": "rotating",
  "qubits": {
    "Q01": {
      "mode": 0,
      "f01_ghz": 4.762644473742977,
      "anharmonicity_ghz": -0.21977297130109427,
      "pi": {"shape": "cosine", "duration_ns": 20.0, "peak_amp": 0.5},
      "pi_half": {"shape": "cosine", "duration_ns": 10.0, "peak_amp": 0.5}
    }
  }
}|}

let single_qubit_table () = Calibration.Table.of_string ~num_modes:1 single_qubit_calibration

let single_qubit_model () =
  Hamiltonian.of_circuit_spec
    {
      Ast.structure_index = [ 1 ];
      capacitance = [| [| 80e-15 |] |];
      inductance = [| [| 1e20 |] |];
      resistance = [| [| 10000.0 |] |];
      flux = [| [| 0.125 |] |];
      trunc_ener_level = [ 3 ];
      junc_ratio = [| [| 1.2 |] |];
    }

let qcis_structure_program () =
  Qcis.parse
    {|X Q01
B Q01 Q02 R01
Y2P Q01
B Q01 Q02 R01
M Q01
|}

let nearest_time_index (times : float array) target =
  let best = ref 0 in
  Array.iteri
    (fun index value ->
      if abs_float (value -. target) < abs_float (times.(!best) -. target) then
        best := index)
    times;
  !best

let drive_sample_at compiled target_time =
  match
    List.find_opt
      (function Ir.Evolve _ -> true | _ -> false)
      compiled.Ir.ops
  with
  | Some
      (Ir.Evolve
        { drive_samples; time_points; _ }) ->
      let index = nearest_time_index time_points target_time in
      let x = Array.of_list (List.nth drive_samples 0) and
          y = Array.of_list (List.nth drive_samples 1) in
      (time_points.(index), x.(index), y.(index))
  | _ -> assert_failure "missing Evolve operation"

let test_qcis_compile_rotating_structure _ =
  let program = qcis_structure_program () in
  let compiled =
    Qcis_compile.compile (single_qubit_model ()) (single_qubit_table ()) program
  in
  let checked = Ir.validate_program compiled in
  assert_equal (List.length compiled.Ir.ops) (List.length checked.Ir.ops)
    ~printer:string_of_int;
  let has_band offset =
    List.exists
      (function Ir.Band { offset = value; _ } -> value = offset | _ -> false)
      compiled.Ir.ops
  in
  assert_bool "band +1" (has_band 1);
  assert_bool "adjoint quadrature"
    (List.exists (function Ir.Adjoint _ -> true | _ -> false) compiled.Ir.ops);
  assert_bool "number operator"
    (List.exists
       (function
         | Ir.BuildOperator { kind = Ir.Number; _ } -> true | _ -> false)
       compiled.Ir.ops);
  assert_bool "charge operator"
    (List.exists
       (function
         | Ir.BuildOperator { kind = Ir.Charge; _ } -> true | _ -> false)
       compiled.Ir.ops);
  assert_bool "diagonalize operand"
    (List.exists
       (function Ir.DiagonalizeOperand _ -> true | _ -> false)
       compiled.Ir.ops);
  let store_labels =
    List.filter_map
      (function Ir.StoreResult { label; _ } -> Some label | _ -> None)
      compiled.Ir.ops
  in
  assert_bool "evolution stored"
    (List.mem Qcis_compile.evolution_label store_labels);
  assert_bool "measurement 0 stored"
    (List.mem (Qcis_compile.measurement_label ~qubit:"Q01" 0) store_labels);
  assert_bool "measurement 1 stored"
    (List.mem (Qcis_compile.measurement_label ~qubit:"Q01" 1) store_labels);
  (match
     List.find_opt
       (function Ir.Evolve _ -> true | _ -> false)
       compiled.Ir.ops
   with
  | Some
      (Ir.Evolve
        {
          static_hamiltonian_operand;
          drive_operands;
          drive_samples;
          time_points;
          initial_state;
          _;
        }) ->
      assert_bool "rotating static operand" (static_hamiltonian_operand <> None);
      assert_equal 2 (List.length drive_operands) ~printer:string_of_int;
      assert_equal 2 (List.length drive_samples) ~printer:string_of_int;
      assert_equal (Array.length time_points)
        (List.length (List.nth drive_samples 0))
        ~printer:string_of_int;
      assert_equal (Array.length time_points)
        (List.length (List.nth drive_samples 1))
        ~printer:string_of_int;
      assert_float_equal ~eps:1e-9 0.0 time_points.(0);
      assert_float_equal ~eps:1e-9 30.0 time_points.(Array.length time_points - 1);
      for index = 1 to Array.length time_points - 1 do
        assert_bool "time points strictly increasing"
          (time_points.(index) > time_points.(index - 1))
      done;
      (match initial_state with
      | Some vector ->
          assert_equal 3 (Array.length vector) ~printer:string_of_int;
          assert_float_equal ~eps:1e-12 1.0 vector.(0).Ir.re;
          assert_float_equal ~eps:1e-12 0.0 vector.(1).Ir.re;
          assert_float_equal ~eps:1e-12 0.0 vector.(2).Ir.re
      | None -> assert_failure "rotating frame requires explicit |0> state")
  | _ -> assert_failure "missing Evolve operation");
  let time_x, sample_x, sample_y = drive_sample_at compiled 10.0 in
  assert_float_equal ~eps:1e-9 10.0 time_x;
  assert_bool "X in-phase positive" (sample_x.Ir.re > 0.05);
  assert_float_equal ~eps:1e-9 0.0 sample_x.Ir.im;
  assert_float_equal ~eps:1e-11 0.0 sample_y.Ir.re;
  let time_y, sample_y2p_x, sample_y2p_y = drive_sample_at compiled 25.0 in
  assert_float_equal ~eps:1e-9 25.0 time_y;
  assert_float_equal ~eps:1e-11 0.0 sample_y2p_x.Ir.re;
  assert_bool "Y2P quadrature negative" (sample_y2p_y.Ir.re < -0.05);
  assert_float_equal ~eps:1e-9 0.0 sample_y2p_y.Ir.im

let test_qcis_compile_virtual_z_phases _ =
  let program = qcis_structure_program () in
  let compiled0 =
    Qcis_compile.compile (single_qubit_model ()) (single_qubit_table ()) program
  in
  let virtual_z_op : Pulse_schedule.virtual_z_op =
    { at_instruction_index = 2; qubit = "Q01"; radians = 0.3 }
  in
  let compiled1 =
    Qcis_compile.compile ~virtual_z_ops:[ virtual_z_op ]
      (single_qubit_model ()) (single_qubit_table ()) program
  in
  let _, _x0, y0 = drive_sample_at compiled0 25.0 in
  let _, x1, y1 = drive_sample_at compiled1 25.0 in
  assert_bool "unshifted Y2P" (abs_float y0.Ir.re > 0.05);
  assert_float_equal ~eps:1e-10 (y0.Ir.re *. Float.sin 0.3) x1.Ir.re;
  assert_float_equal ~eps:1e-10 (y0.Ir.re *. Float.cos 0.3) y1.Ir.re;
  assert_float_equal ~eps:1e-11 0.0 x1.Ir.im;
  assert_float_equal ~eps:1e-11 0.0 y1.Ir.im
  (* X2M carries phase pi and Y2M carries -pi/2, in addition to virtual-Z. *)
  ;
  let compile_single source =
    Qcis_compile.compile (single_qubit_model ()) (single_qubit_table ())
      (Qcis.parse source)
  in
  let x2m = compile_single "X2M Q01\n" in
  let _, x2m_x, x2m_y = drive_sample_at x2m 5.0 in
  assert_bool "X2M negative in-phase" (x2m_x.Ir.re < -0.05);
  assert_float_equal ~eps:1e-11 0.0 x2m_y.Ir.re;
  let y2m = compile_single "Y2M Q01\n" in
  let _, y2m_x, y2m_y = drive_sample_at y2m 5.0 in
  assert_float_equal ~eps:1e-11 0.0 y2m_x.Ir.re;
  assert_bool "Y2M positive quadrature" (y2m_y.Ir.re > 0.05)

let test_qcis_compile_frame_selection _ =
  let program = Qcis.parse "X Q01\n" in
  let compile ?frame table =
    Qcis_compile.compile ?frame (single_qubit_model ()) table program
  in
  let rotating = compile (single_qubit_table ()) in
  let lab = compile ~frame:Calibration.Lab (single_qubit_table ()) in
  let lab_table =
    Calibration.Table.of_string ~num_modes:1
      (replace_once single_qubit_calibration {|"frame": "rotating"|}
         {|"frame": "lab"|})
  in
  let default_lab = compile lab_table in
  let override_rotating =
    compile ~frame:Calibration.Rotating lab_table
  in
  let shape compiled =
    match
      List.find_opt
        (function Ir.Evolve _ -> true | _ -> false)
        compiled.Ir.ops
    with
    | Some
        (Ir.Evolve
          {
            drive_operands;
            drive_samples;
            time_points;
            initial_state;
            _;
          }) ->
        ( List.length drive_operands,
          List.length drive_samples,
          Option.is_some initial_state,
          Array.length time_points )
    | _ -> assert_failure "missing Evolve operation"
  in
  let rotating_drives, rotating_samples, rotating_initial, rotating_points =
    shape rotating
  in
  let lab_drives, lab_samples, lab_initial, lab_points = shape lab in
  assert_equal 2 rotating_drives ~printer:string_of_int;
  assert_equal 2 rotating_samples ~printer:string_of_int;
  assert_bool "rotating explicit initial state" rotating_initial;
  assert_equal 1 lab_drives ~printer:string_of_int;
  assert_equal 1 lab_samples ~printer:string_of_int;
  assert_bool "lab uses engine ground state" (not lab_initial);
  assert_bool "lab resolves carrier more densely"
    (lab_points > rotating_points);
  assert_bool "lab has no RWA band"
    (not
       (List.exists
          (function Ir.Band _ -> true | _ -> false)
          lab.Ir.ops));
  let sub_drives, sub_samples, sub_initial, _ = shape default_lab in
  let over_drives, over_samples, over_initial, _ = shape override_rotating in
  assert_equal 1 sub_drives ~printer:string_of_int;
  assert_equal 1 sub_samples ~printer:string_of_int;
  assert_bool "calibration lab frame selected by default" (not sub_initial);
  assert_equal 2 over_drives ~printer:string_of_int;
  assert_equal 2 over_samples ~printer:string_of_int;
  assert_bool "explicit rotating frame overrides calibration" over_initial

let test_qcis_compile_empty_identity_and_measurement _ =
  let model = single_qubit_model () and table = single_qubit_table () in
  let compile source =
    Qcis_compile.compile model table (Qcis.parse source)
  in
  let empty = compile "# nothing\n" in
  assert_equal [] empty.Ir.ops;
  let barrier_only = compile "B Q01 Q02 R01\n" in
  assert_equal [] barrier_only.Ir.ops;
  let idle = compile "I Q01 5\n" in
  ignore (Ir.validate_program idle);
  (match
     List.find_opt
       (function Ir.Evolve _ -> true | _ -> false)
       idle.Ir.ops
   with
  | Some (Ir.Evolve { drive_operands; drive_samples; time_points; _ }) ->
      assert_equal [] drive_operands;
      assert_equal [] drive_samples;
      assert_float_equal ~eps:1e-9 5.0 time_points.(Array.length time_points - 1)
  | _ -> assert_failure "idle program requires an Evolve operation");
  let measured = compile "M Q01\n" in
  ignore (Ir.validate_program measured);
  assert_bool "zero-duration measurement has no Evolve"
    (not
       (List.exists
          (function Ir.Evolve _ -> true | _ -> false)
          measured.Ir.ops));
  assert_bool "zero-duration measurement uses ApplyMatrix"
    (List.exists
       (function Ir.ApplyMatrix _ -> true | _ -> false)
       measured.Ir.ops);
  let labels =
    List.filter_map
      (function Ir.StoreResult { label; _ } -> Some label | _ -> None)
      measured.Ir.ops
  in
  assert_bool "state stored on zero-duration measurement"
    (List.mem Qcis_compile.evolution_label labels);
  assert_bool "measurement 0 stored on zero-duration measurement"
    (List.mem (Qcis_compile.measurement_label ~qubit:"Q01" 0) labels);
  assert_bool "measurement 1 stored on zero-duration measurement"
    (List.mem (Qcis_compile.measurement_label ~qubit:"Q01" 1) labels)

let test_qcis_compile_rejections _ =
  let compile_error_contains ?model ?table expected source =
    let model = Option.value model ~default:(single_qubit_model ()) in
    let table = Option.value table ~default:(single_qubit_table ()) in
    let program = Qcis.parse source in
    match Qcis_compile.compile model table program with
    | _ ->
        assert_failure
          (Printf.sprintf "expected QCIS compile error containing %S" expected)
    | exception Frontend.Input_error message ->
        assert_bool
          (Printf.sprintf "expected %S in compile error %S" expected message)
          (contains_substring ~needle:expected message)
  in
  compile_error_contains "coupler" "CZ G0102\n";
  compile_error_contains "multiple qubits" "X Q01\nX Q02\n";
  compile_error_contains "multiple qubits" "M Q01 Q02\n";
  compile_error_contains "Q03" "X Q03\n";
  compile_error_contains "two levels"
    ~model:({ (single_qubit_model ()) with Hamiltonian.nlevel = [ 1 ] })
    "M Q01\n";
  (match
     Qcis_compile.compile ~sample_dt:0.0 (single_qubit_model ())
       (single_qubit_table ()) (Qcis.parse "X Q01\n")
   with
  | _ -> assert_failure "expected sample_dt rejection"
  | exception Frontend.Input_error message ->
      assert_bool "sample_dt rejected"
        (contains_substring ~needle:"sample_dt" message));
  let lab_table =
    Calibration.Table.of_string ~num_modes:1
      (replace_once single_qubit_calibration {|"frame": "rotating"|}
         {|"frame": "lab"|})
  in
  (match
     Qcis_compile.compile ~sample_dt:0.5 (single_qubit_model ()) lab_table
       (Qcis.parse "X Q01\n")
   with
  | _ -> assert_failure "expected lab sampling rejection"
  | exception Frontend.Input_error message ->
      assert_bool "lab carrier sampling rejected"
        (contains_substring ~needle:"20 samples per carrier period" message))



let multi_mode_model ?(nlevel = [ 3; 3; 2 ]) ?(coupler_ej = true) () =
  let model =
    {
      Hamiltonian.nlevel;
      charges = [| 0.0; 0.0; 0.0 |];
      ec = [| [| 0.2; 0.0; 0.0 |]; [| 0.0; 0.24; 0.0 |]; [| 0.0; 0.0; 0.18 |] |];
      el = [| [| 0.0; 0.0; 0.0 |]; [| 0.0; 0.0; 0.0 |]; [| 0.0; 0.0; 0.0 |] |];
      ej =
        [|
          [| 25.0; 0.0; (if coupler_ej then 1.5 else 0.0) |];
          [| 0.0; 25.0; (if coupler_ej then 1.2 else 0.0) |];
          [| 0.0; 0.0; 18.0 |];
        |];
    }
  in
  model

let multi_mode_table ?(frame = "rotating") () =
  Calibration.Table.of_string ~num_modes:3
    (replace_once calibration_fixture {|"frame": "rotating"|}
       (Printf.sprintf {|"frame": "%s"|} frame))

let multi_evolve compiled =
  match
    List.find_opt
      (function Ir.Evolve _ -> true | _ -> false)
      compiled.Ir.ops
  with
  | Some
      (Ir.Evolve
        {
          static_hamiltonian_operand;
          initial_state_operand;
          drive_operands;
          drive_samples;
          time_points;
          _;
        }) ->
      ( static_hamiltonian_operand,
        initial_state_operand,
        drive_operands,
        drive_samples,
        time_points )
  | _ -> assert_failure "missing Evolve operation"

let temp_label_contains expected compiled =
  let labels =
    List.filter_map
      (function Ir.StoreResult { label; _ } -> Some label | _ -> None)
      compiled.Ir.ops
  in
  List.exists (fun label -> label = expected) labels

let test_qcis_multi_rotating_structure _ =
  let program = Qcis.parse "X Q01\nY Q02\nB Q01 Q02\nM Q01 Q02\n" in
  let compiled =
    Qcis_compile.compile (multi_mode_model ()) (multi_mode_table ()) program
  in
  let checked = Ir.validate_program compiled in
  assert_equal (List.length compiled.Ir.ops) (List.length checked.Ir.ops)
    ~printer:string_of_int;
  assert_bool "multi rotating must not use Band"
    (not (List.exists (function Ir.Band _ -> true | _ -> false) compiled.Ir.ops));
  assert_bool "multi rotating uses KroneckerProduct"
    (List.exists
       (function Ir.KroneckerProduct _ -> true | _ -> false)
       compiled.Ir.ops);
  assert_bool "multi rotating uses Identity"
    (List.exists (function Ir.Identity _ -> true | _ -> false) compiled.Ir.ops);
  assert_bool "multi rotating diagonalizes local modes"
    (List.exists
       (function Ir.DiagonalizeOperand _ -> true | _ -> false)
       compiled.Ir.ops);
  assert_bool "multi rotating builds transformed ladder operators"
    (List.exists
       (function
         | Ir.BuildOperator { kind = (Ir.Creation | Ir.Annihilation); _ } -> true
         | _ -> false)
       compiled.Ir.ops);
  let static_op, initial_op, drive_operands, drive_samples, time_points =
    multi_evolve compiled
  in
  assert_bool "multi rotating static operand" (static_op <> None);
  assert_bool "multi rotating initial operand" (initial_op <> None);
  assert_equal 4 (List.length drive_operands) ~printer:string_of_int;
  assert_equal 4 (List.length drive_samples) ~printer:string_of_int;
  List.iter
    (fun row ->
      assert_equal (Array.length time_points) (List.length row)
        ~printer:string_of_int)
    drive_samples;
  assert_float_equal ~eps:1e-9 20.0
    time_points.(Array.length time_points - 1);
  assert_bool "joint measurement 00"
    (temp_label_contains "measurement_Q01_Q02_00" compiled);
  assert_bool "joint measurement 01"
    (temp_label_contains "measurement_Q01_Q02_01" compiled);
  assert_bool "joint measurement 10"
    (temp_label_contains "measurement_Q01_Q02_10" compiled);
  assert_bool "joint measurement 11"
    (temp_label_contains "measurement_Q01_Q02_11" compiled);
  assert_bool "measurement outcome label helper"
    (Qcis_multi.measurement_outcome_label ~qubits:[ "Q01"; "Q02" ] ~bits:"10"
     = "measurement_Q01_Q02_10");
  assert_bool "single measurement outcome label helper"
    (Qcis_multi.measurement_outcome_label ~qubits:[ "Q01" ] ~bits:"1"
     = Qcis_compile.measurement_label ~qubit:"Q01" 1)

let test_qcis_multi_lab_structure _ =
  let program = Qcis.parse "X Q01\nY Q02\nB Q01 Q02\nM Q01 Q02\n" in
  let compiled =
    Qcis_compile.compile ~frame:Calibration.Lab (multi_mode_model ())
      (multi_mode_table ()) program
  in
  ignore (Ir.validate_program compiled);
  let _static_op, initial_op, drive_operands, drive_samples, time_points =
    multi_evolve compiled
  in
  assert_equal 2 (List.length drive_operands) ~printer:string_of_int;
  assert_equal 2 (List.length drive_samples) ~printer:string_of_int;
  assert_bool "lab multi has engine ground state" (initial_op = None);
  assert_bool "lab multi has no Band"
    (not (List.exists (function Ir.Band _ -> true | _ -> false) compiled.Ir.ops));
  List.iter
    (fun row ->
      assert_equal (Array.length time_points) (List.length row)
        ~printer:string_of_int)
    drive_samples;
  (match
     Qcis_compile.compile ~frame:Calibration.Lab ~sample_dt:0.2
       (multi_mode_model ()) (multi_mode_table ()) program
   with
  | _ -> assert_failure "expected multi lab sampling rejection"
  | exception Frontend.Input_error message ->
      assert_bool "multi lab carrier sampling rejected"
        (contains_substring ~needle:"20 samples per carrier period" message))

let test_qcis_multi_single_measured_projector _ =
  let program = Qcis.parse "X Q01\nB Q01\nM Q01\n" in
  let compiled =
    Qcis_compile.compile (multi_mode_model ()) (multi_mode_table ()) program
  in
  ignore (Ir.validate_program compiled);
  assert_bool "single measured qubit 0"
    (temp_label_contains "measurement_Q01_0" compiled);
  assert_bool "single measured qubit 1"
    (temp_label_contains "measurement_Q01_1" compiled);
  assert_bool "unmeasured modes use identity projectors"
    (List.exists (function Ir.Identity _ -> true | _ -> false) compiled.Ir.ops);
  let expectation_count =
    List.fold_left
      (fun count -> function Ir.Expectation _ -> count + 1 | _ -> count)
      0 compiled.Ir.ops
  in
  assert_equal 2 expectation_count ~printer:string_of_int;
  let measured = Qcis.parse "M Q01 Q02\n" in
  let zero =
    Qcis_compile.compile (multi_mode_model ()) (multi_mode_table ()) measured
  in
  ignore (Ir.validate_program zero);
  assert_bool "zero-duration multi measurement has no Evolve"
    (not (List.exists (function Ir.Evolve _ -> true | _ -> false) zero.Ir.ops));
  assert_bool "zero-duration multi measurement stores state"
    (temp_label_contains Qcis_compile.evolution_label zero);
  let labels =
    List.filter_map
      (function Ir.StoreResult { label; _ } -> Some label | _ -> None)
      zero.Ir.ops
  in
  List.iter
    (fun bits ->
      assert_bool ("zero-duration outcome " ^ bits)
        (List.mem ("measurement_Q01_Q02_" ^ bits) labels))
    [ "00"; "01"; "10"; "11" ]

let test_qcis_multi_cz_scheduling_and_flux_drive _ =
  let program =
    Qcis.parse "X Q01\nCZ G0102\nB Q01 Q02\nI Q01 40\nB Q01 Q02\nM Q01 Q02\n"
  in
  let compiled =
    Qcis_compile.compile (multi_mode_model ()) (multi_mode_table ()) program
  in
  ignore (Ir.validate_program compiled);
  let _static_op, _initial_op, drive_operands, drive_samples, times =
    multi_evolve compiled
  in
  assert_equal 3 (List.length drive_operands) ~printer:string_of_int;
  assert_equal 3 (List.length drive_samples) ~printer:string_of_int;
  assert_float_equal ~eps:1e-9 70.0 times.(Array.length times - 1);
  let flux_row = List.nth drive_samples 2 in
  let times_list = Array.to_list times in
  let max_abs_flux_between lo hi =
    List.fold_left2
      (fun best t value ->
        if t >= lo && t <= hi then max best (abs_float value.Ir.re) else best)
      0.0 times_list flux_row
  in
  assert_bool "flux pulse nonzero during CZ block"
    (max_abs_flux_between 0.0 30.0 > 0.01);
  assert_float_equal ~eps:1e-12 0.0 (max_abs_flux_between 31.0 70.0);
  (* Simultaneous gate and flux events share the block start; shorter gate ends first. *)
  let schedule =
    Pulse_schedule.schedule program (multi_mode_table ())
  in
  let cz_block = List.nth schedule.blocks 0 in
  assert_equal 2 (List.length cz_block.events) ~printer:string_of_int;
  assert_float_equal ~eps:1e-12 30.0 cz_block.duration_ns;
  List.iter
    (fun (event : Pulse_schedule.event) ->
      assert_float_equal ~eps:1e-12 cz_block.start_ns event.start_ns)
    cz_block.events;
  let x_row = List.nth drive_samples 0 in
  let max_abs_x_between lo hi =
    List.fold_left2
      (fun best t value ->
        if t >= lo && t <= hi then max best (abs_float value.Ir.re) else best)
      0.0 times_list x_row
  in
  assert_bool "X gate active in concurrent CZ block"
    (max_abs_x_between 0.0 20.0 > 0.05);
  assert_float_equal ~eps:1e-9 0.0 (max_abs_x_between 20.5 30.0)

let test_qcis_multi_rejections _ =
  let expect_error expected f =
    match f () with
    | _ -> assert_failure (Printf.sprintf "expected rejection containing %S" expected)
    | exception Frontend.Input_error message ->
        assert_bool
          (Printf.sprintf "expected %S in %S" expected message)
          (contains_substring ~needle:expected message)
  in
  let table = multi_mode_table () in
  let small_model = multi_mode_model ~nlevel:[ 3; 3 ] () in
  expect_error "mode 2" (fun () ->
      Qcis_compile.compile small_model table (Qcis.parse "CZ G0102\n"));
  expect_error "G9999" (fun () ->
      Qcis_compile.compile (multi_mode_model ()) table
        (Qcis.parse "CZ G9999\n"));
  expect_error "levels" (fun () ->
      Qcis_compile.compile (multi_mode_model ~nlevel:[ 1; 3; 2 ] ()) table
        (Qcis.parse "X Q01\n"));
  expect_error "two levels" (fun () ->
      Qcis_compile.compile (multi_mode_model ~nlevel:[ 3; 1; 2 ] ()) table
        (Qcis.parse "M Q02\n"));
  expect_error "Ej-dependent" (fun () ->
      let base = multi_mode_model ~coupler_ej:false () in
      let no_ej_model =
        {
          base with
          Hamiltonian.el =
            [| [| 0.0; 0.0; 0.0 |]; [| 0.0; 0.0; 0.0 |]; [| 0.0; 0.0; 25.0 |] |];
          ej =
            [|
              [| 25.0; 0.0; 0.0 |];
              [| 0.0; 25.0; 0.0 |];
              [| 0.0; 0.0; 0.0 |];
            |];
        }
      in
      Qcis_compile.compile no_ej_model (multi_mode_table ())
        (Qcis.parse "CZ G0102\n"));
  expect_error "overlap" (fun () ->
      Qcis_compile.compile (multi_mode_model ()) table
        (Qcis.parse "X Q01\nY Q01\n"));
  expect_error "circuit JSON" (fun () ->
      Qcis_compile.compile_from_calibration table
        (Qcis.parse "CZ G0102\n"));
  let synth =
    Qcis_compile.compile_from_calibration table
      (Qcis.parse "X Q01\nB Q01 Q02\nX Q02\nB Q01 Q02\nM Q01 Q02\n")
  in
  ignore (Ir.validate_program synth)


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
         "qcis_parser_accepts_subset" >:: test_qcis_parser_accepts_subset;
         "qcis_parser_rejects_invalid_programs" >:: test_qcis_parser_rejects_invalid_programs;
         "calibration_accepts_two_qubit_table" >:: test_calibration_accepts_two_qubit_table;
         "calibration_rejects_invalid_tables" >:: test_calibration_rejects_invalid_tables;
         "pulse_schedule_blocks_idle_and_channels" >:: test_pulse_schedule_blocks_idle_and_channels;
         "pulse_schedule_barrier_semantics" >:: test_pulse_schedule_barrier_semantics;
         "pulse_schedule_rejects_invalid_schedules" >:: test_pulse_schedule_rejects_invalid_schedules;
         "pulse_schedule_virtual_z_accumulation" >:: test_pulse_schedule_virtual_z_accumulation;
         "qcis_compile_rotating_structure" >:: test_qcis_compile_rotating_structure;
         "qcis_compile_virtual_z_phases" >:: test_qcis_compile_virtual_z_phases;
         "qcis_compile_frame_selection" >:: test_qcis_compile_frame_selection;
         "qcis_compile_empty_identity_and_measurement" >:: test_qcis_compile_empty_identity_and_measurement;
         "qcis_compile_rejections" >:: test_qcis_compile_rejections;
         "qcis_multi_rotating_structure" >:: test_qcis_multi_rotating_structure;
         "qcis_multi_lab_structure" >:: test_qcis_multi_lab_structure;
         "qcis_multi_single_measured_projector" >:: test_qcis_multi_single_measured_projector;
         "qcis_multi_cz_scheduling_and_flux_drive" >:: test_qcis_multi_cz_scheduling_and_flux_drive;
         "qcis_multi_rejections" >:: test_qcis_multi_rejections;
       ]

let () = run_test_tt_main suite
