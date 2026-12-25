open OUnit2
open Suqu
open Suqu.Compilation

let fixture_path () =
  match Sys.getenv_opt "SUQU_P105_QCIS_SYNTH_FIXTURE" with
  | Some path -> path
  | None -> "fixtures/p105_qcis_synthesis.json"

let load_fixture () =
  Yojson.Safe.from_file (fixture_path ())

let complex_of_json = function
  | `Assoc fields ->
      let re =
        match List.assoc_opt "re" fields with
        | Some (`Float v) -> v
        | Some (`Int v) -> float_of_int v
        | _ -> failwith "complex.re"
      in
      let im =
        match List.assoc_opt "im" fields with
        | Some (`Float v) -> v
        | Some (`Int v) -> float_of_int v
        | _ -> failwith "complex.im"
      in
      Linalg.complex re im
  | _ -> failwith "complex object expected"

let matrix_of_json = function
  | `List rows ->
      Array.of_list
        (List.map
           (fun row ->
             match row with
             | `List entries -> Array.of_list (List.map complex_of_json entries)
             | _ -> failwith "matrix row expected")
           rows)
  | _ -> failwith "matrix expected"

let assoc_field name = function
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> failwith ("missing field " ^ name))
  | _ -> failwith "object expected"

let float_of_json = function
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> failwith "float expected"

let assert_matrix_equal ~label expected actual =
  assert_bool
    (Printf.sprintf "%s: matrices differ" label)
    (Linalg.matrix_equal_up_to_global_phase ~tolerance:1e-8 expected
       actual)

let matrix_identity n = Linalg.matrix_identity n

let cz_matrix =
  [|
    [| Linalg.complex 1.0 0.0; Linalg.complex 0.0 0.0;
       Linalg.complex 0.0 0.0; Linalg.complex 0.0 0.0 |];
    [| Linalg.complex 0.0 0.0; Linalg.complex 1.0 0.0;
       Linalg.complex 0.0 0.0; Linalg.complex 0.0 0.0 |];
    [| Linalg.complex 0.0 0.0; Linalg.complex 0.0 0.0;
       Linalg.complex 1.0 0.0; Linalg.complex 0.0 0.0 |];
    [| Linalg.complex 0.0 0.0; Linalg.complex 0.0 0.0;
       Linalg.complex 0.0 0.0; Linalg.complex (-1.0) 0.0 |];
  |]

let embed_single qubits qubit matrix =
  match qubits with
  | [ only ] when only = qubit -> matrix
  | [ left; right ] ->
      if left = qubit then Linalg.matrix_kron matrix (matrix_identity 2)
      else if right = qubit then
        Linalg.matrix_kron (matrix_identity 2) matrix
      else failwith ("unknown qubit " ^ qubit)
  | _ -> failwith "embed_single supports one or two qubits"

let reconstruct_qcis_with ~qubits ~pulse_matrix (program : Qcis.program)
    virtual_z_ops =
  let accumulated = Hashtbl.create 8 in
  List.iter (fun q -> Hashtbl.replace accumulated q 0.0) qubits;
  let apply_ops index =
    List.iter
      (fun (op : Pulse_schedule.virtual_z_op) ->
        if op.at_instruction_index = index then
          let current =
            match Hashtbl.find_opt accumulated op.qubit with
            | Some value -> value
            | None -> 0.0
          in
          Hashtbl.replace accumulated op.qubit (current +. op.radians))
      virtual_z_ops
  in
  let dim = if List.length qubits = 1 then 2 else 4 in
  let result = ref (matrix_identity dim) in
  List.iteri
    (fun index (instruction : Qcis.instruction) ->
      apply_ops index;
      match instruction with
      | Qcis.Gate { gate; qubit; _ } ->
          let virtual_z =
            match Hashtbl.find_opt accumulated qubit with
            | Some value -> value
            | None -> 0.0
          in
          let drive_phase = Qcis.Gate.phase_rad gate +. virtual_z in
          let local = pulse_matrix gate ~drive_phase in
          let full = embed_single qubits qubit local in
          result := Linalg.matrix_mul full !result
      | Qcis.Cz _ ->
          result := Linalg.matrix_mul cz_matrix !result
      | Qcis.Cnot _ -> assert_failure "CNOT must be lowered before synthesis"
      | Qcis.Rotation _ | Qcis.Idle _ | Qcis.Virtual_z _ | Qcis.Measure _
      | Qcis.Lru _ | Qcis.Rst _ | Qcis.Erst _ | Qcis.Barrier _ -> ())
    program.instructions;
  apply_ops (List.length program.instructions);
  !result

(* The physical QCIS lowerer (qcis_lowering.rotating_quadratures plus the lab
   carrier) applies a drive phase p as exp(+i alpha/2 (sin p X + cos p Y)).
   The logical synthesis convention is exp(-i alpha/2 (cos phi X + sin phi Y));
   the two agree at p = -phi - pi/2. *)
let logical_pulse_matrix gate ~drive_phase =
  Qcis_synth.native_pulse_matrix gate
    ~phase_rad:(-.drive_phase -. (Float.pi /. 2.0))

let physical_pulse_matrix gate ~drive_phase =
  let angle =
    match gate with
    | Qcis.Gate.X | Qcis.Gate.Y | Qcis.Gate.XY _ -> Float.pi
    | Qcis.Gate.X2P | Qcis.Gate.X2M | Qcis.Gate.Y2P | Qcis.Gate.Y2M | Qcis.Gate.XY2P _ | Qcis.Gate.XY2M _ ->
        Float.pi /. 2.0
  in
  let axis =
    Linalg.matrix_add
      (Linalg.matrix_scale
         (Linalg.complex (sin drive_phase) 0.0)
         Linalg.pauli_x)
      (Linalg.matrix_scale
         (Linalg.complex (cos drive_phase) 0.0)
         Linalg.pauli_y)
  in
  let half = angle /. 2.0 in
  Linalg.matrix_add
    (Linalg.matrix_scale
       (Linalg.complex (cos half) 0.0)
       (Linalg.matrix_identity 2))
    (Linalg.matrix_scale
       (Linalg.complex 0.0 (sin half))
       axis)

let reconstruct_qcis ~qubits program virtual_z_ops =
  reconstruct_qcis_with ~qubits ~pulse_matrix:logical_pulse_matrix program
    virtual_z_ops

let compile_abstract operations =
  let program = Compilation.make_program operations in
  Compilation.run_passes ~target:"qcis" ~passes:[ Qcis_synth.pass ] program

let qcis_of_compiled program =
  Qcis_synth.of_compilation_program
    ~find_coupler:(fun left right ->
      if
        (left = "Q01" && right = "Q02")
        || (left = "Q02" && right = "Q01")
      then Some "G0102"
      else None)
    program

let check_single ~label qubits matrix gate =
  let program =
    compile_abstract
      [
        Compilation.located_abstract
          (Compilation.Abstract_op.single_qubit "Q01" gate);
      ]
  in
  let qcis, virtual_z_ops = qcis_of_compiled program in
  assert_bool (label ^ ": expected virtual-Z bookkeeping")
    (virtual_z_ops <> []);
  let actual = reconstruct_qcis ~qubits qcis virtual_z_ops in
  assert_matrix_equal ~label matrix actual;
  let physical =
    reconstruct_qcis_with ~qubits ~pulse_matrix:physical_pulse_matrix qcis
      virtual_z_ops
  in
  assert_matrix_equal ~label:(label ^ ": physical drive phase") matrix physical

let test_native_pulse_matrices _ =
  let fixture = load_fixture () in
  let samples =
    match assoc_field "native_pulse_samples" fixture with
    | `List values -> values
    | _ -> failwith "native_pulse_samples"
  in
  List.iter
    (fun sample ->
      match sample with
      | `Assoc fields ->
          let gate_name =
            match assoc_field "gate" (`Assoc fields) with
            | `String value -> value
            | _ -> failwith "gate"
          in
          let phase =
            float_of_json (assoc_field "phase_rad" (`Assoc fields))
          in
          let expected = matrix_of_json (assoc_field "matrix" (`Assoc fields)) in
          let gate =
            match Qcis.Gate.of_string gate_name with
            | Some gate -> gate
            | None -> assert_failure ("unknown gate " ^ gate_name)
          in
          let actual =
            Qcis_synth.native_pulse_matrix gate ~phase_rad:phase
          in
          assert_matrix_equal
            ~label:(Printf.sprintf "native %s phase %.3f" gate_name phase)
            expected actual
      | _ -> failwith "native sample")
    samples

let test_single_qubit_fixtures _ =
  let fixture = load_fixture () in
  let su2_cases =
    match assoc_field "single_su2" fixture with
    | `List values -> values
    | _ -> failwith "single_su2"
  in
  List.iter
    (fun case ->
      match case with
      | `Assoc fields ->
          let name =
            match assoc_field "name" (`Assoc fields) with
            | `String value -> value
            | _ -> failwith "name"
          in
          let matrix = matrix_of_json (assoc_field "matrix" (`Assoc fields)) in
          let su2 = Linalg.su2_of_matrix ~tolerance:1e-8 matrix in
          check_single ~label:("single:" ^ name) [ "Q01" ] matrix
            (Linalg.single_qubit_of_su2 su2)
      | _ -> failwith "single case")
    su2_cases;
  let u3_cases =
    match assoc_field "single_u3" fixture with
    | `List values -> values
    | _ -> failwith "single_u3"
  in
  List.iteri
    (fun index case ->
      match case with
      | `Assoc fields ->
          let theta = float_of_json (assoc_field "theta" (`Assoc fields)) in
          let phi = float_of_json (assoc_field "phi" (`Assoc fields)) in
          let lambda = float_of_json (assoc_field "lambda" (`Assoc fields)) in
          let matrix = matrix_of_json (assoc_field "matrix" (`Assoc fields)) in
          let gate = Linalg.make_u3 theta phi lambda in
          check_single ~label:(Printf.sprintf "u3:%d" index) [ "Q01" ]
            matrix gate
      | _ -> failwith "u3 case")
    u3_cases

let two_qubit_program matrix =
  let gate =
    Linalg.make_two_qubit_matrix ~tolerance:1e-8 matrix
  in
  compile_abstract
    [
      Compilation.located_abstract
        (Compilation.Abstract_op.two_qubit ("Q01", "Q02") gate);
    ]

let test_two_qubit_fixtures _ =
  let fixture = load_fixture () in
  let check_cases key =
    let cases =
      match assoc_field key fixture with
      | `List values -> values
      | _ -> failwith key
    in
    List.iter
      (fun case ->
        match case with
        | `Assoc fields ->
            let name =
              match assoc_field "name" (`Assoc fields) with
              | `String value -> value
              | _ -> failwith "name"
            in
            let matrix = matrix_of_json (assoc_field "matrix" (`Assoc fields)) in
            let program = two_qubit_program matrix in
            let has_cz =
              List.exists
                (fun (located : Compilation.located_operation) ->
                  match located.operation with
                  | Compilation.Physical physical ->
                      physical.name = "CZ" && List.length physical.targets = 2
                  | Compilation.Abstract _ -> false)
                program.operations
            in
            assert_bool (name ^ ": expected synthesized pair CZ")
              has_cz;
            let qcis, virtual_z_ops = qcis_of_compiled program in
            let actual =
              reconstruct_qcis ~qubits:[ "Q01"; "Q02" ] qcis virtual_z_ops
            in
            assert_matrix_equal ~label:(key ^ ":" ^ name) matrix actual
        | _ -> failwith "two-qubit case")
      cases
  in
  check_cases "two_qubit_named";
  check_cases "two_qubit_random_su4"

let test_rejections _ =
  let contains message needle =
    let mlen = String.length message and nlen = String.length needle in
    let rec go index =
      if index + nlen > mlen then false
      else if String.sub message index nlen = needle then true
      else go (index + 1)
    in
    nlen = 0 || go 0
  in
  let expect_error needle thunk =
    match thunk () with
    | _ -> assert_failure ("expected input error containing " ^ needle)
    | exception Frontend.Input_error message ->
        assert_bool
          (Printf.sprintf "expected %S in %S" needle message)
          (contains message needle)
  in
  expect_error "cannot realize qubit" (fun () ->
      compile_abstract
        [
          Compilation.located_abstract
            (Compilation.Abstract_op.single_qubit "A" Linalg.single_qubit_x);
        ]);
  expect_error "empty barrier" (fun () ->
      compile_abstract
        [ Compilation.located_abstract (Compilation.Abstract_op.barrier []) ]);
  expect_error "measurement to be the final operation" (fun () ->
      compile_abstract
        [
          Compilation.located_abstract
            (Compilation.Abstract_op.measure [ "Q01" ]);
          Compilation.located_abstract
            (Compilation.Abstract_op.single_qubit "Q01" Linalg.single_qubit_x);
        ]);
  expect_error "at most one terminal measurement" (fun () ->
      compile_abstract
        [
          Compilation.located_abstract
            (Compilation.Abstract_op.measure [ "Q01" ]);
          Compilation.located_abstract
            (Compilation.Abstract_op.measure [ "Q02" ]);
        ])

let test_pipeline_suqu_json_to_qcis _ =
  let single_target =
    "{\"operations\":[{\"op\":\"Abstract.U3\",\"qubit\":\"Q01\",\"theta\":0.4,"
    ^ "\"phi\":0.2,\"lambda\":-0.3}]}"
  in
  let compiled =
    Pipeline.compile_string ~format:"suqu-json" ~target:"qcis" single_target
  in
  let qcis, virtual_z_ops = qcis_of_compiled compiled in
  let gate_count =
    List.fold_left
      (fun count (instruction : Qcis.instruction) ->
        match instruction with
        | Qcis.Gate _ -> count + 1
        | _ -> count)
      0 qcis.instructions
  in
  assert_equal 3 gate_count;
  assert_bool "virtual-Z ops emitted" (virtual_z_ops <> []);
  let u =
    Linalg.single_qubit_matrix
      (Linalg.make_u3 0.4 0.2 (-0.3))
  in
  let actual = reconstruct_qcis ~qubits:[ "Q01" ] qcis virtual_z_ops in
  assert_matrix_equal ~label:"pipeline suqu-json U3" u actual;
  let two_target =
    "{\"operations\":[{\"op\":\"Abstract.CZ\",\"qubits\":[\"Q01\",\"Q02\"]}]}"
  in
  let two_compiled =
    Pipeline.compile_string ~format:"suqu-json" ~target:"qcis" two_target
  in
  let qcis2, vz2 = qcis_of_compiled two_compiled in
  let actual2 =
    reconstruct_qcis ~qubits:[ "Q01"; "Q02" ] qcis2 vz2
  in
  assert_matrix_equal ~label:"pipeline suqu-json CZ" cz_matrix actual2;
  let measured =
    "{\"operations\":[{\"op\":\"Abstract.U3\",\"qubit\":\"Q01\",\"theta\":0.4,"
    ^ "\"phi\":0.2,\"lambda\":-0.3},{\"op\":\"Abstract.Barrier\",\"qubits\":[\"Q01\"]},"
    ^ "{\"op\":\"Abstract.Measure\",\"qubits\":[\"Q01\"]}]}"
  in
  let compiled_measured =
    Pipeline.compile_string ~format:"suqu-json" ~target:"qcis" measured
  in
  let _, vz_measured = qcis_of_compiled compiled_measured in
  let total =
    List.fold_left
      (fun acc (op : Pulse_schedule.virtual_z_op) -> acc +. op.radians)
      0.0 vz_measured
  in
  assert_bool "virtual-Z frame resets before measurement"
    (Float.abs total < 1e-9)

let test_direct_qcis_unchanged _ =
  let source = "X2P Q01\nB Q01\nM Q01\n" in
  let compiled =
    Pipeline.compile_string ~format:"qcis" ~target:"qcis" source
  in
  let qcis, virtual_z_ops = qcis_of_compiled compiled in
  assert_equal [] virtual_z_ops;
  let direct = Qcis.parse source in
  assert_equal (List.length direct.instructions)
    (List.length qcis.instructions);
  assert_equal direct.instructions qcis.instructions

let suite =
  "p105 qcis synthesis"
  >::: [
         "native pulse matrices" >:: test_native_pulse_matrices;
         "single qubit fixtures" >:: test_single_qubit_fixtures;
         "two qubit fixtures" >:: test_two_qubit_fixtures;
         "rejections" >:: test_rejections;
         "pipeline suqu-json to qcis" >:: test_pipeline_suqu_json_to_qcis;
         "direct qcis unchanged" >:: test_direct_qcis_unchanged;
       ]

let () = run_test_tt_main suite
