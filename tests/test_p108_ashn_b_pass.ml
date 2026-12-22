open OUnit2
open Suqu

let tolerance = 1e-9

let matrix_of_op left right (op : Compilation.located_operation) =
  match op.Compilation.operation with
  | Compilation.Physical p when p.Compilation.Physical_op.name = "Barrier" ->
      Linalg.matrix_identity 4
  | Compilation.Physical p ->
      assert_equal ~msg:"physical op isa" "ashn" (Compilation.isa_id_to_string p.Compilation.Physical_op.isa);
      assert_equal ~msg:"physical op name" "B" p.Compilation.Physical_op.name;
      assert_equal ~msg:"B targets" [ left; right ] p.Compilation.Physical_op.targets;
      Ashn_b_synth.b_matrix
  | Compilation.Abstract (Compilation.Abstract_op.Single_qubit { qubit; gate }) ->
      let local = Linalg.single_qubit_matrix gate in
      let i2 = Linalg.matrix_identity 2 in
      if qubit = left then Linalg.matrix_kron local i2
      else if qubit = right then Linalg.matrix_kron i2 local
      else assert_failure "unexpected qubit"
  | Compilation.Abstract _ ->
      assert_failure "unexpected abstract operation in B synthesis output"

let reconstruct left right target ops =
  let total = ref (Linalg.matrix_identity 4) in
  List.iter (fun (op : Compilation.located_operation) ->
      let m = matrix_of_op left right op in
      total := Linalg.matrix_mul m !total)
    ops;
  let _ = target in
  !total

let test_named_gates _context =
  List.iter (fun name ->
      match Ashn_b_synth.find_named_gate name with
      | None -> assert_failure ("missing named gate " ^ name)
      | Some gate ->
          let ops = Ashn_b_synth.synthesize_two_qubit ~left:"Q0" ~right:"Q1" gate.two_qubit in
          let b_count = List.fold_left (fun n (op : Compilation.located_operation) ->
              match op.operation with
              | Compilation.Physical p when p.Compilation.Physical_op.name = "B" -> n + 1
              | _ -> n) 0 ops
          in
          assert_equal ~msg:(name ^ " two B gates") 2 b_count;
          let actual = reconstruct "Q0" "Q1" gate.matrix ops in

          if not (Linalg.matrix_equal_up_to_global_phase ~tolerance actual gate.matrix) then
            assert_failure (Printf.sprintf "%s reconstruction failed" name))
    Ashn_b_synth.paper_named_gate_names

let test_random_unitaries _context =
  Random.init 20260302;
  let random_hermitian () =
    let m = Array.init 4 (fun _ -> Array.init 4 (fun _ -> {
      Linalg.re = Random.float 2.0 -. 1.0;
      im = Random.float 2.0 -. 1.0;
    })) in
    for i = 0 to 3 do
      m.(i).(i) <- { Linalg.re = Random.float 2.0 -. 1.0; im = 0.0 };
      for j = i + 1 to 3 do
        let z = m.(i).(j) in
        m.(j).(i) <- { Linalg.re = z.Linalg.re; im = -.z.im }
      done
    done;
    m
  in
  for trial = 1 to 12 do
    let h = random_hermitian () in
    let uh = Linalg.matrix_scale { Linalg.re = 0.0; im = 1.0 } h in
    let u = Linalg.matrix_exp uh in
    let ops = Ashn_b_synth.synthesize_two_qubit ~left:"Q0" ~right:"Q1"
        (Linalg.make_two_qubit_matrix u) in
    let actual = reconstruct "Q0" "Q1" u ops in
    if not (Linalg.matrix_equal_up_to_global_phase ~tolerance actual u) then
      assert_failure (Printf.sprintf "random %d reconstruction failed" trial)
  done

let test_pass_rejects_unresolved _context =
  let op = Compilation.located_abstract
      (Compilation.Abstract_op.two_qubit ("Q0", "Q1")
         (Linalg.Weil (Linalg.make_weyl (Float.pi /. 4.0) 0.0 0.0))) in
  let program = Compilation.make_program [ op ] in
  let result = Compilation.run_pass Ashn_b_synth.pass ~target:"ashn" program in
  let abstracts = List.filter (fun (op : Compilation.located_operation) ->
      match op.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Two_qubit _) -> true
      | _ -> false) result.Compilation.program.operations in
  assert_equal ~msg:"no unresolved abstract two-qubit" 0 (List.length abstracts)


let test_pass_preserves_mixed_program _context =
  let loc = Compilation.make_location ~file:"mix.suqu" 7 in
  let single = Compilation.located_abstract ~location:loc
      (Compilation.Abstract_op.single_qubit "Q2"
         (Linalg.single_qubit_of_su2
            (Linalg.su2_of_matrix (Linalg.matrix_identity 2)))) in
  let two = Compilation.located_abstract ~location:loc
      (Compilation.Abstract_op.two_qubit ("Q0", "Q1")
         (Linalg.Weil (Linalg.make_weyl (Float.pi /. 4.0) 0.0 0.0))) in
  let physical = Compilation.located_physical
      (Compilation.Physical_op.make ~isa:"ashn" ~name:"Idle"
         ~targets:[ "Q2" ] ()) in
  let program = Compilation.make_program [ single; two; physical ] in
  let result = Compilation.run_pass Ashn_b_synth.pass ~target:"ashn" program in
  let ops = result.Compilation.program.operations in
  let abstract_two =
    List.exists (fun (op : Compilation.located_operation) ->
        match op.operation with
        | Compilation.Abstract (Compilation.Abstract_op.Two_qubit _) -> true
        | _ -> false) ops
  in
  assert_bool "two-qubit abstract remains" (not abstract_two);
  let b_ops = List.fold_left (fun n (op : Compilation.located_operation) ->
      match op.operation with
      | Compilation.Physical p when p.Compilation.Physical_op.name = "B" -> n + 1
      | _ -> n) 0 ops in
  assert_equal ~msg:"two B gates emitted" 2 b_ops;
  let located_ok = List.for_all (fun (op : Compilation.located_operation) ->
      op.location <> None) (List.filter (fun (op : Compilation.located_operation) ->
          match op.operation with
          | Compilation.Abstract (Compilation.Abstract_op.Single_qubit { qubit; _ }) -> qubit = "Q0" || qubit = "Q1" || qubit = "Q2"
          | Compilation.Abstract (Compilation.Abstract_op.Two_qubit _) -> true
          | _ -> false) ops) in
  assert_bool "locations preserved on rewritten operations" located_ok;
  assert_bool "abstract single-qubit remains for later pass"
    (List.exists (fun (op : Compilation.located_operation) ->
         match op.operation with
         | Compilation.Abstract (Compilation.Abstract_op.Single_qubit _) -> true
         | _ -> false) ops)

let test_invalid_two_qubit_is_rejected _context =
  let bad = [| [| { Linalg.re = 1.0; im = 0.0 }; { Linalg.re = 0.0; im = 0.0 };
                  { Linalg.re = 0.0; im = 0.0 }; { Linalg.re = 0.0; im = 0.0 } |] |] in
  (match Ashn_b_synth.find_named_gate "not-a-gate" with
   | Some _ -> assert_failure "unknown gate should not resolve"
   | None -> ());
  let raises =
    try
      ignore (Ashn_b_synth.synthesize_two_qubit ~left:"Q0" ~right:"Q1"
                (Linalg.Matrix4
                   (Array.init 4 (fun _ -> Array.make 4
                        { Linalg.re = 0.0; im = 0.0 }))));
      false
    with _ -> true
  in
  assert_bool "zero matrix rejected" raises;
  let _ = bad in ()

let suite =
  "p108 ashn B pass" >::: [
    "named gates" >:: test_named_gates;
    "random SU(4)" >:: test_random_unitaries;
    "pass completion" >:: test_pass_rejects_unresolved;
    "mixed program" >:: test_pass_preserves_mixed_program;
    "invalid/rejected" >:: test_invalid_two_qubit_is_rejected;
  ]

let () = run_test_tt_main suite
