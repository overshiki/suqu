open OUnit2
open Suqu

let tolerance = 1e-9

let phase_of_param name (op : Compilation.Physical_op.t) =
  match List.find_opt (fun (key, _) -> key = name) op.parameters with
  | Some (_, Compilation.Physical_op.Parameter.Float value) -> value
  | Some _ -> assert_failure ("parameter " ^ name ^ " is not a float")
  | None -> assert_failure ("missing physical parameter " ^ name)

let single_matrix (op : Compilation.Physical_op.t) =
  let gate =
    match Compilation.isa_id_to_string op.isa, op.name with
    | "ashn", "PiHalf" -> Ashn.PiHalf
    | "ashn", "Pi" -> Ashn.Pi
    | _, _ -> assert_failure ("unexpected single-qubit physical op " ^ op.name)
  in
  Ashn_single_qubit.pulse_matrix gate (phase_of_param "phase_rad" op)

let reconstruct_program program =
  let identity = Linalg.matrix_identity 4 in
  let total = ref identity in
  let pulses = ref 0 in
  List.iter
    (fun (op : Compilation.located_operation) ->
      match op.operation with
      | Compilation.Physical p when p.name = "PiHalf" || p.name = "Pi" ->
          let qubit = List.hd p.targets in
          let m = single_matrix p in
          let i2 = Linalg.matrix_identity 2 in
          let full =
            if qubit = "Q0" then Linalg.matrix_kron m i2
            else if qubit = "Q1" then Linalg.matrix_kron i2 m
            else assert_failure "unexpected qubit"
          in
          total := Linalg.matrix_mul full !total;
          incr pulses
      | Compilation.Physical p when p.name = "B" ->
          total := Linalg.matrix_mul Ashn_b_synth.b_matrix !total
      | Compilation.Physical _ -> ()
      | Compilation.Abstract _ -> assert_failure "abstract operation remained")
    program.Compilation.operations;
  (!total, !pulses)

let u3 theta phi lambda =
  Linalg.U3 { theta; phi; lambda }

let single_gate_matrix left_qubit qubit gate =
  let m = Linalg.single_qubit_matrix gate in
  let i2 = Linalg.matrix_identity 2 in
  if qubit = left_qubit then Linalg.matrix_kron m i2
  else if qubit = "Q1" then Linalg.matrix_kron i2 m
  else assert_failure "unknown qubit"

let synth p = (Ashn_single_qubit.synthesize_program p).Compilation.program

let test_pulse_matrices _context =
  let half = Ashn_single_qubit.pulse_matrix Ashn.PiHalf 0.0 in
  assert_bool "pi_half phase 0 is exp(-i pi X / 4)"
    (Linalg.matrix_equal_up_to_global_phase ~tolerance half
       (Array.init 2 (fun i ->
            Array.init 2 (fun j ->
                Linalg.complex
                  ((if i = j then Float.sqrt 0.5 else 0.0))
                  (if i = j then 0.0 else -.Float.sqrt 0.5)))));
  let pi_y = Ashn_single_qubit.pulse_matrix Ashn.Pi (Float.pi /. 2.0) in
  let expected_pi_y =
    Array.init 2 (fun i ->
        Array.init 2 (fun j ->
            let matrix =
              if i = 0 && j = 0 then { Linalg.re = 0.0; im = 0.0 }
              else if i = 1 && j = 1 then { Linalg.re = 0.0; im = 0.0 }
              else if i = 0 && j = 1 then { Linalg.re = 0.0; im = -1.0 }
              else { Linalg.re = 0.0; im = 1.0 }
            in
            matrix))
  in
  assert_bool "pi phase pi/2 is -i Y"
    (Linalg.matrix_equal_up_to_global_phase ~tolerance pi_y expected_pi_y)

let test_pmw4_arbitrary_su2 _context =
  Random.init 20260403;
  let gates =
    [ u3 0.0 0.0 0.0; u3 Float.pi 0.0 0.0; u3 Float.pi 0.0 (Float.pi /. 2.0);
      u3 Float.pi 0.3 0.7; u3 1.234 2.345 (-1.111);
      u3 0.0 0.0 (Float.pi /. 2.0); u3 (Float.pi /. 2.0) 0.0 0.0 ]
    @ List.init 12 (fun _ ->
          u3 (Random.float (2.0 *. Float.pi))
            (Random.float (2.0 *. Float.pi))
            (Random.float (2.0 *. Float.pi)))
  in
  List.iter
    (fun gate ->
      let pulses = Ashn_single_qubit.synthesize_single_qubit gate in
      let total = ref (Linalg.matrix_identity 2) in
      List.iter
        (fun (pulse : Ashn_single_qubit.pulse) ->
          total :=
            Linalg.matrix_mul
              (Ashn_single_qubit.pulse_matrix pulse.gate pulse.phase_rad)
              !total)
        pulses;
      let target = Linalg.single_qubit_matrix gate in
      if not (Linalg.matrix_equal_up_to_global_phase ~tolerance !total target)
      then
        assert_failure
          (Printf.sprintf "PMW-4 reconstruction failed for U3(%.3f,%.3f,%.3f)"
             (match gate with
             | Linalg.U3 { theta; phi = _; lambda = _ } -> theta
             | Linalg.SU2 _ -> 0.0)
             (match gate with
             | Linalg.U3 { theta = _; phi; lambda = _ } -> phi
             | Linalg.SU2 _ -> 0.0)
             (match gate with
             | Linalg.U3 { theta = _; phi = _; lambda } -> lambda
             | Linalg.SU2 _ -> 0.0)))
    gates

let test_merge_and_phase_across_b _context =
  let g1 = u3 1.1 0.4 (-0.7) in
  let g2 = u3 0.6 (-1.2) 0.8 in
  let before =
    Compilation.located_abstract
      (Compilation.Abstract_op.single_qubit "Q0" g1)
  in
  let after =
    Compilation.located_abstract
      (Compilation.Abstract_op.single_qubit "Q0" g2)
  in
  let b =
    Compilation.located_physical
      (Compilation.Physical_op.make ~isa:"ashn" ~name:"B"
         ~targets:[ "Q0"; "Q1" ] ())
  in
  let result =
    Compilation.run_pass Ashn_single_qubit.pass ~target:"ashn"
      (Compilation.make_program [ before; after ])
  in
  let ops = result.Compilation.program.operations in
  let pi_half_count =
    List.fold_left
      (fun n (op : Compilation.located_operation) ->
        match op.operation with
        | Compilation.Physical p when p.name = "Barrier" -> n
        | Compilation.Physical p when p.name = "PiHalf" -> n + 1
        | _ -> n)
      0 ops
  in
  let _ = pi_half_count in
  (* Adjacent single-qubit operations on the same qubit merge into one PMW-4 group. *)
  let merge_program =
    Compilation.make_program
      [ Compilation.located_abstract
          (Compilation.Abstract_op.single_qubit "Q0" g1);
        Compilation.located_abstract
          (Compilation.Abstract_op.single_qubit "Q0" g2) ]
  in
  let merged = synth merge_program in
  let merged_ops = merged.Compilation.operations in
  let merged_pulses =
    List.fold_left
      (fun n (op : Compilation.located_operation) ->
        match op.operation with
        | Compilation.Physical p when p.name = "Barrier" -> n
        | Compilation.Physical p when p.name = "PiHalf" -> n + 1
        | _ -> n)
      0 merged_ops
  in
  assert_equal ~msg:"adjacent single-qubit ops merge to one PMW-4 group" 4
    merged_pulses;
  let merged_matrix, _ = reconstruct_program merged in
  let expected_merged =
    Linalg.matrix_mul
      (single_gate_matrix "Q0" "Q0" g2)
      (single_gate_matrix "Q0" "Q0" g1)
  in
  assert_bool "merged PMW-4 reconstructs composition"
    (Linalg.matrix_equal_up_to_global_phase ~tolerance merged_matrix
       expected_merged);
  let across_program = Compilation.make_program [ before; b; after ] in
  let across = synth across_program in
  let across_ops = across.Compilation.operations in
  let pulse_count, b_seen, b_index, before_pulses, after_pulses =
    let idx = ref 0 in
    let b_idx = ref (-1) in
    let pulses = ref 0 in
    List.iter
      (fun (op : Compilation.located_operation) ->
        match op.operation with
        | Compilation.Physical p when p.name = "B" ->
            b_idx := !idx;
            incr idx
        | Compilation.Physical p when p.name = "Barrier" -> incr idx
        | Compilation.Physical p when p.name = "PiHalf" ->
            incr pulses;
            incr idx
        | _ -> incr idx)
      across_ops;
    (!pulses, !b_idx >= 0, !b_idx, 0, 0)
  in
  let _ = (b_seen, b_index, before_pulses, after_pulses) in
  assert_equal ~msg:"two PMW-4 groups around B" 8 pulse_count;
  let total_before_b, total_after_b =
    let before_list = ref [] in
    let after_list = ref [] in
    let seen_b = ref false in
    List.iter
      (fun (op : Compilation.located_operation) ->
        match op.operation with
        | Compilation.Physical p when p.name = "B" -> seen_b := true
        | Compilation.Physical p when p.name = "Barrier" -> ()
      | Compilation.Physical p when p.name = "PiHalf" ->
            let q0 = List.hd p.targets = "Q0" in
            let m =
              let local = single_matrix p in
              let i2 = Linalg.matrix_identity 2 in
              if q0 then Linalg.matrix_kron local i2
              else Linalg.matrix_kron i2 local
            in
            if !seen_b then after_list := m :: !after_list
            else before_list := m :: !before_list
        | _ -> ())
      across_ops;
    let product ops =
      List.fold_left
        (fun acc m -> Linalg.matrix_mul m acc)
        (Linalg.matrix_identity 4) ops
    in
    (product (List.rev !before_list), product (List.rev !after_list))
  in
  assert_bool "phase before B reconstructed without crossing B"
    (Linalg.matrix_equal_up_to_global_phase ~tolerance total_before_b
       (single_gate_matrix "Q0" "Q0" g1));
  assert_bool "phase after B reconstructed without virtual-Z crossing B"
    (Linalg.matrix_equal_up_to_global_phase ~tolerance total_after_b
       (single_gate_matrix "Q0" "Q0" g2));
  (* The full hybrid circuit must equal g2 * B * g1 up to global phase. *)
  let full, _ = reconstruct_program across in
  let expected_full =
    let mb =
      Linalg.matrix_mul
        (single_gate_matrix "Q0" "Q0" g2)
        Ashn_b_synth.b_matrix
    in
    Linalg.matrix_mul mb
      (single_gate_matrix "Q0" "Q0" g1)
  in
  assert_bool "full phase bookkeeping across B"
    (Linalg.matrix_equal_up_to_global_phase ~tolerance full expected_full)

let test_rejects_abstract_two_qubit _context =
  let op =
    Compilation.located_abstract
      (Compilation.Abstract_op.two_qubit ("Q0", "Q1")
         (Linalg.Weil
            (Linalg.make_weyl (Float.pi /. 4.0) 0.0 0.0)))
  in
  let program = Compilation.make_program [ op ] in
  (try
       ignore (synth program);
       assert_failure "expected Invalid_operation"
     with
     | Compilation.Invalid_operation message ->
         assert_bool "mentions abstract two-qubit"
           (String.length message > 0))

let test_lowers_measure_barrier_idle _context =
  let program =
    Compilation.make_program
      [ Compilation.located_abstract (Compilation.Abstract_op.barrier [ "Q0" ]);
        Compilation.located_abstract (Compilation.Abstract_op.idle "Q0" 12.0);
        Compilation.located_abstract (Compilation.Abstract_op.measure [ "Q0" ]) ]
  in
  let lowered = synth program in
  let names =
    List.map
      (fun (op : Compilation.located_operation) ->
        match op.operation with
        | Compilation.Physical p -> p.name
        | Compilation.Abstract _ -> assert_failure "abstract remained")
      lowered.Compilation.operations
  in
  assert_equal [ "Barrier"; "I"; "Barrier"; "M" ] names


let embedded_single_matrix qubit gate =
  let m = Linalg.single_qubit_matrix gate in
  if qubit = "Q0" then Linalg.matrix_kron m (Linalg.matrix_identity 2)
  else Linalg.matrix_kron (Linalg.matrix_identity 2) m

let test_end_to_end_hybrid_to_physical _context =
  let b = match Ashn_b_synth.named_two_qubit "B" with
    | Some gate -> gate
    | None -> assert_failure "B named gate missing"
  in
  let phase_gate = u3 0.0 0.0 0.73 in
  let before = u3 0.5 0.3 (-0.2) in
  let between = u3 1.1 (-0.6) 0.4 in
  let after = u3 0.8 1.2 (-0.9) in
  let mk_single qubit gate =
    Compilation.located_abstract
      (Compilation.Abstract_op.single_qubit qubit gate)
  in
  let mk_two gate =
    Compilation.located_abstract
      (Compilation.Abstract_op.two_qubit ("Q0", "Q1") gate)
  in
  let program =
    Compilation.make_program
      [ mk_single "Q0" before;
        mk_two b;
        mk_single "Q0" phase_gate;
        mk_single "Q1" between;
        mk_two b;
        mk_single "Q0" after ]
  in
  let result =
    Compilation.run_passes ~target:"ashn" ~passes:Ashn_target.passes program
  in
  let ops = result.Compilation.operations in
  List.iter
    (fun (op : Compilation.located_operation) ->
      match op.operation with
      | Compilation.Physical p when p.Compilation.Physical_op.isa = "ashn" -> ()
      | Compilation.Abstract _ ->
          assert_failure "abstract operation remains after AshN lowering"
      | Compilation.Physical _ ->
          assert_failure "foreign physical operation after AshN lowering")
    ops;
  (* Convert back to the typed AshN program; this validates every physical op. *)
  let _ashn_program = Ashn.of_compilation_program result in
  let full = ref (Linalg.matrix_identity 4) in
  List.iter
    (fun (op : Compilation.located_operation) ->
      match op.operation with
      | Compilation.Physical p when p.name = "B" ->
          full := Linalg.matrix_mul Ashn_b_synth.b_matrix !full
      | Compilation.Physical p when p.name = "Barrier" -> ()
      | Compilation.Physical p when p.name = "PiHalf" ->
          let qubit = List.hd p.targets in
          let phase =
            match List.assoc "phase_rad" p.parameters with
            | Compilation.Physical_op.Parameter.Float value -> value
            | _ -> assert_failure "phase_rad missing"
          in
          let local =
            if qubit = "Q0" then
              Linalg.matrix_kron
                (Ashn_single_qubit.pulse_matrix Ashn.PiHalf phase)
                (Linalg.matrix_identity 2)
            else
              Linalg.matrix_kron
                (Linalg.matrix_identity 2)
                (Ashn_single_qubit.pulse_matrix Ashn.PiHalf phase)
          in
          full := Linalg.matrix_mul local !full
      | _ -> assert_failure "unexpected physical operation in AshN output")
    ops;
  let expected =
    let b_matrix = Ashn_b_synth.b_matrix in
    let m_before = embedded_single_matrix "Q0" before in
    let m_phase = embedded_single_matrix "Q0" phase_gate in
    let m_between = embedded_single_matrix "Q1" between in
    let m_after = embedded_single_matrix "Q0" after in
    (* Chronological: before, B, phase, between, B, after. *)
    Linalg.matrix_mul m_after
      (Linalg.matrix_mul b_matrix
         (Linalg.matrix_mul m_between
            (Linalg.matrix_mul m_phase
               (Linalg.matrix_mul b_matrix m_before))))
  in
  if not (Linalg.matrix_equal_up_to_global_phase ~tolerance:1e-7 !full expected)
  then assert_failure "end-to-end AshN physical reconstruction failed"

let suite =
  "p109_ashn_single_qubit"
  >::: [
    "pulse_matrices" >:: test_pulse_matrices;
    "pmw4_arbitrary_su2" >:: test_pmw4_arbitrary_su2;
    "merge_and_phase_across_b" >:: test_merge_and_phase_across_b;
    "rejects_abstract_two_qubit" >:: test_rejects_abstract_two_qubit;
    "lowers_measure_barrier_idle" >:: test_lowers_measure_barrier_idle;
    "end_to_end_hybrid_to_physical" >:: test_end_to_end_hybrid_to_physical;
  ]

let () = run_test_tt_main suite
