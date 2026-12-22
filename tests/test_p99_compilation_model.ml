open OUnit2
open Suqu.Compilation
open Suqu.Linalg

let pi = Float.pi

let assert_invalid_name f =
  match f () with
  | _ -> assert_failure "expected Invalid_name"
  | exception Invalid_name _ -> ()

let assert_invalid_unitary f =
  match f () with
  | _ -> assert_failure "expected Invalid_unitary"
  | exception Invalid_unitary _ -> ()

let assert_invalid_operation f =
  match f () with
  | _ -> assert_failure "expected Invalid_operation"
  | exception Invalid_operation _ -> ()

let contains_substring ~needle haystack =
  let needle_length = String.length needle in
  let haystack_length = String.length haystack in
  let rec loop index =
    if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else loop (index + 1)
  in
  needle_length = 0 || loop 0

let test_qualified_names _ =
  let qcis = qualified_name_of_string "Qcis.X2P" in
  assert_bool "namespace qcis" (qcis.namespace = Isa "qcis");
  assert_equal "Qcis.X2P" (qualified_name_to_string qcis);
  assert_bool "case-insensitive namespace"
    (equal_qualified_name qcis (qualified_name_of_string "qcis.X2P"));
  let abstract = qualified_name_of_string "Abstract.U3" in
  assert_bool "abstract namespace" (abstract.namespace = Abstract);
  assert_equal "Abstract.U3" (qualified_name_to_string abstract);
  let ashn = qualified_name_of_string "Ashn.B" in
  assert_equal "Ashn.B" (qualified_name_to_string ashn);
  assert_equal ~printer:qualified_name_to_string qcis
    (make_qualified_name (Isa "qcis") "X2P");
  assert_invalid_name (fun () -> qualified_name_of_string "X2P");
  assert_invalid_name (fun () -> qualified_name_of_string "Qcis.");
  assert_invalid_name (fun () -> qualified_name_of_string "Qcis.A.B");
  assert_invalid_name (fun () -> qualified_name_of_string "1qcis.X");
  assert_invalid_name (fun () -> qualified_name_of_string "Q cis.X");
  assert_invalid_name (fun () -> make_qualified_name Abstract "bad name");
  assert_invalid_name (fun () -> isa_id_of_string "");
  assert_equal "qcis" (isa_id_of_string "Qcis");
  assert_equal "qcis" (isa_id_to_string "qcis")

let test_locations _ =
  let location = make_location ~file:"demo.txt" ~column:4 7 in
  assert_equal 7 location.line;
  assert_equal (Some "demo.txt") location.file;
  assert_equal (Some 4) location.column;
  assert_bool "formatted"
    (contains_substring ~needle:"demo.txt:7:4" (location_to_string location));
  assert_equal "" (format_location None);
  assert_equal " at line 3" (format_location (Some (make_location 3)));
  assert_raises (Invalid_argument "make_location: line must be positive") (fun () ->
      make_location 0);
  assert_raises (Invalid_argument "make_location: column must be positive") (fun () ->
      make_location ~column:0 1)

let test_exact_single_qubit _ =
  let identity = matrix_identity 2 in
  assert_bool "U3 identity"
    (matrix_equal (single_qubit_matrix (make_u3 0.0 0.0 0.0)) identity);
  let x_matrix = single_qubit_matrix single_qubit_x in
  let x_u3 = single_qubit_matrix (make_u3 pi 0.0 pi) in
  assert_bool "U3(pi,0,pi) is X" (matrix_equal x_matrix x_u3);
  let rz_su2 = match single_qubit_rz 0.3 with SU2 u -> u | U3 _ -> assert_failure "rz is SU2" in
  assert_bool "SU2 U U† = I"
    (matrix_equal
       (su2_to_matrix (su2_mul rz_su2 (su2_conj_transpose rz_su2)))
       identity);
  assert_bool "H is unitary"
    (matrix_equal
       (matrix_mul (matrix_conj_transpose (single_qubit_matrix single_qubit_h))
          (single_qubit_matrix single_qubit_h))
       identity);
  assert_bool "RZ(pi) is Z up to global phase"
    (matrix_equal_up_to_global_phase (single_qubit_matrix (single_qubit_rz pi))
       (single_qubit_matrix single_qubit_z));
  assert_invalid_unitary (fun () ->
      su2_make (complex 0.0 1.0) complex_zero complex_zero (complex 0.0 1.0));
  assert_invalid_unitary (fun () ->
      su2_make complex_one (complex 2.0 0.0) complex_zero complex_one)

let test_weyl_and_kak _ =
  let identity4 = matrix_identity 4 in
  assert_bool "Weil(0,0,0) = I"
    (matrix_equal (weyl_matrix (make_weyl 0.0 0.0 0.0)) identity4);
  let swap =
    [|
      [| complex_one; complex_zero; complex_zero; complex_zero |];
      [| complex_zero; complex_zero; complex_one; complex_zero |];
      [| complex_zero; complex_one; complex_zero; complex_zero |];
      [| complex_zero; complex_zero; complex_zero; complex_one |];
    |]
  in
  let weyl_swap = weyl_matrix (make_weyl (pi /. 4.0) (pi /. 4.0) (pi /. 4.0)) in
  assert_bool "Weil(pi/4,pi/4,pi/4) = SWAP up to global phase"
    (matrix_equal_up_to_global_phase ~tolerance:1e-10 weyl_swap swap);
  let unitary_check = matrix_mul (matrix_conj_transpose weyl_swap) weyl_swap in
  assert_bool "Weil matrix is unitary" (matrix_equal ~tolerance:1e-10 unitary_check identity4);
  let u = su2_of_matrix (matrix_identity 2) in
  let kak =
    make_kak ~phase:Phase_i ~k1:u ~k2:u ~weyl:(make_weyl 0.2 0.1 0.3) ~k3:u ~k4:u ()
  in
  assert_bool "KAK phase applied"
    (matrix_equal (kak_matrix kak)
       (matrix_scale (complex 0.0 1.0) (weyl_matrix (make_weyl 0.2 0.1 0.3))));
  assert_bool "Matrix4 carries identity"
    (matrix_equal (two_qubit_matrix (make_two_qubit_matrix (matrix_identity 4))) identity4);
  assert_invalid_unitary (fun () -> make_weyl Float.nan 0.0 0.0 |> ignore);
  assert_invalid_unitary (fun () ->
      make_two_qubit_matrix
        [|
          [| complex 2.0 0.0; complex_zero; complex_zero; complex_zero |];
          [| complex_zero; complex_one; complex_zero; complex_zero |];
          [| complex_zero; complex_zero; complex_one; complex_zero |];
          [| complex_zero; complex_zero; complex_zero; complex_one |];
        |])

let test_abstract_operations _ =
  let gate = Abstract_op.single_qubit "Q01" (make_u3 0.5 0.2 0.1) in
  assert_equal "Abstract.U3" (qualified_name_to_string (operation_name (Abstract gate)));
  let loc = make_location 4 in
  let located = located_abstract ~location:loc gate in
  assert_bool "location retained" (located.location = Some loc);
  assert_equal "Abstract.U3"
    (qualified_name_to_string (operation_name located.operation));
  assert_bool "abstract has no isa" (operation_isa located.operation = None);
  assert_invalid_operation (fun () ->
      Abstract_op.two_qubit ("Q01", "Q01") (Weil (make_weyl 0.0 0.0 0.0)) |> ignore);
  assert_invalid_operation (fun () -> Abstract_op.idle "Q01" 0.0 |> ignore);
  assert_invalid_operation (fun () -> Abstract_op.measure [] |> ignore);
  assert_invalid_operation (fun () -> Abstract_op.barrier [ "Q01"; "Q01" ] |> ignore);
  let empty_barrier = Abstract_op.barrier [] in
  assert_equal "Abstract.Barrier"
    (qualified_name_to_string (operation_name (Abstract empty_barrier)));
  assert_invalid_unitary (fun () ->
      make_program
        [
          located_abstract
            (Abstract_op.single_qubit "Q01"
               (U3 { theta = Float.nan; phi = 0.0; lambda = 0.0 }));
        ]
      |> ignore)

let test_physical_and_program _ =
  let physical =
    Physical_op.make ~isa:"Qcis" ~name:"X2P" ~targets:[ "Q01" ]
      ~parameters:[ ("phase", Physical_op.Parameter.Float 0.0) ] ()
  in
  assert_equal "qcis" physical.isa;
  assert_equal "Qcis.X2P" (qualified_name_to_string (Physical_op.name physical));
  assert_equal (Some "qcis") (operation_isa (Physical physical));
  let located_phys = located_physical ~location:(make_location 2) physical in
  let located_abs = located_abstract ~location:(make_location 1) (Abstract_op.measure [ "Q01" ]) in
  let program = make_program [ located_phys; located_abs ] in
  assert_equal 2 (List.length program.operations);
  assert_invalid_operation (fun () ->
      Physical_op.make ~isa:"qcis" ~name:"X2P" ~targets:[ "Q01"; "Q01" ] () |> ignore);
  assert_invalid_operation (fun () ->
      Physical_op.make ~isa:"qcis" ~name:"X2P" ~targets:[] () |> ignore);
  assert_invalid_operation (fun () ->
      Physical_op.make ~isa:"qcis" ~name:"" ~targets:[ "Q01" ] () |> ignore);
  assert_invalid_operation (fun () ->
      Physical_op.make ~isa:"qcis" ~name:"X2P" ~targets:[ "Q01" ]
        ~parameters:[ ("a", Physical_op.Parameter.Float Float.nan) ] ()
      |> ignore);
  assert_invalid_operation (fun () ->
      Physical_op.make ~isa:"qcis" ~name:"X2P" ~targets:[ "Q01" ]
        ~parameters:[ ("a", Physical_op.Parameter.Float 1.0); ("a", Physical_op.Parameter.Float 2.0) ] ()
      |> ignore)

let test_passes_and_completion _ =
  let loc = make_location 3 in
  let abstract_u3 =
    located_abstract ~location:loc (Abstract_op.single_qubit "Q01" (make_u3 0.5 0.2 0.1))
  in
  let physical_measure =
    located_physical (Physical_op.make ~isa:"qcis" ~name:"Measure" ~targets:[ "Q01" ] ())
  in
  let program = make_program [ abstract_u3; physical_measure ] in
  (match check_complete ~target:"qcis" program with
  | Ok _ -> assert_failure "expected incomplete program"
  | Error incomplete ->
      assert_equal 1 (List.length incomplete.remaining);
      let first = List.hd incomplete.remaining in
      assert_equal "Abstract.U3" (qualified_name_to_string (operation_name first.operation));
      assert_equal (Some loc) first.location;
      assert_equal Remaining_abstract first.reason;
      let message = incomplete_message incomplete in
      assert_bool "message names gate" (contains_substring ~needle:"Abstract.U3" message);
      assert_bool "message names location" (contains_substring ~needle:"line 3" message);
      assert_bool "message names target" (contains_substring ~needle:"target Qcis" message));
  let foreign_program =
    make_program
      [
        located_physical
          (Physical_op.make ~isa:"ashn" ~name:"B" ~targets:[ "Q01"; "Q02" ] ());
      ]
  in
  (match check_complete ~target:"qcis" foreign_program with
  | Ok _ -> assert_failure "expected foreign physical op rejection"
  | Error incomplete ->
      assert_equal (Foreign_physical "ashn") (List.hd incomplete.remaining).reason;
      assert_bool "message names foreign isa"
        (contains_substring ~needle:"belongs to instruction set Ashn"
           (incomplete_message incomplete)));
  let lower_u3 : pass =
    {
      name = "lower-u3";
      target = Some "qcis";
      run =
        (fun program ->
          let operations =
            List.map
              (fun (located : located_operation) ->
                match located.operation with
                | Abstract (Abstract_op.Single_qubit { qubit; gate = U3 _ }) ->
                    {
                      located with
                      operation =
                        Physical
                          (Physical_op.make ~isa:"qcis" ~name:"X2P" ~targets:[ qubit ] ());
                    }
                | _ -> located)
              program.operations
          in
          make_pass_result ~rewritten:1 ~notes:[ "lowered U3" ] (make_program operations));
    }
  in
  let lowered = run_pass lower_u3 ~target:"qcis" program in
  assert_equal 1 lowered.rewritten;
  assert_equal [ "lowered U3" ] lowered.notes;
  assert_equal 2 (List.length lowered.program.operations);
  (match check_complete ~target:"qcis" lowered.program with
  | Ok _ -> ()
  | Error _ -> assert_failure "lowered program should be complete");
  let lower_measure : pass =
    {
      name = "lower-measure";
      target = Some "qcis";
      run =
        (fun program ->
          let operations =
            List.fold_left
              (fun acc (located : located_operation) ->
                match located.operation with
                | Abstract (Abstract_op.Measure { qubits }) ->
                    acc
                    @ List.map
                        (fun qubit ->
                          {
                            location = located.location;
                            operation =
                              Physical
                                (Physical_op.make ~isa:"qcis" ~name:"Measure" ~targets:[ qubit ]
                                   ());
                          })
                        qubits
                | _ -> acc @ [ located ])
              [] program.operations
          in
          make_pass_result ~rewritten:1 (make_program operations));
    }
  in
  let completed = run_passes ~target:"qcis" ~passes:[ lower_u3; lower_measure ] program in
  assert_equal 2 (List.length completed.operations);
  assert_bool "target matches" (pass_applies_to_target lower_u3 ~target:"qcis");
  assert_bool "target mismatch" (not (pass_applies_to_target lower_u3 ~target:"ashn"));
  assert_raises
    (Invalid_argument "pass \"lower-u3\" targets qcis, not ashn")
    (fun () -> run_pass lower_u3 ~target:"ashn" program);
  let remaining =
    try
      ignore (require_complete ~target:"qcis" program);
      assert_failure "expected Incomplete_compilation"
    with Incomplete_compilation incomplete ->
      assert_equal 1 (List.length incomplete.remaining);
      incomplete
  in
  assert_equal "qcis" remaining.target;
  let noop_pass : pass =
    {
      name = "noop";
      target = None;
      run = (fun program -> make_pass_result program);
    }
  in
  assert_bool "untargeted pass applies to every target"
    (pass_applies_to_target noop_pass ~target:"ashn")

let suite =
  "p99 compilation model"
  >::: [
         "qualified names" >:: test_qualified_names;
         "locations" >:: test_locations;
         "exact single qubit" >:: test_exact_single_qubit;
         "weyl and kak" >:: test_weyl_and_kak;
         "abstract operations" >:: test_abstract_operations;
         "physical and program" >:: test_physical_and_program;
         "passes and completion" >:: test_passes_and_completion;
       ]

let () = run_test_tt_main suite
