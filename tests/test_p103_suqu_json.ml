open OUnit2
open Suqu

let contains_substring ~needle haystack =
  let needle_length = String.length needle in
  let haystack_length = String.length haystack in
  let rec loop index =
    if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else loop (index + 1)
  in
  needle_length = 0 || loop 0

let assert_input_error_with needle f =
  match f () with
  | _ -> assert_failure (Printf.sprintf "expected input error containing %S" needle)
  | exception Frontend.Input_error message ->
      assert_bool
        (Printf.sprintf "expected error containing %S, got %S" needle message)
        (contains_substring ~needle message)

let operation_names program =
  List.map
    (fun (located : Compilation.located_operation) ->
      Compilation.qualified_name_to_string (Compilation.operation_name located.operation))
    program.Compilation.operations

let test_u3_measure_barrier_idle _ =
  let source =
    {|
    {
      "version": 1,
      "qubits": ["Q01", "Q02"],
      "operations": [
        {"op": "Abstract.U3", "qubits": ["Q01"], "theta": 0.1, "phi": 0.2, "lambda": 0.3},
        {"op": "Abstract.Barrier", "qubits": ["Q01"]},
        {"op": "Abstract.Idle", "qubit": "Q02", "duration_ns": 25.0},
        {"op": "Abstract.Measure", "qubits": ["Q01", "Q02"]}
      ]
    }
    |}
  in
  let program = Suqu_json.parse_string source in
  assert_equal [ "Abstract.U3"; "Abstract.Barrier"; "Abstract.Idle"; "Abstract.Measure" ]
    (operation_names program);
  match program.Compilation.operations with
  | [ u3; barrier; idle; measure ] ->
      (match u3.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Single_qubit { qubit = "Q01"; gate = Linalg.U3 { theta; phi; lambda } }) ->
          assert_equal 0.1 theta;
          assert_equal 0.2 phi;
          assert_equal 0.3 lambda
      | _ -> assert_failure "expected U3 on Q01");
      (match barrier.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Barrier { qubits = [ "Q01" ] }) -> ()
      | _ -> assert_failure "expected Barrier Q01");
      (match idle.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Idle { qubit = "Q02"; duration_ns }) ->
          assert_equal 25.0 duration_ns
      | _ -> assert_failure "expected Idle Q02");
      (match measure.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Measure { qubits = [ "Q01"; "Q02" ] }) -> ()
      | _ -> assert_failure "expected Measure Q01 Q02")
  | _ -> assert_failure "expected four operations"

let test_su2_and_weil _ =
  let valid =
    {|
    {
      "operations": [
        {"op": "Abstract.SU2", "qubits": ["Q01"],
         "matrix": [[{"re": 0.0, "im": 0.0}, {"re": 1.0, "im": 0.0}],
                    [{"re": -1.0, "im": 0.0}, {"re": 0.0, "im": 0.0}]]},
        {"op": "Abstract.Weil", "qubits": ["Q01", "Q02"], "a": 0.1, "b": 0.2, "c": 0.3}
      ]
    }
    |}
  in
  let program = Suqu_json.parse_string valid in
  assert_equal [ "Abstract.SU2"; "Abstract.Weil" ] (operation_names program);
  match program.Compilation.operations with
  | [ su2; weil ] ->
      (match su2.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Single_qubit { qubit = "Q01"; gate = Linalg.SU2 _ }) -> ()
      | _ -> assert_failure "expected SU2 on Q01");
      (match weil.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Two_qubit { qubits = ("Q01", "Q02"); gate = Linalg.Weil weyl }) ->
          assert_equal 0.1 weyl.a;
          assert_equal 0.2 weyl.b;
          assert_equal 0.3 weyl.c
      | _ -> assert_failure "expected Weil on Q01 Q02")
  | _ -> assert_failure "expected two operations"

let test_named_two_qubit_aliases _ =
  let aliases = [ "CZ"; "CNOT"; "iSWAP"; "SWAP"; "B" ] in
  List.iter
    (fun alias ->
      let source =
        Printf.sprintf
          {|{"operations":[{"op":"Abstract.%s","qubits":["Q01","Q02"]}]}|} alias
      in
      let program = Suqu_json.parse_string source in
      assert_equal 1 (List.length (operation_names program));
      match program.Compilation.operations with
      | [ operation ] -> (
          match operation.operation with
          | Compilation.Abstract (Compilation.Abstract_op.Two_qubit { qubits = ("Q01", "Q02"); _ }) -> ()
          | _ -> assert_failure ("expected two-qubit alias " ^ alias))
      | _ -> assert_failure "expected one operation")
    aliases

let test_source_validation _ =
  assert_input_error_with "operations[1].theta" (fun () ->
      Suqu_json.parse_string
        {|{"operations":[
          {"op":"Abstract.U3","qubits":["Q01"],"theta":0.1,"phi":0.2,"lambda":0.3},
          {"op":"Abstract.U3","qubits":["Q01"],"theta":true,"phi":0.2,"lambda":0.3}
        ]}|});
  assert_input_error_with "qubits[1]" (fun () ->
      Suqu_json.parse_string {|{"qubits":["Q01","Q01"],"operations":[]}|});
  assert_input_error_with "operations[0].qubits[1]" (fun () ->
      Suqu_json.parse_string
        {|{"qubits":["Q01"],"operations":[{"op":"Abstract.Measure","qubits":["Q01","Q02"]}]}|});
  assert_input_error_with "Abstract.Bogus" (fun () ->
      Suqu_json.parse_string
        {|{"operations":[{"op":"Abstract.Bogus","qubits":["Q01"]}]}|});
  assert_input_error_with "qualified name" (fun () ->
      Suqu_json.parse_string
        {|{"operations":[{"op":"U3","qubits":["Q01"],"theta":0,"phi":0,"lambda":0}]}|});
  assert_input_error_with "matrix" (fun () ->
      Suqu_json.parse_string
        {|{"operations":[{"op":"Abstract.SU2","qubits":["Q01"],"matrix":[[1,0],[0]]}]}|});
  assert_input_error_with "operations[0].matrix" (fun () ->
      Suqu_json.parse_string
        {|{"operations":[{"op":"Abstract.SU2","qubits":["Q01"],"matrix":[[1,0],[0,0]]}]}|});
  assert_input_error_with "duration_ns" (fun () ->
      Suqu_json.parse_string
        {|{"operations":[{"op":"Abstract.Idle","qubits":["Q01"],"duration_ns":0}]}|});
  assert_input_error_with "invalid JSON" (fun () ->
      Suqu_json.parse_string "{" |> fun _ -> failwith "unreachable")

let test_pipeline_cli_paths _ =
  let source =
    {|{"operations":[{"op":"Abstract.U3","qubits":["Q01"],"theta":0.1,"phi":0.2,"lambda":0.3}]}|}
  in
  let qcis =
    Pipeline.compile_string ~format:"suqu-json" ~target:"qcis" source
  in
  assert_bool "synthesized qcis program is nonempty"
    (List.length qcis.Compilation.operations > 0);
  let fake_target : Pipeline.target =
    {
      target_id = "fake";
      description = "no passes";
      passes = [];
      resolve = (fun named -> Pipeline.resolve_named Pipeline.qcis_target named);
    }
  in
  let registry =
    Pipeline.default_registry
    |> fun registry -> Pipeline.add_target registry fake_target
  in
  (match
     Pipeline.compile_string ~registry ~format:"suqu-json" ~target:"fake"
       source
   with
  | _ -> assert_failure "expected incomplete compilation"
  | exception Compilation.Incomplete_compilation incomplete ->
      let message = Compilation.incomplete_message incomplete in
      assert_bool "message names abstract op"
        (contains_substring ~needle:"Abstract.U3" message);
      assert_bool "message names target"
        (contains_substring ~needle:"Fake" message));
  let empty = Pipeline.compile_string ~format:"suqu-json" ~target:"qcis" {|{"operations":[]}|} in
  assert_equal 0 (List.length empty.Compilation.operations)

let suite =
  "p103 suqu-json"
  >::: [
         "u3 measure barrier idle" >:: test_u3_measure_barrier_idle;
         "su2 and weil" >:: test_su2_and_weil;
         "named two qubit aliases" >:: test_named_two_qubit_aliases;
         "source validation" >:: test_source_validation;
         "pipeline cli paths" >:: test_pipeline_cli_paths;
       ]

let () = run_test_tt_main suite
