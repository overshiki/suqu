open OUnit2
open Suqu

module Qcis_target_interface : Target.S = Qcis_target
module Ashn_target_interface : Target.S = Ashn_target

let contains_substring ~needle haystack =
  let needle_len = String.length needle in
  let haystack_len = String.length haystack in
  let rec check index =
    if index + needle_len > haystack_len then false
    else if String.sub haystack index needle_len = needle then true
    else check (index + 1)
  in
  needle_len = 0 || check 0

let test_default_registry_and_lookup _ =
  assert_equal [ "qcis" ] (Pipeline.format_ids Pipeline.default_registry);
  assert_equal [ "qcis"; "ashn" ] (Pipeline.target_ids Pipeline.default_registry);
  assert_bool "qcis format registered"
    (Option.is_some (Pipeline.find_format "qcis"));
  assert_bool "qcis target registered"
    (Option.is_some (Pipeline.find_target "qcis"));
  assert_bool "ashn target registered"
    (Option.is_some (Pipeline.find_target "ashn"));
  assert_equal Qcis_target.id Qcis_target_interface.id;
  assert_equal Ashn_target.id Ashn_target_interface.id;
  assert_equal (Compilation.isa_id_to_string Qcis_target.target.target_id)
    "qcis";
  assert_equal (Compilation.isa_id_to_string Ashn_target.target.target_id)
    "ashn";
  assert_equal None (Pipeline.find_format "missing");
  assert_equal None (Pipeline.find_target "missing")

let test_qcis_string_compiles_to_physical_ops _ =
  let source = "X Q01\nI Q01 20\nB Q01\nM Q01\n" in
  let compiled =
    Pipeline.compile_string ~format:"qcis" ~target:"qcis" source
  in
  assert_equal 4 (List.length compiled.operations);
  let names =
    List.map
      (fun (located : Compilation.located_operation) ->
        Compilation.qualified_name_to_string
          (Compilation.operation_name located.operation))
      compiled.operations
  in
  assert_equal [ "Qcis.X"; "Qcis.I"; "Qcis.B"; "Qcis.M" ] names;
  let lines =
    List.map
      (fun (located : Compilation.located_operation) ->
        match located.location with
        | Some (location : Compilation.location) -> location.line
        | None -> 0)
      compiled.operations
  in
  assert_equal [ 1; 2; 3; 4 ] lines;
  let qcis_program = Qcis.of_compilation_program compiled in
  let expected = Qcis.parse source in
  assert_equal expected.instructions qcis_program.instructions;
  assert_equal expected.blocks qcis_program.blocks

let test_qcis_alias_resolution_and_conversion _ =
  let parsed = Qcis.parse "Y2P Q02\nX2M Q01\n" in
  let compilation = Qcis.to_compilation_program parsed in
  assert_equal 2 (List.length compilation.operations);
  let roundtrip = Qcis.of_compilation_program compilation in
  assert_equal parsed.instructions roundtrip.instructions;
  assert_equal parsed.blocks roundtrip.blocks

let test_incomplete_abstract_result_is_rejected _ =
  let abstract_program =
    Compilation.make_program
      [
        Compilation.located_abstract ~location:(Compilation.make_location 7)
          (Compilation.abstract_single_qubit "Q01"
             (Compilation.make_u3 0.5 0.2 0.1));
      ]
  in
  let target : Pipeline.target =
    {
      target_id = Compilation.isa_id_of_string "fake";
      description = "fake incomplete target";
      passes = [];
      resolve = (fun _ -> abstract_program);
    }
  in
  let registry =
    Pipeline.add_target Pipeline.empty_registry target
    |> fun registry ->
    Pipeline.add_format registry
      {
        Pipeline.format_id = "fake";
        description = "empty fake format";
        parse_string = (fun _ -> { Pipeline.operations = [] });
        parse_file = (fun _ -> { Pipeline.operations = [] });
      }
  in
  match
    Pipeline.compile_string ~registry ~format:"fake" ~target:"fake" ""
  with
  | _ -> assert_failure "expected incomplete compilation rejection"
  | exception Compilation.Incomplete_compilation incomplete ->
      assert_equal [ "fake" ]
        (List.map Compilation.isa_id_to_string [ incomplete.target ]);
      assert_equal 1 (List.length incomplete.remaining);
      let message = Compilation.incomplete_message incomplete in
      assert_bool ("gate name in message: " ^ message)
        (contains_substring ~needle:"Abstract.U3" message);
      assert_bool ("line in message: " ^ message)
        (contains_substring ~needle:"line 7" message);
      assert_bool ("target in message: " ^ message)
        (contains_substring ~needle:"target Fake" message)

let test_foreign_physical_result_is_rejected _ =
  let foreign_program =
    Compilation.make_program
      [
        Compilation.located_physical
          (Compilation.make_physical_op ~isa:"ashn" ~name:"B"
             ~targets:[ "Q01"; "Q02" ] ());
      ]
  in
  let target : Pipeline.target =
    {
      target_id = Compilation.isa_id_of_string "qcis";
      description = "fake foreign target";
      passes = [];
      resolve = (fun _ -> foreign_program);
    }
  in
  let registry =
    Pipeline.add_target Pipeline.empty_registry target
    |> fun registry -> Pipeline.add_format registry Pipeline.qcis_format
  in
  match Pipeline.compile_string ~registry ~format:"qcis" ~target:"qcis" "" with
  | _ -> assert_failure "expected foreign physical rejection"
  | exception Compilation.Incomplete_compilation incomplete ->
      (match List.hd incomplete.remaining with
      | { Compilation.reason = Foreign_physical "ashn"; _ } -> ()
      | _ -> assert_failure "expected foreign physical rejection reason");
      let message = Compilation.incomplete_message incomplete in
      assert_bool ("foreign target named: " ^ message)
        (contains_substring ~needle:"Ashn" message)

let test_target_pass_list_runs_before_completion _ =
  let abstract_program =
    Compilation.make_program
      [
        Compilation.located_abstract ~location:(Compilation.make_location 3)
          (Compilation.abstract_single_qubit "Q01"
             (Compilation.make_u3 1.0 0.0 0.0));
      ]
  in
  let pass : Compilation.pass =
    {
      name = "fake-lower";
      target = Some "fake";
      run =
        (fun program ->
          let operations =
            List.map
              (fun (located : Compilation.located_operation) ->
                let location = located.location in
                Compilation.located_physical ?location
                  (Compilation.make_physical_op ~isa:"fake" ~name:"U3"
                     ~targets:[ "Q01" ] ()))
              program.operations
          in
          Compilation.make_pass_result ~rewritten:1
            ~notes:[ "fake lowered" ] (Compilation.make_program operations));
    }
  in
  let target : Pipeline.target =
    {
      target_id = Compilation.isa_id_of_string "fake";
      description = "fake pass target";
      passes = [ pass ];
      resolve = (fun _ -> abstract_program);
    }
  in
  let registry =
    Pipeline.add_target Pipeline.empty_registry target
    |> fun registry ->
    Pipeline.add_format registry
      {
        Pipeline.format_id = "fake";
        description = "empty fake format";
        parse_string = (fun _ -> { Pipeline.operations = [] });
        parse_file = (fun _ -> { Pipeline.operations = [] });
      }
  in
  let compiled =
    Pipeline.compile_string ~registry ~format:"fake" ~target:"fake" ""
  in
  assert_equal 1 (List.length compiled.operations);
  let located = List.hd compiled.operations in
  assert_equal "Fake.U3"
    (Compilation.qualified_name_to_string
       (Compilation.operation_name located.operation))

let test_unknown_format_and_target _ =
  let expect_input_error f =
    match f () with
    | _ -> assert_failure "expected input error"
    | exception Frontend.Input_error message ->
        assert_bool "message non-empty" (String.length message > 0)
  in
  expect_input_error (fun () ->
      Pipeline.compile_string ~format:"bogus" ~target:"qcis" "X Q01\n");
  expect_input_error (fun () ->
      Pipeline.compile_string ~format:"qcis" ~target:"bogus" "X Q01\n");
  assert_raises (Invalid_argument "duplicate format qcis")
    (fun () -> Pipeline.add_format Pipeline.default_registry Pipeline.qcis_format);
  assert_raises (Invalid_argument "duplicate target qcis")
    (fun () -> Pipeline.add_target Pipeline.default_registry Pipeline.qcis_target)

let suite =
  "p102 pipeline"
  >::: [
         "default registry and lookup" >:: test_default_registry_and_lookup;
         "qcis string compiles to physical ops"
         >:: test_qcis_string_compiles_to_physical_ops;
         "qcis conversion roundtrip" >:: test_qcis_alias_resolution_and_conversion;
         "incomplete abstract result rejected"
         >:: test_incomplete_abstract_result_is_rejected;
         "foreign physical result rejected"
         >:: test_foreign_physical_result_is_rejected;
         "target pass list runs" >:: test_target_pass_list_runs_before_completion;
         "unknown format and target" >:: test_unknown_format_and_target;
       ]

let () = run_test_tt_main suite
