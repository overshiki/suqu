(* P126: MEASURE is an exact alias for M, new QCIS gate families validate
   identically across OCaml and Python, and deferred opcodes are rejected with
   an explicit message. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P126_QCIS_ALIAS_FIXTURE" with
  | Some path -> path
  | None -> "tests/fixtures/p126_qcis_aliases.json"

let load_fixture () = Yojson.Safe.from_file (fixture_path ())

let json_field name json =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> assert_failure (Printf.sprintf "missing field %S" name))
  | _ -> assert_failure "fixture root must be a JSON object"

let string_list json =
  match json with
  | `List items ->
      List.map
        (function
          | `String value -> value
          | _ -> assert_failure "expected a list of strings")
        items
  | _ -> assert_failure "expected a JSON array"

let string_field name json =
  match json_field name json with
  | `String value -> value
  | _ -> assert_failure (Printf.sprintf "expected a string field %S" name)

let expect_input_error_exact expected action =
  match action () with
  | exception Frontend.Input_error actual -> assert_equal expected actual
  | _ ->
      assert_failure
        (Printf.sprintf "expected Input_error %S, but no error was raised"
           expected)

(* Build the model and calibration once; each alias pair is compiled with the
   same coupled circuit so the only textual difference is M versus MEASURE. *)
let compile_context fixture =
  let spec =
    Frontend.parse_circuit_spec (json_field "coupled_circuit" fixture)
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let calibration =
    Calibration.Table.of_json ~num_modes:2 (json_field "calibration_template" fixture)
  in
  (model, calibration)

let test_valid_programs _ =
  let fixture = load_fixture () in
  let programs = string_list (json_field "valid_programs" fixture) in
  List.iter
    (fun text ->
      let program = Qcis.parse text in
      let compilation = Qcis.to_compilation_program program in
      assert_bool "valid program must produce at least one operation"
        (compilation.operations <> []))
    programs

let test_invalid_programs _ =
  let fixture = load_fixture () in
  let cases =
    match json_field "invalid_programs" fixture with
    | `List items -> items
    | _ -> assert_failure "invalid_programs must be an array"
  in
  List.iter
    (fun case ->
      let text = string_field "program" case in
      let expected = string_field "error" case in
      expect_input_error_exact expected (fun () ->
          ignore (Qcis.parse text);
          ()))
    cases

let test_deferred_opcodes _ =
  let fixture = load_fixture () in
  let cases =
    match json_field "deferred_opcodes" fixture with
    | `List items -> items
    | _ -> assert_failure "deferred_opcodes must be an array"
  in
  List.iter
    (fun case ->
      let text = string_field "program" case in
      let expected = string_field "error" case in
      expect_input_error_exact expected (fun () ->
          ignore (Qcis.parse text);
          ()))
    cases

let test_measure_alias_matches_m _ =
  let fixture = load_fixture () in
  let pairs =
    match json_field "alias_pairs" fixture with
    | `List items -> items
    | _ -> assert_failure "alias_pairs must be an array"
  in
  let model, calibration = compile_context fixture in
  List.iter
    (fun pair ->
      let text_m = string_field "program_m" pair in
      let text_measure = string_field "program_measure" pair in
      let parsed_m = Qcis.parse text_m in
      let parsed_measure = Qcis.parse text_measure in
      assert_equal ~msg:"MEASURE must parse to exactly the same typed program"
        parsed_m.instructions parsed_measure.instructions;
      let compiled_m =
        Qcis_compile.compile model calibration parsed_m
      in
      let compiled_measure =
        Qcis_compile.compile model calibration parsed_measure
      in
      assert_equal ~msg:"MEASURE and M must compile to identical IR"
        (Ir.to_string compiled_m) (Ir.to_string compiled_measure);
      let compilation = Qcis.to_compilation_program parsed_measure in
      let measurements =
        List.filter_map
          (fun (operation : Compilation.located_operation) ->
            match operation.operation with
            | Compilation.Physical physical when physical.name = "M" ->
                Some physical.name
            | _ -> None)
          compilation.operations
      in
      assert_bool "MEASURE lowers to the canonical physical M operation"
        (measurements <> []))
    pairs

let test_block_legality_alias _ =
  let fixture = load_fixture () in
  let model, calibration = compile_context fixture in
  let compile_error text =
    match
      Qcis_compile.compile model calibration (Qcis.parse text)
    with
    | _ -> assert_failure "expected a terminal-measurement block error"
    | exception Frontend.Input_error message -> message
  in
  let error_m = compile_error "X Q01\nM Q01\n" in
  let error_measure = compile_error "X Q01\nMEASURE Q01\n" in
  assert_equal ~msg:"MEASURE and M must enforce the same block rule"
    error_m error_measure;
  let needle = "terminal measurement M must be the only instruction in its block" in
  let rec contains_at index =
    index + String.length needle <= String.length error_measure
    && (String.sub error_measure index (String.length needle) = needle
        || contains_at (index + 1))
  in
  assert_bool ("unexpected message: " ^ error_measure)
    (contains_at 0)

let suite =
  "p126_qcis_aliases"
  >::: [
         "valid programs" >:: test_valid_programs;
         "invalid programs" >:: test_invalid_programs;
         "deferred opcodes" >:: test_deferred_opcodes;
         "MEASURE matches M" >:: test_measure_alias_matches_m;
         "block legality alias" >:: test_block_legality_alias;
       ]

let () = run_test_tt_main suite
