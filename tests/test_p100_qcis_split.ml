open OUnit2
open Suqu

let contains_substring ~needle haystack =
  let needle_length = String.length needle in
  let haystack_length = String.length haystack in
  let rec search index =
    if index + needle_length > haystack_length then false
    else if String.sub haystack index needle_length = needle then true
    else search (index + 1)
  in
  needle_length = 0 || search 0

let expect_input_error f needle =
  match f () with
  | _ -> assert_failure (Printf.sprintf "expected input error containing %S" needle)
  | exception Frontend.Input_error message ->
      assert_bool
        (Printf.sprintf "expected %S in %S" needle message)
        (contains_substring ~needle message)

let test_format_preserves_names_and_lines _ =
  let source =
    "# header comment\n\nX Q01\nRZ Q02\nUNKNOWN Q03 a b\n  # ignored\nB Q01 Q02\n"
  in
  let program = Qcis_format.parse source in
  let operations = program.operations in
  assert_equal 4 (List.length operations);
  let check index line name arguments =
    let operation = List.nth operations index in
    assert_equal line operation.Qcis_format.line ~printer:string_of_int;
    assert_equal name operation.Qcis_format.name;
    assert_equal arguments operation.Qcis_format.arguments
  in
  check 0 3 "X" [ "Q01" ];
  check 1 4 "RZ" [ "Q02" ];
  check 2 5 "UNKNOWN" [ "Q03"; "a"; "b" ];
  check 3 7 "B" [ "Q01"; "Q02" ]

let test_format_accepts_anything_syntax_and_isa_rejects _ =
  let cases =
    [
      ("RZ Q01\n", [ "line 1"; "RZ" ]);
      ("NOT_A_GATE Q01\n", [ "line 1"; "NOT_A_GATE" ]);
      ("X\n", [ "line 1"; "exactly one" ]);
      ("X Q01 Q02\n", [ "line 1"; "exactly one" ]);
      ("X not_a_target\n", [ "line 1"; "invalid qubit target" ]);
      ("CZ Q01\n", [ "line 1"; "invalid coupler target" ]);
      ("M Q01\nX Q01\n", [ "line 2"; "instruction after terminal measurement" ]);
      ("M Q01\nM Q02\n", [ "line 2"; "only one terminal measurement" ]);
      ("M Q01 Q01\n", [ "line 1"; "duplicate measurement" ]);
      ("B\n", [ "line 1"; "barrier B requires at least one target" ]);
      ("B Q01 Q01\n", [ "line 1"; "duplicate barrier" ]);
      ("B Q01 bad\n", [ "line 1"; "invalid barrier target" ]);
      ("I Q01 abc\n", [ "line 1"; "idle duration" ]);
      ("I Q01 0\n", [ "line 1"; "idle duration" ]);
      ("I Q01 nan\n", [ "line 1"; "idle duration" ]);
    ]
  in
  List.iter
    (fun (source, needles) ->
      let raw = Qcis_format.parse source in
      assert_bool (Printf.sprintf "format should preserve %S" source)
        (raw.operations <> []);
      let resolve_line =
        try
          ignore (Qcis.resolve raw);
          None
        with Frontend.Input_error message -> Some message
      in
      match resolve_line with
      | None ->
          assert_failure (Printf.sprintf "expected ISA rejection for %S" source)
      | Some message ->
          List.iter
            (fun needle ->
              assert_bool
                (Printf.sprintf "expected %S in %S" needle message)
                (contains_substring ~needle message))
            needles)
    cases

let test_resolve_matches_parse _ =
  let source =
    {|X Q01
Y Q02
I Q01 12.5
CZ G0102
B Q01 Q02 G0102
X2P Q02
B Q01 Q02
M Q01 Q02
|}
  in
  let raw = Qcis_format.parse source in
  let resolved = Qcis.resolve raw in
  let parsed = Qcis.parse source in
  assert_equal parsed.instructions resolved.instructions;
  assert_equal parsed.blocks resolved.blocks;
  assert_equal 3 (List.length resolved.blocks);
  let first = List.hd resolved.instructions in
  (match first with
  | Qcis.Gate { line; gate; qubit } ->
      assert_equal 1 line;
      assert_equal Qcis.Gate.X gate;
      assert_equal "Q01" qubit
  | _ -> assert_failure "expected first instruction to be X Q01")

let test_resolved_ast_preserves_unknown_until_isa_layer _ =
  let source = "RZ Q01\n" in
  let raw = Qcis_format.parse source in
  let operation = List.hd raw.operations in
  assert_equal "RZ" operation.Qcis_format.name;
  assert_equal [ "Q01" ] operation.Qcis_format.arguments;
  expect_input_error (fun () -> Qcis.resolve raw) "line 1";
  expect_input_error (fun () -> Qcis.resolve raw) "RZ"

let test_gate_metadata_phases_and_virtual_z_conventions _ =
  let names =
    [
      (Qcis.Gate.X, "X");
      (Qcis.Gate.Y, "Y");
      (Qcis.Gate.X2P, "X2P");
      (Qcis.Gate.X2M, "X2M");
      (Qcis.Gate.Y2P, "Y2P");
      (Qcis.Gate.Y2M, "Y2M");
    ]
  in
  List.iter
    (fun (gate, name) ->
      assert_equal name (Qcis.Gate.name gate);
      assert_equal (Some gate) (Qcis.Gate.of_string name))
    names;
  assert_equal None (Qcis.Gate.of_string "RZ");
  assert_equal 0.0 (Qcis.Gate.phase_rad Qcis.Gate.X);
  assert_equal 0.0 (Qcis.Gate.phase_rad Qcis.Gate.X2P);
  assert_equal (Float.pi /. 2.0) (Qcis.Gate.phase_rad Qcis.Gate.Y);
  assert_equal (Float.pi /. 2.0) (Qcis.Gate.phase_rad Qcis.Gate.Y2P);
  assert_equal Float.pi (Qcis.Gate.phase_rad Qcis.Gate.X2M);
  assert_equal (-.Float.pi /. 2.0) (Qcis.Gate.phase_rad Qcis.Gate.Y2M);
  assert_equal 1.25 (Qcis.Gate.drive_phase_rad Qcis.Gate.X ~virtual_z_rad:1.25);
  assert_equal (Float.pi /. 2.0 +. 1.25)
    (Qcis.Gate.drive_phase_rad Qcis.Gate.Y ~virtual_z_rad:1.25);
  assert_equal 1.25 (Qcis.measurement_basis_rad ~virtual_z_rad:1.25);
  List.iter
    (fun gate ->
      assert_equal (Qcis.Gate.phase_rad gate)
        (Pulse_schedule.gate_phase_rad gate))
    (List.map fst names)

let test_target_predicates _ =
  assert_bool "Q01 is qubit" (Qcis_format.is_qubit "Q01");
  assert_bool "Q is not qubit" (not (Qcis_format.is_qubit "Q"));
  assert_bool "Q1a is not qubit" (not (Qcis_format.is_qubit "Q1a"));
  assert_bool "G0102 is coupler" (Qcis_format.is_coupler "G0102");
  assert_bool "R01 is readout" (Qcis_format.is_readout "R01");
  assert_bool "G0102 is agent" (Qcis_format.is_agent "G0102");
  assert_bool "bad is not agent" (not (Qcis_format.is_agent "bad"));
  assert_bool "Qcis.is_qubit matches format" (Qcis.is_qubit "Q01");
  assert_bool "Qcis.is_coupler matches format" (Qcis.is_coupler "G0102");
  assert_bool "Qcis.is_readout matches format" (Qcis.is_readout "R01")

let test_validate_program_rejects_manual_structural_errors _ =
  let barrier = Qcis.Barrier { line = 1; targets = [] } in
  let invalid_barrier =
    { Qcis.instructions = [ barrier ]; blocks = [] }
  in
  expect_input_error
    (fun () -> Qcis.validate_program invalid_barrier)
    "barrier B requires at least one target";
  let invalid_terminal =
    {
      Qcis.instructions =
        [
          Qcis.Measure { line = 1; qubits = [ "Q01" ] };
          Qcis.Gate { line = 2; gate = Qcis.Gate.X; qubit = "Q01" };
        ];
      blocks = [];
    }
  in
  expect_input_error
    (fun () -> Qcis.validate_program invalid_terminal)
    "line 2"

let test_parse_file_uses_format_then_isa _ =
  let path = Filename.temp_file "qcis_p100" ".qcis" in
  Fun.protect
    ~finally:(fun () -> if Sys.file_exists path then Sys.remove path)
    (fun () ->
      let channel = open_out_bin path in
      output_string channel "# comment\nRZ Q01\n";
      close_out channel;
      expect_input_error (fun () -> Qcis.parse_file path) "RZ";
      let raw = Qcis_format.parse_file path in
      assert_equal 1 (List.length raw.operations);
      assert_equal "RZ" (List.hd raw.operations).name)

let tests =
  "p100 qcis format ISA split"
  >::: [
         "format preserves names and lines" >:: test_format_preserves_names_and_lines;
         "format/syntax and ISA rejection split"
         >:: test_format_accepts_anything_syntax_and_isa_rejects;
         "resolve matches parse" >:: test_resolve_matches_parse;
         "resolved AST preserves unknown until ISA layer"
         >:: test_resolved_ast_preserves_unknown_until_isa_layer;
         "gate metadata phases and virtual-Z conventions"
         >:: test_gate_metadata_phases_and_virtual_z_conventions;
         "target predicates" >:: test_target_predicates;
         "validate_program rejects manual structural errors"
         >:: test_validate_program_rejects_manual_structural_errors;
         "parse_file uses format then ISA" >:: test_parse_file_uses_format_then_isa;
       ]

let () = run_test_tt_main tests
