open OUnit2
open Suqu

let spec : Ast.circuit_spec =
  {
    Ast.structure_index = [ 1 ];
    capacitance = [| [| 80e-15 |] |];
    inductance = [| [| 1e20 |] |];
    resistance = [| [| 10000.0 |] |];
    flux = [| [| 0.125 |] |];
    trunc_ener_level = [ 3 ];
    junc_ratio = [| [| 1.2 |] |];
  }

let json_number = function
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> assert_failure "expected a JSON number"

let scalar_of_json = function
  | `Float value -> Ir.real value
  | `Int value -> Ir.real (float_of_int value)
  | `List [ re; im ] -> Ir.complex (json_number re) (json_number im)
  | _ -> assert_failure "expected a scalar"

type evolve_info = {
  drive_operands : int list;
  drive_samples : Ir.scalar list list;
  initial_state : Ir.vector option;
}

type gate_info = {
  phase_shift_rad : float;
  gate_basis_operands : int list;
  gate_drive_samples : Ir.scalar list;
}

let find_evolve program =
  let rec loop = function
    | [] -> assert_failure "no evolve operation"
    | Ir.Evolve evolve :: _ ->
        {
          drive_operands = evolve.drive_operands;
          drive_samples = evolve.drive_samples;
          initial_state = evolve.initial_state;
        }
    | _ :: rest -> loop rest
  in
  loop program.Ir.ops

let find_gate program =
  let rec loop = function
    | [] -> assert_failure "no gate_fidelity operation"
    | Ir.GateFidelity gate :: _ ->
        {
          phase_shift_rad = gate.phase_shift_rad;
          gate_basis_operands = gate.basis_operands;
          gate_drive_samples = gate.drive_samples;
        }
    | _ :: rest -> loop rest
  in
  loop program.Ir.ops

let check_case fixture case_json =
  let case =
    match case_json with `Assoc fields -> fields | _ -> assert_failure "case must be an object"
  in
  let name =
    match List.assoc "name" case with
    | `String value -> value
    | _ -> assert_failure "case name"
  in
  let tolerance =
    match List.assoc "tolerance" fixture with
    | `Assoc fields -> fields
    | _ -> assert_failure "tolerance"
  in
  let relative = json_number (List.assoc "relative" tolerance) in
  let absolute = json_number (List.assoc "absolute" tolerance) in
  let check_sample expected actual =
    let expected = scalar_of_json expected in
    assert_bool
      (Printf.sprintf "%s sample real" name)
      (Float.abs (expected.Ir.re -. actual.Ir.re) <= absolute +. (relative *. Float.abs expected.Ir.re));
    assert_bool
      (Printf.sprintf "%s sample imag" name)
      (Float.abs (expected.Ir.im -. actual.Ir.im) <= absolute +. (relative *. Float.abs expected.Ir.im))
  in
  let drive = List.assoc "drive" case in
  let kind = match List.assoc "kind" case with `String v -> v | _ -> assert_failure "kind" in
  let expected_rows =
    match List.assoc "expected_samples" case with
    | `List rows -> rows
    | _ -> assert_failure "expected_samples"
  in
  let model = Hamiltonian.of_circuit_spec spec in
  let check_rows rows =
    assert_equal ~msg:(name ^ " row count") (List.length expected_rows) (List.length rows);
    List.iter2
      (fun expected_row actual_row ->
        let expected_row =
          match expected_row with `List values -> values | _ -> assert_failure "expected row"
        in
        assert_equal ~msg:(name ^ " sample count") (List.length expected_row) (List.length actual_row);
        List.iter2 check_sample expected_row actual_row)
      expected_rows rows
  in
  if kind = "drive" then begin
    let program = Frontend.compile_drive_model model drive in
    let evolve = find_evolve program in
    assert_equal ~msg:(name ^ " drive operands")
      (json_number (List.assoc "expected_drive_operands" case))
      (float_of_int (List.length evolve.drive_operands));
    check_rows evolve.drive_samples;
    (match List.assoc "expected_initial_state" case with
     | `Null -> assert_equal ~msg:(name ^ " initial_state") None evolve.initial_state
     | `List values ->
         let expected = Array.of_list (List.map scalar_of_json values) in
         let actual = Option.get evolve.initial_state in
         assert_equal ~msg:(name ^ " initial ket length") (Array.length expected) (Array.length actual);
         Array.iteri
           (fun index value ->
             assert_bool
               (Printf.sprintf "%s initial[%d]" name index)
               (Float.abs (value.Ir.re -. actual.(index).Ir.re) <= absolute +. relative);
             assert_bool
               (Printf.sprintf "%s initial imag[%d]" name index)
               (Float.abs actual.(index).Ir.im <= absolute +. relative))
           expected
     | _ -> assert_failure "expected_initial_state");
    let expected_frame = List.assoc "expected_frame" case in
    (match expected_frame with
     | `String "rotating" ->
         assert_bool (name ^ " has an eigenbasis operation")
           (List.exists (function Ir.DiagonalizeOperand _ -> true | _ -> false) program.Ir.ops)
     | `String "lab" -> ()
     | _ -> assert_failure "expected_frame");
  end
  else begin
    let gate_fields =
      match List.assoc "gate" case with
      | `Assoc fields -> fields
      | _ -> assert_failure "gate"
    in
    let field key = List.assoc key gate_fields in
    let request =
      match drive with
      | `Assoc fields ->
          `Assoc
            (fields
            @ [
                ("f01_ghz", field "f01_ghz");
                ("target_unitary", field "target_unitary");
                ("basis", field "basis");
              ])
      | _ -> assert_failure "drive must be an object"
    in
    let program = Frontend.compile_gate_model model request in
    let gate_info = find_gate program in
    assert_bool (name ^ " gate phase shift")
      (Float.abs
         (json_number (List.assoc "expected_phase_shift_rad" case)
         -. gate_info.phase_shift_rad)
       <= 1e-12 +. 1e-12 *. Float.abs gate_info.phase_shift_rad);
    assert_equal ~msg:(name ^ " gate basis operands")
      (int_of_float (json_number (List.assoc "expected_basis_operands" case)))
      (List.length gate_info.gate_basis_operands);
    check_rows [ gate_info.gate_drive_samples ]
  end

let test_p85_carrier fixture =
  let fixture = Yojson.Safe.from_string fixture in
  let assoc =
    match fixture with `Assoc fields -> fields | _ -> assert_failure "fixture must be an object"
  in
  let cases =
    match List.assoc "cases" assoc with
    | `List values -> values
    | _ -> assert_failure "cases"
  in
  List.iter (fun case -> check_case assoc case) cases

let suite =
  "p85_carrier"
  >::: [
         "independent_samples" >:: (fun _ ->
             let path = Sys.getenv "SUQU_P85_CARRIER" in
             let channel = open_in path in
             let content = really_input_string channel (in_channel_length channel) in
             close_in channel;
             test_p85_carrier content);
       ]

let () = run_test_tt_main suite
