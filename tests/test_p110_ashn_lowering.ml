open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P110_ASHN_FIXTURE" with
  | Some path -> path
  | None -> failwith "SUQU_P110_ASHN_FIXTURE is not set"

let fixture_json () = Yojson.Safe.from_file (fixture_path ())

let calibration_string frame =
  let json = fixture_json () in
  let open Yojson.Safe.Util in
  json |> member "calibrations" |> member frame |> Yojson.Safe.to_string

let calibration frame =
  Ashn_calibration.of_string ~num_modes:2 (calibration_string frame)

let contains haystack needle =
  let hlen = String.length haystack and nlen = String.length needle in
  if nlen = 0 then true
  else
    let found = ref false in
    for i = 0 to hlen - nlen do
      if not !found && String.sub haystack i nlen = needle then found := true
    done;
    !found

let expect_input_error ~name ~needle f =
  match f () with
  | () -> assert_failure (name ^ ": expected an input error")
  | exception Frontend.Input_error message ->
      assert_bool
        (Printf.sprintf "%s: expected %S in %S" name needle message)
        (contains message needle)

let expect_incomplete ~name f =
  match f () with
  | () -> assert_failure (name ^ ": expected incomplete compilation")
  | exception Compilation.Incomplete_compilation _ -> ()
  | exception Compilation.Invalid_operation message ->
      assert_failure
        (name ^ ": expected incomplete compilation, got invalid operation: "
        ^ message)

let single_program qubit =
  Ashn.make_program
    [
      Ashn.Single
        {
          line = 1;
          gate = Ashn.PiHalf;
          qubit;
          phase_rad = 0.0;
        };
      Ashn.Barrier { line = 2; targets = [ qubit ] };
      Ashn.Measure { line = 3; qubits = [ qubit ] };
    ]

let evolve_drive_samples (program : Ir.program) =
  match program.Ir.ops with
  | Ir.Evolve { drive_samples; _ } :: _ -> drive_samples
  | _ -> assert_failure "expected leading Evolve operation"

let test_incomplete_rejected _context =
  let table = calibration "rotating" in
  let abstract_program =
    Compilation.make_program
      [
        Compilation.located_abstract ~location:(Compilation.make_location 1)
          (Compilation.Single_qubit
             { qubit = "Q0"; gate = Compilation.single_qubit_x });
      ]
  in
  expect_incomplete ~name:"abstract single" (fun () ->
      ignore
        (Ashn_compile.compile_compilation_program table abstract_program));
  let foreign_program =
    Compilation.make_program
      [
        Compilation.located_physical ~location:(Compilation.make_location 2)
          (Compilation.make_physical_op ~isa:"qcis" ~name:"X2P"
             ~targets:[ "Q0" ] ());
      ]
  in
  expect_incomplete ~name:"foreign physical" (fun () ->
      ignore (Ashn_compile.compile_compilation_program table foreign_program))

let test_sample_dt_and_frame _context =
  let rotating = calibration "rotating" in
  let lab = calibration "lab" in
  let program = single_program "Q0" in
  let compiled = Ashn_compile.compile ~sample_dt:0.05 rotating program in
  assert_equal 1 (List.length (List.filter (function Ir.Evolve _ -> true | _ -> false) compiled.ops));
  expect_input_error ~name:"non-positive sample dt" ~needle:"finite and positive"
    (fun () -> ignore (Ashn_compile.compile ~sample_dt:(-0.1) rotating program));
  expect_input_error ~name:"lab sample dt too coarse" ~needle:"carrier period"
    (fun () -> ignore (Ashn_compile.compile ~frame:Ashn_calibration.Lab ~sample_dt:0.1 lab program));
  let compiled_lab = Ashn_compile.compile ~frame:Ashn_calibration.Lab lab program in
  assert_bool "lab lowering emits an evolution"
    (List.exists (function Ir.Evolve _ -> true | _ -> false) compiled_lab.ops)

let test_virtual_z_phase _context =
  let table = calibration "rotating" in
  let program = single_program "Q0" in
  let base = evolve_drive_samples (Ashn_compile.compile ~sample_dt:0.05 table program) in
  let vz =
    [
      {
        Ashn_schedule.at_instruction_index = 0;
        qubit = "Q0";
        radians = 0.7;
      };
    ]
  in
  let shifted =
    evolve_drive_samples
      (Ashn_compile.compile ~sample_dt:0.05 ~virtual_z_ops:vz table program)
  in
  let x0_base = Array.of_list (List.nth base 0)
  and y0_base = Array.of_list (List.nth base 1)
  and x0_shift = Array.of_list (List.nth shifted 0)
  and y0_shift = Array.of_list (List.nth shifted 1) in
  assert_bool "virtual-Z changes the local drive phase"
    (x0_base <> x0_shift || y0_base <> y0_shift);
  let c = cos 0.7 and s = sin 0.7 in
  let checked = ref 0 in
  for i = 0 to Array.length x0_base - 1 do
    let x = x0_base.(i).Ir.re and y = y0_base.(i).Ir.re in
    if abs_float x > 1e-12 || abs_float y > 1e-12 then begin
      let expected_x = x *. c -. y *. s in
      let expected_y = x *. s +. y *. c in
      assert_bool "rotated x component"
        (abs_float (x0_shift.(i).Ir.re -. expected_x) < 1e-9);
      assert_bool "rotated y component"
        (abs_float (y0_shift.(i).Ir.re -. expected_y) < 1e-9);
      incr checked
    end
  done;
  assert_bool "found nonzero samples" (!checked > 0)

let test_physical_program_lowers_and_measures _context =
  let table = calibration "rotating" in
  let program =
    Ashn.make_program
      [
        Ashn.B { line = 1; qubits = ("Q0", "Q1") };
        Ashn.Barrier { line = 2; targets = [ "Q0"; "Q1" ] };
        Ashn.Measure { line = 3; qubits = [ "Q0"; "Q1" ] };
      ]
  in
  let mixed =
    Compilation.make_program
      (List.map Ashn.physical_of_instruction program.Ashn.instructions)
  in
  let ir1 = Ashn_compile.compile table program in
  let ir2 = Ashn_compile.compile_compilation_program table mixed in
  let labels ops =
    List.filter_map
      (function
        | Ir.StoreResult { label; _ } -> Some label
        | _ -> None)
      ops
  in
  assert_equal
    [ "ashn_evolution"; "measurement_Q0_Q1_00"; "measurement_Q0_Q1_01";
      "measurement_Q0_Q1_10"; "measurement_Q0_Q1_11" ]
    (labels ir1.ops);
  assert_equal (labels ir1.ops) (labels ir2.ops)

let test_empty_program _context =
  let table = calibration "rotating" in
  let ir = Ashn_compile.compile table (Ashn.make_program []) in
  assert_equal 0 (List.length ir.ops)

let suite =
  "p110_ashn_lowering"
  >::: [
    "incomplete_rejected" >:: test_incomplete_rejected;
    "sample_dt_and_frame" >:: test_sample_dt_and_frame;
    "virtual_z_phase" >:: test_virtual_z_phase;
    "physical_program_lowers_and_measures" >:: test_physical_program_lowers_and_measures;
    "empty_program" >:: test_empty_program;
  ]

let () = run_test_tt_main suite
