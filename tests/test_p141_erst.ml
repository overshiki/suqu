(* P141: standalone QCIS ERST Qnn instruction using the calibrated rst.e_rst
   sideband descriptor, with unchanged LRU/RST behaviour. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P141_ERST_FIXTURE" with
  | Some path -> path
  | None -> Filename.concat (Sys.getcwd ()) "fixtures/p141_erst.json"

let fixture = lazy (Yojson.Safe.from_file (fixture_path ()))

let failf fmt = Printf.ksprintf failwith fmt

let json_field name (json : Yojson.Safe.t) : Yojson.Safe.t =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> failf "fixture missing field %S" name)
  | _ -> failf "fixture value is not an object (expected field %S)" name

let json_opt_field name (json : Yojson.Safe.t) : Yojson.Safe.t option =
  match json with
  | `Assoc fields -> List.assoc_opt name fields
  | _ -> None

let string_value name json =
  match json with
  | `String value -> value
  | _ -> failf "fixture field %S is not a string" name

let number_value name json =
  match json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> failf "fixture field %S is not a number" name

let int_value name json =
  match json with
  | `Int value -> value
  | _ -> failf "fixture field %S is not an int" name

let list_value name json =
  match json with
  | `List values -> values
  | _ -> failf "fixture field %S is not a list" name

let json_string name json = string_value name (json_field name json)
let json_number name json = number_value name (json_field name json)
let json_int name json = int_value name (json_field name json)
let json_list name json = list_value name (json_field name json)
let json_strings name json = List.map (string_value name) (json_list name json)

let tolerance () = json_number "tolerance" (Lazy.force fixture)

let assert_close ~eps ~message actual expected =
  let scale = Float.max 1.0 (Float.max (Float.abs actual) (Float.abs expected)) in
  if Float.abs (actual -. expected) > eps *. scale then
    assert_failure
      (Printf.sprintf "%s: expected %.17g, got %.17g" message expected actual)

let contains_lowercase haystack needle =
  let haystack = String.lowercase_ascii haystack in
  let needle = String.lowercase_ascii needle in
  let length = String.length needle in
  let rec search index =
    if index + length > String.length haystack then false
    else if String.sub haystack index length = needle then true
    else search (index + 1)
  in
  search 0

let expect_input_error ~name ~needles thunk =
  try
    ignore (thunk ());
    assert_failure (name ^ ": expected Frontend.Input_error")
  with
  | Frontend.Input_error message ->
      List.iter
        (fun needle ->
          assert_bool
            (Printf.sprintf "%s: expected %S in error %S" name needle message)
            (contains_lowercase message needle))
        needles

let calibration_of_json ?num_modes json =
  Calibration.Table.of_json ?num_modes json

let expected_sparse_matrix ~dim ~(entries : Yojson.Safe.t list) :
    Linalg.matrix =
  let matrix = Array.make_matrix dim dim (Linalg.complex 0.0 0.0) in
  List.iter
    (function
      | `List [ `Int row; `Int col; `Float re; `Float im ] ->
          matrix.(row).(col) <- Linalg.complex re im
      | _ -> failwith "malformed sparse matrix fixture entry")
    entries;
  matrix

let linalg_of_ir (matrix : Ir.matrix) : Linalg.matrix =
  Array.map
    (fun row -> Array.map (fun (c : Ir.complex) -> Linalg.complex c.re c.im) row)
    matrix

let assert_matrix_close ~eps ~name (actual : Linalg.matrix)
    (expected : Linalg.matrix) =
  let rows = Array.length expected in
  assert_equal ~msg:(name ^ ": rows") rows (Array.length actual);
  for row = 0 to rows - 1 do
    let cols = Array.length expected.(row) in
    assert_equal ~msg:(name ^ ": cols") cols (Array.length actual.(row));
    for col = 0 to cols - 1 do
      let got : Linalg.complex = actual.(row).(col) in
      let want : Linalg.complex = expected.(row).(col) in
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].re" name row col)
        got.re want.re;
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].im" name row col)
        got.im want.im
    done
  done

let evolve_of_program (program : Ir.program) =
  let found = ref None in
  List.iteri
    (fun index op ->
      match op with
      | Ir.Evolve
          {
            static_hamiltonian;
            static_hamiltonian_operand;
            drive_operators;
            drive_operands;
            drive_samples;
            time_points;
            initial_state;
            initial_state_operand;
            collapse_operators;
            collapse_operands;
          } ->
          if !found <> None then assert_failure "expected a single Evolve op";
          found :=
            Some
              ( index,
                static_hamiltonian,
                static_hamiltonian_operand,
                drive_operators,
                drive_operands,
                drive_samples,
                time_points,
                initial_state,
                initial_state_operand,
                collapse_operators,
                collapse_operands )
      | _ -> ())
    program.Ir.ops;
  match !found with
  | Some value -> value
  | None -> failwith "expected an Evolve op"

let float_values name value =
  List.map (number_value name) (list_value name value)

let float_list name json = float_values name (json_field name json)

let sparse_rows name json =
  List.map
    (fun row ->
      match row with
      | `List entries -> entries
      | _ -> failf "%s is not a sparse matrix" name)
    (json_list name json)

let check_evolve_against_case ~eps ~name ~calibration ~program_text
    ~(case : Yojson.Safe.t) =
  let dim = json_int "dim" case in
  let program = Qcis.parse program_text in
  let compiled =
    Qcis_compile.compile_from_calibration calibration program
  in
  let ( _evolve_index,
        static_hamiltonian,
        static_hamiltonian_operand,
        drive_operators,
        drive_operands,
        drive_samples,
        time_points,
        initial_state,
        initial_state_operand,
        collapse_operators,
        collapse_operands ) =
    evolve_of_program compiled
  in
  assert_equal ~msg:(name ^ ": no static operand") None
    static_hamiltonian_operand;
  assert_equal ~msg:(name ^ ": no drive operands") [] drive_operands;
  assert_equal ~msg:(name ^ ": no collapse operands") [] collapse_operands;
  assert_equal ~msg:(name ^ ": no initial state operand") None
    initial_state_operand;
  let static_expected =
    expected_sparse_matrix ~dim
      ~entries:(json_list "static_hamiltonian_sparse" case)
  in
  assert_matrix_close ~eps ~name:(name ^ ": emitted static Hamiltonian")
    (linalg_of_ir (Option.get static_hamiltonian))
    static_expected;
  let expected_time_points = float_list "time_points" case in
  assert_equal ~msg:(name ^ ": time point count")
    (List.length expected_time_points)
    (Array.length time_points);
  List.iteri
    (fun index value ->
      assert_close ~eps
        ~message:(Printf.sprintf "%s: time_points[%d]" name index)
        time_points.(index) value)
    expected_time_points;
  let drive_expected = sparse_rows "drive_operators_sparse" case in
  assert_equal ~msg:(name ^ ": drive operator count")
    (List.length drive_expected)
    (List.length drive_operators);
  assert_equal ~msg:(name ^ ": drive sample rows")
    (List.length drive_expected)
    (List.length drive_samples);
  let sample_rows =
    List.map
      (fun row -> float_values "drive_samples" row)
      (json_list "drive_samples" case)
  in
  assert_equal ~msg:(name ^ ": fixture sample rows")
    (List.length drive_expected)
    (List.length sample_rows);
  List.iteri
    (fun index entries ->
      let expected = expected_sparse_matrix ~dim ~entries in
      assert_matrix_close ~eps
        ~name:(Printf.sprintf "%s: emitted drive %d" name index)
        (linalg_of_ir (List.nth drive_operators index))
        expected;
      let got_samples = List.nth drive_samples index in
      let want_samples = List.nth sample_rows index in
      assert_equal ~msg:(Printf.sprintf "%s: sample row %d count" name index)
        (Array.length time_points)
        (List.length got_samples);
      assert_equal
        ~msg:(Printf.sprintf "%s: fixture sample row %d count" name index)
        (List.length want_samples)
        (List.length got_samples);
      List.iteri
        (fun time_index (got : Ir.scalar) ->
          assert_close ~eps
            ~message:
              (Printf.sprintf "%s: drive %d sample[%d].im" name index
                 time_index)
            got.im 0.0;
          assert_close ~eps
            ~message:
              (Printf.sprintf "%s: drive %d sample[%d].re" name index
                 time_index)
            got.re
            (List.nth want_samples time_index))
        got_samples)
    drive_expected;
  let collapse_expected = json_list "collapse_operator_sparse" case in
  assert_equal ~msg:(name ^ ": collapse operator count") 1
    (List.length collapse_operators);
  assert_matrix_close ~eps ~name:(name ^ ": collapse operator")
    (linalg_of_ir (List.hd collapse_operators))
    (expected_sparse_matrix ~dim ~entries:collapse_expected);
  let initial_index = json_int "initial_g0_index" case in
  assert_equal ~msg:(name ^ ": initial state length") dim
    (Array.length (Option.get initial_state));
  Array.iteri
    (fun index (value : Ir.scalar) ->
      assert_close ~eps
        ~message:(Printf.sprintf "%s: initial state[%d].re" name index)
        value.re
        (if index = initial_index then 1.0 else 0.0);
      assert_close ~eps
        ~message:(Printf.sprintf "%s: initial state[%d].im" name index)
        value.im 0.0)
    (Option.get initial_state)

let test_provenance _ =
  let fixture = Lazy.force fixture in
  assert_equal ~msg:"schema" "suqu.p141_erst.v1" (json_string "schema" fixture);
  let provenance = json_field "provenance" fixture in
  assert_equal (json_string "reference_class" provenance)
    "independent_numpy_scipy";
  assert_bool "fixture must not import qutip"
    (not
       (match json_opt_field "imports_qutip" provenance with
       | Some (`Bool value) -> value
       | _ -> false));
  assert_bool "fixture must not use engine output as reference"
    (not
       (match json_opt_field "uses_engine_output_as_reference" provenance with
       | Some (`Bool value) -> value
       | _ -> false))

let test_syntax _ =
  let program = Qcis.parse "ERST Q01\n" in
  assert_equal ~msg:"instruction count" 1 (List.length program.instructions);
  (match program.instructions with
  | [ Qcis.Erst { line = 1; qubit = "Q01" } ] -> ()
  | _ -> assert_failure "expected a single Erst instruction");
  assert_bool "is reset program" (Qcis_lower_reset.is_reset_program program);
  let physical = Qcis.to_compilation_program program in
  (match physical.Compilation.operations with
  | [ { Compilation.operation = Compilation.Physical operation; _ } ] ->
      assert_equal ~msg:"physical name" "ERST"
        operation.Compilation.Physical_op.name;
      assert_equal ~msg:"physical targets" [ "Q01" ]
        operation.Compilation.Physical_op.targets;
      let roundtrip = Qcis.of_compilation_program physical in
      (match roundtrip.instructions with
      | [ Qcis.Erst { qubit = "Q01"; _ } ] -> ()
      | _ -> assert_failure "ERST roundtrip changed the instruction")
  | _ -> assert_failure "expected one physical operation");
  List.iter
    (fun (source, needles) ->
      expect_input_error ~name:source ~needles (fun () ->
          Qcis.parse source))
    [
      ("ERST\n", [ "ERST"; "takes exactly one Q target" ]);
      ("ERST Q01 Q02\n", [ "ERST"; "takes exactly one Q target" ]);
      ("ERST G01\n", [ "invalid qubit target"; "G01" ]);
    ]

let test_schedule _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration =
    calibration_of_json ~num_modes:1 (json_field "calibration" fixture)
  in
  let schedule_json = json_field "schedule" fixture in
  let program = Qcis.parse (json_string "program" schedule_json) in
  let schedule = Pulse_schedule.schedule program calibration in
  assert_close ~eps ~message:"schedule total duration"
    schedule.total_duration_ns
    (json_number "total_duration_ns" schedule_json);
  assert_equal ~msg:"block duration count"
    (List.length (json_list "block_durations_ns" schedule_json))
    (List.length schedule.blocks);
  List.iteri
    (fun index block ->
      assert_close ~eps
        ~message:(Printf.sprintf "block %d duration" index)
        block.Pulse_schedule_core.duration_ns
        (number_value "block_durations_ns"
           (List.nth (json_list "block_durations_ns" schedule_json) index)))
    schedule.blocks;
  let expected_events = json_list "events" schedule_json in
  assert_equal ~msg:"event count" (List.length expected_events)
    (List.length schedule.events);
  List.iteri
    (fun index (event : (Pulse_schedule.channel, Pulse_schedule.event_kind) Pulse_schedule_core.event) ->
      let expected = List.nth expected_events index in
      assert_equal ~msg:(Printf.sprintf "event %d line" index)
        (json_int "line" expected)
        event.Pulse_schedule_core.line;
      assert_equal ~msg:(Printf.sprintf "event %d kind" index)
        (json_string "kind" expected)
        (match (event : (Pulse_schedule.channel, Pulse_schedule.event_kind) Pulse_schedule_core.event).kind with
        | Pulse_schedule.Erst -> "Erst"
        | _ -> "other");
      List.iter
        (fun (field, getter) ->
          assert_close ~eps
            ~message:(Printf.sprintf "event %d %s" index field)
            (getter event)
            (json_number field expected))
        [
          ( "start_ns",
            fun (event : (Pulse_schedule.channel, Pulse_schedule.event_kind) Pulse_schedule_core.event) ->
              event.start_ns );
          ( "end_ns",
            fun (event : (Pulse_schedule.channel, Pulse_schedule.event_kind) Pulse_schedule_core.event) ->
              event.end_ns );
          ( "pulse_duration_ns",
            fun (event : (Pulse_schedule.channel, Pulse_schedule.event_kind) Pulse_schedule_core.event) ->
              event.pulse_duration_ns );
          ( "idle_after_ns",
            fun (event : (Pulse_schedule.channel, Pulse_schedule.event_kind) Pulse_schedule_core.event) ->
              event.idle_after_ns );
        ])
    schedule.events

let test_sideband_pulses _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration =
    calibration_of_json ~num_modes:1 (json_field "calibration" fixture)
  in
  let product =
    Qcis_sideband.create_product ~mode_count:1 calibration [ "Q01" ]
  in
  let pq = Qcis_sideband.product_qubit product "Q01" in
  let model = pq.Qcis_sideband.pq_model in
  let rst_pulses = Qcis_sideband.rst_pulses model in
  assert_equal ~msg:"RST pulse count" 2 (List.length rst_pulses);
  let standalone = Qcis_sideband.erst_pulse model in
  let second = List.nth rst_pulses 1 in
  assert_close ~eps ~message:"ERST starts at zero" standalone.start_ns 0.0;
  assert_close ~eps ~message:"RST e-RST starts after f-LRU"
    second.start_ns
    (List.hd rst_pulses).duration_ns;
  assert_equal ~msg:"ERST kind" "e-RST"
    (Qcis_sideband.kind_name standalone.kind);
  assert_equal ~msg:"RST second kind" "e-RST"
    (Qcis_sideband.kind_name second.kind);
  assert_close ~eps ~message:"ERST duration" standalone.duration_ns
    second.duration_ns;
  assert_close ~eps ~message:"ERST padding" standalone.padding_ns
    second.padding_ns;
  assert_close ~eps ~message:"ERST frequency" standalone.frequency_rad_per_ns
    second.frequency_rad_per_ns;
  assert_close ~eps ~message:"ERST coupling"
    standalone.effective_coupling_rad_per_ns
    second.effective_coupling_rad_per_ns;
  let rst_schedule =
    Pulse_schedule.schedule (Qcis.parse "RST Q01\n") calibration
  in
  let erst_schedule = Pulse_schedule.schedule (Qcis.parse "ERST Q01\n") calibration in
  assert_close ~eps ~message:"RST duration is f-LRU plus e-RST"
    rst_schedule.total_duration_ns
    ((List.hd rst_pulses).duration_ns +. second.duration_ns);
  assert_close ~eps ~message:"ERST duration is e-RST window"
    erst_schedule.total_duration_ns second.duration_ns

let test_rwa_lowering _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration =
    calibration_of_json ~num_modes:1 (json_field "calibration" fixture)
  in
  check_evolve_against_case ~eps ~name:"rwa" ~calibration
    ~program_text:(json_string "program" fixture)
    ~case:(json_field "rwa" fixture)

let test_flux_lowering _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration =
    calibration_of_json ~num_modes:1 (json_field "flux_calibration" fixture)
  in
  check_evolve_against_case ~eps ~name:"flux" ~calibration
    ~program_text:(json_string "program" fixture)
    ~case:(json_field "flux" fixture)

let test_rejections _ =
  let fixture = Lazy.force fixture in
  let calibrations = json_field "rejection_calibrations" fixture in
  List.iter
    (fun rejection ->
      let name = json_string "name" rejection in
      let calibration_name = json_string "calibration" rejection in
      let raw_calibration = json_field calibration_name calibrations in
      let program_text = json_string "program" rejection in
      let needles = json_strings "error_contains" rejection in
      expect_input_error ~name ~needles (fun () ->
          let program = Qcis.parse program_text in
          let calibration =
            calibration_of_json ~num_modes:1 raw_calibration
          in
          Qcis_compile.compile_from_calibration calibration program))
    (json_list "rejections" fixture);
  let program = Qcis.parse "ERST Q01\n" in
  expect_input_error ~name:"closed_system_rejects_erst"
    ~needles:[ "ERST"; "Lindblad" ] (fun () ->
      Qcis_lowering.reject_reset_lowering program)

let suite =
  "p141_erst"
  >::: [
         "provenance" >:: test_provenance;
         "syntax" >:: test_syntax;
         "schedule" >:: test_schedule;
         "sideband_pulses" >:: test_sideband_pulses;
         "rwa_lowering" >:: test_rwa_lowering;
         "flux_lowering" >:: test_flux_lowering;
         "rejections" >:: test_rejections;
       ]

let () = run_test_tt_main suite
