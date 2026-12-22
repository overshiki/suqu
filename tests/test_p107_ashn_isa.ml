(* P107 tests: AshN instruction set, independent calibration schema, and
   scheduler adapter.  These tests deliberately avoid QCIS types except for
   the explicit cross-format rejection checks. *)

open OUnit2
open Suqu

let pi = Float.pi

let approx ?(tolerance = 1e-12) actual expected =
  Float.abs (actual -. expected) <= tolerance

let assert_approx ?tolerance ~name actual expected =
  assert_bool
    (Printf.sprintf "%s: expected %.17g, got %.17g" name expected actual)
    (approx ?tolerance actual expected)

let contains text needle =
  let text_length = String.length text in
  let needle_length = String.length needle in
  if needle_length = 0 then true
  else
    let rec loop index =
      if index + needle_length > text_length then false
      else if String.sub text index needle_length = needle then true
      else loop (index + 1)
    in
    loop 0

let expect_input_error ~name ~needle thunk =
  match thunk () with
  | _ ->
      assert_failure
        (Printf.sprintf "%s: expected Frontend.Input_error containing %S, but \
                         the call succeeded"
           name needle)
  | exception Frontend.Input_error message ->
      assert_bool
        (Printf.sprintf "%s: expected error containing %S, got %S" name needle
           message)
        (contains message needle)

let envelope_pi_half =
  "{\"shape\": \"cosine\", \"duration_ns\": 20.0, \"peak_amp\": 0.01, \
   \"sigma\": 5.0}"

let envelope_pi =
  "{\"shape\": \"cosine\", \"duration_ns\": 40.0, \"peak_amp\": 0.01, \
   \"sigma\": 10.0}"

let calibration_json ?(frame_field = "\"frame\": \"rotating\",")
    ?(levels_field = "\"levels\": [2, 2],") ?(extra_root_fields = "")
    ?(q0_frequency = "4.0") ?(q1_frequency = "4.0")
    ?(resonance = "4.0") ?(exchange = "0.00625")
    ?(b_omega1 = "0.0139875") ?(b_omega2 = "0.0")
    ?(b_detuning = "0.0") ?(b_duration = "40.0")
    ?(pair_qubits = "[\"Q0\", \"Q1\"]") ?(qubit0_extra = "")
    ?(qubit1_extra = "") ?(pair_extra = "") () =
  Printf.sprintf
    "{
      %s
      %s %s
      \"qubits\": {
        \"Q0\": {
          \"mode\": 0,
          \"frequency_ghz\": %s,
          \"pi_half\": %s,
          \"pi\": %s%s
        },
        \"Q1\": {
          \"mode\": 1,
          \"frequency_ghz\": %s,
          \"pi_half\": %s,
          \"pi\": %s%s
        }
      },
      \"pairs\": {
        \"P01\": {
          \"qubits\": %s,
          \"resonance_ghz\": %s,
          \"exchange_over_2pi_ghz\": %s,
          \"b\": {
            \"omega1_over_2pi_ghz\": %s,
            \"omega2_over_2pi_ghz\": %s,
            \"detuning_over_2pi_ghz\": %s,
            \"duration_ns\": %s
          },
          \"ashn\": {
            \"omega1_over_2pi_ghz\": 0.01,
            \"omega2_over_2pi_ghz\": 0.005,
            \"detuning_over_2pi_ghz\": 0.0,
            \"duration_ns\": 30.0
          }%s
        }
      }
    }"
    extra_root_fields frame_field levels_field q0_frequency envelope_pi_half
    envelope_pi qubit0_extra q1_frequency envelope_pi_half envelope_pi
    qubit1_extra pair_qubits resonance exchange b_omega1 b_omega2 b_detuning
    b_duration pair_extra

let valid_calibration () =
  Ashn_calibration.of_string (calibration_json ())

let single ?(line = 1) gate qubit ?(phase = 0.0) () =
  Ashn.Single { line; gate; qubit; phase_rad = phase }

let b_instruction line q0 q1 = Ashn.B { line; qubits = (q0, q1) }

let ashn_instruction ?controls line q0 q1 =
  Ashn.AshN { line; qubits = (q0, q1); controls }

let idle line qubit duration_ns = Ashn.Idle { line; qubit; duration_ns }

let measure line qubits = Ashn.Measure { line; qubits }

let barrier line targets = Ashn.Barrier { line; targets }

let event_on schedule channel =
  match Ashn_schedule.events_on schedule channel with
  | [ event ] -> event
  | events ->
      assert_failure
        (Printf.sprintf "expected exactly one event on channel %s, got %d"
           (Ashn_schedule.channel_name channel) (List.length events))

let test_calibration_roundtrip_and_lookup _context =
  let json = calibration_json () in
  let table = Ashn_calibration.of_string json in
  assert_equal Ashn_calibration.Rotating table.frame;
  assert_equal ~msg:"levels" (2, 2) table.levels;
  assert_equal [ "Q0"; "Q1" ] (Ashn_calibration.qubit_names table);
  assert_equal [ "P01" ] (Ashn_calibration.pair_names table);
  let q0 = Ashn_calibration.qubit table "Q0" in
  assert_equal 0 q0.mode;
  assert_approx ~name:"Q0 frequency" q0.frequency_ghz 4.0;
  assert_approx ~name:"Q0 pi_half duration" q0.pi_half.duration_ns 20.0;
  assert_approx ~name:"Q0 pi_half peak amplitude" q0.pi_half.peak_amp 0.01;
  assert_approx ~name:"Q0 pi duration" q0.pi.duration_ns 40.0;
  let lab_table =
    Ashn_calibration.of_string
      (calibration_json ~frame_field:"\"frame\": \"lab\","
         ~levels_field:"" ())
  in
  assert_equal Ashn_calibration.Lab lab_table.frame;
  assert_equal ~msg:"default levels" (2, 2) lab_table.levels;
  expect_input_error ~name:"invalid frame" ~needle:"expected rotating or lab"
    (fun () ->
      Ashn_calibration.of_string
        (calibration_json ~frame_field:"\"frame\": \"lab-frame\"," ()));
  let pair = Ashn_calibration.pair table ("Q0", "Q1") in
  assert_equal ("Q0", "Q1") pair.qubits;
  assert_approx ~name:"pair resonance" pair.resonance_ghz 4.0;
  assert_approx ~name:"pair exchange" pair.exchange_over_2pi_ghz 0.00625;
  assert_approx ~name:"B omega1" pair.b.omega1_over_2pi_ghz 0.0139875;
  let model =
    Ashn_calibration.model_controls pair
      (Ashn_calibration.controls_of_pulse pair.b)
  in
  Ashn_model.validate_b_point model;
  assert_approx ~name:"B model exchange angular" model.exchange
    (2.0 *. pi *. 0.00625);
  assert_approx ~name:"B model omega1 angular" model.omega1
    (2.0 *. pi *. 0.0139875);
  let default_pulse = pair.ashn in
  assert_bool "pair has calibrated AshN default" (default_pulse <> None);
  expect_input_error ~name:"reversed pair lookup" ~needle:"unknown AshN pair"
    (fun () -> Ashn_calibration.pair table ("Q1", "Q0"));
  expect_input_error ~name:"unknown qubit lookup" ~needle:"unknown AshN qubit"
    (fun () -> Ashn_calibration.qubit table "Q2");
  (* Round-trip across the generic compilation bridge: every AshN operation
     keeps its [ashn] ISA tag and decodes back to the same typed program. *)
  let program =
    Ashn.make_program
      [
        single ~line:1 Ashn.PiHalf "Q0" ~phase:0.25 ();
        idle 2 "Q1" 10.0;
        barrier 3 [ "Q0"; "Q1" ];
        b_instruction 4 "Q0" "Q1";
        barrier 5 [ "Q1" ];
        single ~line:6 Ashn.Pi "Q1" ~phase:(-0.5) ();
        barrier 7 [ "Q0"; "Q1" ];
        measure 8 [ "Q0"; "Q1" ];
      ]
  in
  let compilation = Ashn.to_compilation_program program in
  assert_equal 8 (List.length compilation.operations);
  let decoded = Ashn.of_compilation_program compilation in
  assert_bool "AshN compilation bridge round-trip"
    (decoded.instructions = program.instructions)

let test_schedule_synchronized_channels_and_timing _context =
  let table = valid_calibration () in
  let program =
    Ashn.make_program
      [
        single ~line:1 Ashn.PiHalf "Q0" ~phase:0.0 ();
        idle 2 "Q1" 10.0;
        barrier 3 [ "Q0"; "Q1" ];
        b_instruction 4 "Q0" "Q1";
        barrier 5 [ "Q0"; "Q1" ];
        single ~line:6 Ashn.Pi "Q1" ~phase:0.3 ();
        barrier 7 [ "Q1" ];
        measure 8 [ "Q0"; "Q1" ];
      ]
  in
  let schedule = Ashn_schedule.schedule program table in
  assert_approx ~name:"total duration" schedule.total_duration_ns 100.0;
  assert_equal 4 (List.length schedule.blocks);
  let block0 = List.nth schedule.blocks 0 in
  assert_approx ~name:"block0 duration" block0.duration_ns 20.0;
  assert_approx ~name:"block0 start" block0.start_ns 0.0;
  assert_approx ~name:"block0 end" block0.end_ns 20.0;
  let single_event =
    List.find
      (fun (event : Ashn_schedule.event) ->
        event.channel = Ashn_schedule.Qubit "Q0"
        &&
        match event.kind with
        | Ashn_schedule.SinglePulse _ -> true
        | _ -> false)
      schedule.events
  in
  assert_approx ~name:"single duration" single_event.pulse_duration_ns 20.0;
  (match single_event.kind with
  | Ashn_schedule.SinglePulse { gate = Ashn.PiHalf; base_phase_rad } ->
      assert_approx ~name:"single base phase" base_phase_rad 0.0
  | _ -> assert_failure "expected SinglePulse PiHalf on Q0");
  assert_equal (Some 0.0) single_event.drive_phase_rad;
  assert_equal (Some 0.0) single_event.virtual_z_rad;
  let idle_event =
    List.find
      (fun (event : Ashn_schedule.event) ->
        event.channel = Ashn_schedule.Qubit "Q1"
        && event.kind = Ashn_schedule.Idle)
      schedule.events
  in
  assert_approx ~name:"idle duration" idle_event.pulse_duration_ns 10.0;
  assert_approx ~name:"idle idle_after" idle_event.idle_after_ns 10.0;
  assert_approx ~name:"idle end" idle_event.end_ns 10.0;
  let block1 = List.nth schedule.blocks 1 in
  assert_approx ~name:"block1 duration" block1.duration_ns 40.0;
  assert_approx ~name:"block1 start" block1.start_ns 20.0;
  assert_approx ~name:"block1 end" block1.end_ns 60.0;
  assert_equal 3 (List.length block1.events);
  List.iter
    (fun (event : Ashn_schedule.event) ->
      assert_approx ~name:"synced start" event.start_ns 20.0;
      assert_approx ~name:"synced end" event.end_ns 60.0;
      assert_approx ~name:"synced duration" event.pulse_duration_ns 40.0)
    block1.events;
  let exchange = event_on schedule (Ashn_schedule.Pair "P01") in
  (match exchange.kind with
  | Ashn_schedule.Exchange { pulse = Ashn_schedule.B; controls; model } ->
      assert_approx ~name:"B controls omega1" controls.omega1_over_2pi_ghz
        0.0139875;
      assert_approx ~name:"B model exchange" model.exchange
        (2.0 *. pi *. 0.00625)
  | _ -> assert_failure "expected Exchange B event on pair P01");
  let drive_q0 =
    List.find
      (fun (event : Ashn_schedule.event) ->
        event.channel = Ashn_schedule.Qubit "Q0"
        && event.block = 1)
      schedule.events
  in
  let drive_q1 =
    List.find
      (fun (event : Ashn_schedule.event) ->
        event.channel = Ashn_schedule.Qubit "Q1"
        && event.block = 1)
      schedule.events
  in
  (match drive_q0.kind with
  | Ashn_schedule.PairDrive { pulse = Ashn_schedule.B; omega_over_2pi_ghz } ->
      assert_approx ~name:"pair drive q0 omega1" omega_over_2pi_ghz 0.0139875
  | _ -> assert_failure "expected PairDrive on Q0");
  (match drive_q1.kind with
  | Ashn_schedule.PairDrive { pulse = Ashn_schedule.B; omega_over_2pi_ghz } ->
      assert_approx ~name:"pair drive q1 omega2" omega_over_2pi_ghz 0.0
  | _ -> assert_failure "expected PairDrive on Q1");
  let phi_event =
    List.find
      (fun (event : Ashn_schedule.event) ->
        match event.kind with
        | Ashn_schedule.SinglePulse { gate = Ashn.Pi; _ } -> true
        | _ -> false)
      schedule.events
  in
  assert_approx ~name:"pi duration" phi_event.pulse_duration_ns 40.0;
  assert_approx ~name:"pi phase" (Option.get phi_event.drive_phase_rad) 0.3;
  assert_equal ~msg:"measurement qubits" [ "Q0"; "Q1" ] schedule.measurements;
  let measurement = Option.get schedule.measurement in
  assert_approx ~name:"measurement time" measurement.time_ns 100.0;
  assert_equal 8 measurement.line;
  assert_equal 1 (List.length (Ashn_schedule.events_on schedule
                               (Ashn_schedule.Qubit "Q0")
                              |> List.filter (fun (event : Ashn_schedule.event) ->
                                     event.kind = Ashn_schedule.Measure)));
  assert_equal
    (Ashn_schedule.single_envelope_duration_ns table ~qubit:"Q0" Ashn.PiHalf)
    20.0

let test_pair_calibrated_and_parameterized_pulses _context =
  let table = valid_calibration () in
  let calibrated =
    Ashn.make_program
      [
        ashn_instruction 1 "Q0" "Q1";
        barrier 2 [ "Q0"; "Q1" ];
        measure 3 [ "Q0"; "Q1" ];
      ]
  in
  let schedule = Ashn_schedule.schedule calibrated table in
  let exchange = event_on schedule (Ashn_schedule.Pair "P01") in
  (match exchange.kind with
  | Ashn_schedule.Exchange
      { pulse = Ashn_schedule.CalibratedAshN; controls; model } ->
      assert_approx ~name:"calibrated omega1" controls.omega1_over_2pi_ghz 0.01;
      assert_approx ~name:"calibrated omega2" controls.omega2_over_2pi_ghz 0.005;
      assert_approx ~name:"calibrated duration" controls.duration_ns 30.0;
      assert_approx ~name:"calibrated model exchange" model.exchange
        (2.0 *. pi *. 0.00625)
  | _ -> assert_failure "expected calibrated AshN exchange event");
  assert_approx ~name:"calibrated total duration" schedule.total_duration_ns
    30.0;
  let explicit_controls : Ashn.controls =
    {
      omega1_over_2pi_ghz = 0.02;
      omega2_over_2pi_ghz = -0.005;
      detuning_over_2pi_ghz = 0.003;
      duration_ns = 25.0;
    }
  in
  let native =
    ashn_instruction ~controls:explicit_controls 1 "Q0" "Q1"
  in
  let native_program =
    Ashn.make_program [ native; barrier 2 [ "Q0"; "Q1" ]; measure 3 [ "Q0"; "Q1" ] ]
  in
  let native_schedule = Ashn_schedule.schedule native_program table in
  let exchange = event_on native_schedule (Ashn_schedule.Pair "P01") in
  (match exchange.kind with
  | Ashn_schedule.Exchange
      { pulse = Ashn_schedule.NativeAshN; controls; model } ->
      assert_bool "native controls retained" (controls = explicit_controls);
      assert_approx ~name:"native detuning angular" model.detuning
        (2.0 *. pi *. 0.003)
  | _ -> assert_failure "expected native AshN exchange event");
  let resolved =
    Ashn_schedule.pair_controls table ~qubit_pair:("Q0", "Q1") native
  in
  assert_bool "pair_controls returns native controls"
    (resolved = explicit_controls);
  expect_input_error ~name:"AshN pulse with invalid duration"
    ~needle:"duration_ns must be a positive finite duration"
    (fun () ->
      Ashn.make_program
        [
          ashn_instruction
            ~controls:{ explicit_controls with duration_ns = 0.0 }
            1 "Q0" "Q1";
        ]);
  expect_input_error ~name:"pair without calibrated default" ~needle:"no \"ashn\" calibration entry"
    (fun () ->
      (* Remove the pair's ashn profile by building a table from a JSON
         without that optional member. *)
      let without_ashn =
        Printf.sprintf
          "{
          \"frame\": \"rotating\", \"levels\": [2, 2],
          \"qubits\": {
            \"Q0\": {\"mode\": 0, \"frequency_ghz\": 4.0, \"pi_half\": %s, \"pi\": %s},
            \"Q1\": {\"mode\": 1, \"frequency_ghz\": 4.0, \"pi_half\": %s, \"pi\": %s}
          },
          \"pairs\": {
            \"P01\": {
              \"qubits\": [\"Q0\", \"Q1\"],
              \"resonance_ghz\": 4.0,
              \"exchange_over_2pi_ghz\": 0.00625,
              \"b\": {\"omega1_over_2pi_ghz\": 0.0139875, \"omega2_over_2pi_ghz\": 0.0,
                     \"detuning_over_2pi_ghz\": 0.0, \"duration_ns\": 40.0}
            }
          }
        }"
          envelope_pi_half envelope_pi envelope_pi_half envelope_pi
      in
      let table = Ashn_calibration.of_string without_ashn in
      let program =
        Ashn.make_program
          [
            ashn_instruction 1 "Q0" "Q1";
            barrier 2 [ "Q0"; "Q1" ];
            measure 3 [ "Q0"; "Q1" ];
          ]
      in
      ignore (Ashn_schedule.schedule program table))

let test_virtual_z_rules _context =
  let table = valid_calibration () in
  let program =
    Ashn.make_program
      [
        single ~line:1 Ashn.PiHalf "Q0" ~phase:0.0 ();
        barrier 2 [ "Q0" ];
        single ~line:3 Ashn.Pi "Q0" ~phase:0.0 ();
        barrier 4 [ "Q0" ];
        measure 5 [ "Q0" ];
      ]
  in
  let virtual_z_ops =
    [
      { Ashn_schedule.at_instruction_index = 0; qubit = "Q0"; radians = pi /. 2.0 };
      { Ashn_schedule.at_instruction_index = 2; qubit = "Q0"; radians = pi /. 2.0 };
      {
        Ashn_schedule.at_instruction_index = 4;
        qubit = "Q0";
        radians = -.pi /. 4.0;
      };
    ]
  in
  let schedule = Ashn_schedule.schedule ~virtual_z_ops program table in
  let single_events =
    List.filter
      (fun (event : Ashn_schedule.event) ->
        match event.kind with
        | Ashn_schedule.SinglePulse _ -> true
        | _ -> false)
      schedule.events
  in
  assert_equal 2 (List.length single_events);
  let first = List.nth single_events 0 in
  let second = List.nth single_events 1 in
  assert_approx ~name:"first drive phase" (Option.get first.drive_phase_rad)
    (pi /. 2.0);
  assert_approx ~name:"second drive phase" (Option.get second.drive_phase_rad)
    pi;
  assert_approx ~name:"final virtual-Z" (Ashn_schedule.virtual_z_of schedule "Q0")
    (3.0 *. pi /. 4.0);
  assert_equal 3 (List.length schedule.virtual_z_steps);
  (match schedule.virtual_z_steps with
  | [ step0; step1; step2 ] ->
      assert_approx ~name:"step0 accumulated" step0.accumulated_rad (pi /. 2.0);
      assert_approx ~name:"step1 accumulated" step1.accumulated_rad pi;
      assert_approx ~name:"step2 accumulated" step2.accumulated_rad
        (3.0 *. pi /. 4.0)
  | _ -> assert_failure "expected three virtual-Z steps");
  let measurement = Option.get schedule.measurement in
  assert_approx ~name:"measurement basis virtual-Z"
    (List.assoc "Q0" measurement.basis_virtual_z_rad)
    (3.0 *. pi /. 4.0);
  (* A virtual-Z before an AshN two-qubit pulse is unsupported: it may not be
     silently moved across B/AshN. *)
  let crossing_program =
    Ashn.make_program
      [
        single ~line:1 Ashn.PiHalf "Q0" ~phase:0.0 ();
        barrier 2 [ "Q0"; "Q1" ];
        b_instruction 3 "Q0" "Q1";
        barrier 4 [ "Q0"; "Q1" ];
        measure 5 [ "Q0"; "Q1" ];
      ]
  in
  let crossing_ops =
    [ { Ashn_schedule.at_instruction_index = 0; qubit = "Q0"; radians = 0.5 } ]
  in
  expect_input_error ~name:"virtual-Z crossing B"
    ~needle:"unsupported virtual-Z crossing of AshN two-qubit pulse B"
    (fun () -> Ashn_schedule.schedule ~virtual_z_ops:crossing_ops crossing_program table);
  (* Virtual-Z after the last pair pulse (before readout) is allowed and is
     recorded in the measurement basis instead. *)
  let after_pair_ops =
    [
      {
        Ashn_schedule.at_instruction_index = 4;
        qubit = "Q0";
        radians = pi /. 4.0;
      };
    ]
  in
  let after_schedule =
    Ashn_schedule.schedule ~virtual_z_ops:after_pair_ops crossing_program table
  in
  let measurement = Option.get after_schedule.measurement in
  assert_approx ~name:"post-pair measurement basis"
    (List.assoc "Q0" measurement.basis_virtual_z_rad)
    (pi /. 4.0);
  expect_input_error ~name:"virtual-Z on unknown qubit"
    ~needle:"unknown AshN qubit"
    (fun () ->
      Ashn_schedule.schedule
        ~virtual_z_ops:
          [
            {
              Ashn_schedule.at_instruction_index = 0;
              qubit = "Q9";
              radians = 0.5;
            };
          ]
        crossing_program table)

let test_conflicts_and_device_references _context =
  let table = valid_calibration () in
  let conflicted instructions =
    let program = Ashn.make_program instructions in
    Ashn_schedule.schedule program table
  in
  expect_input_error ~name:"single qubit overlap" ~needle:"overlaps"
    (fun () ->
      conflicted
        [
          single ~line:1 Ashn.PiHalf "Q0" ();
          single ~line:2 Ashn.PiHalf "Q0" ();
        ]);
  expect_input_error ~name:"pair drive conflicts with single" ~needle:"overlaps"
    (fun () ->
      conflicted
        [
          single ~line:1 Ashn.PiHalf "Q0" ();
          b_instruction 2 "Q0" "Q1";
        ]);
  expect_input_error ~name:"idle conflicts with pair drive" ~needle:"overlaps"
    (fun () ->
      conflicted
        [ b_instruction 1 "Q0" "Q1"; idle 2 "Q1" 10.0 ]);
  expect_input_error ~name:"two pair pulses conflict" ~needle:"overlaps"
    (fun () ->
      conflicted
        [ b_instruction 1 "Q0" "Q1"; b_instruction 2 "Q0" "Q1" ]);
  expect_input_error ~name:"unknown qubit in single" ~needle:"unknown AshN qubit"
    (fun () -> conflicted [ single ~line:1 Ashn.PiHalf "Q9" () ]);
  expect_input_error ~name:"unknown pair in B" ~needle:"unknown AshN pair"
    (fun () -> conflicted [ b_instruction 1 "Q0" "Q9" ]);
  expect_input_error ~name:"reversed pair order" ~needle:"ordered q0 left tensor q1 right"
    (fun () -> conflicted [ b_instruction 1 "Q1" "Q0" ]);
  expect_input_error ~name:"unknown barrier target"
    ~needle:"not a configured AshN qubit or pair"
    (fun () -> conflicted [ barrier 1 [ "Q9" ]; measure 2 [ "Q0" ] ])

let test_terminal_measurement_legality _context =
  let table = valid_calibration () in
  let valid =
    Ashn.make_program
      [
        single ~line:1 Ashn.PiHalf "Q0" ();
        barrier 2 [ "Q0" ];
        measure 3 [ "Q0" ];
      ]
  in
  let schedule = Ashn_schedule.schedule valid table in
  assert_equal (Some 3) (Option.map (fun measurement -> measurement.Ashn_schedule.line)
                           schedule.measurement);
  expect_input_error ~name:"measurement shares block with gate"
    ~needle:"terminal measurement M must be the only instruction in its block"
    (fun () ->
      let program =
        Ashn.make_program
          [ single ~line:1 Ashn.PiHalf "Q0" (); measure 2 [ "Q0" ] ]
      in
      ignore (Ashn_schedule.schedule program table));
  expect_input_error ~name:"instruction after measurement"
    ~needle:"instruction after terminal measurement M"
    (fun () ->
      ignore
        (Ashn.make_program
           [ measure 1 [ "Q0" ]; single ~line:2 Ashn.PiHalf "Q0" () ]));
  expect_input_error ~name:"two measurements" ~needle:"only one terminal measurement"
    (fun () ->
      ignore (Ashn.make_program [ measure 1 [ "Q0" ]; measure 2 [ "Q0" ] ]));
  expect_input_error ~name:"empty measurement" ~needle:"requires at least one qubit target"
    (fun () -> ignore (Ashn.make_program [ measure 1 [] ]));
  expect_input_error ~name:"duplicate measurement target" ~needle:"duplicate measurement target"
    (fun () ->
      ignore (Ashn.make_program [ measure 1 [ "Q0"; "Q0" ] ]));
  expect_input_error ~name:"measurement on unknown qubit"
    ~needle:"unknown AshN qubit"
    (fun () ->
      let program = Ashn.make_program [ measure 1 [ "Q9" ] ] in
      ignore (Ashn_schedule.schedule program table));
  expect_input_error ~name:"zero idle duration" ~needle:"idle duration must be a positive"
    (fun () -> ignore (Ashn.make_program [ idle 1 "Q0" 0.0 ]));
  expect_input_error ~name:"barrier without targets" ~needle:"barrier requires at least one target"
    (fun () -> ignore (Ashn.make_program [ barrier 1 [] ]))

let test_calibration_rejections_and_qcis_independence _context =
  let parse json_context json =
    expect_input_error ~name:json_context ~needle:"unknown calibration field"
      (fun () -> ignore (Ashn_calibration.of_string json))
  in
  parse "AshN rejects QCIS root field couplers"
    (calibration_json ~extra_root_fields:"\"couplers\": {}," ());
  expect_input_error ~name:"AshN rejects QCIS qubit field f01_ghz"
    ~needle:"unknown calibration field \"qubits.Q0.f01_ghz\""
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~qubit0_extra:", \"f01_ghz\": 4.0" ())));
  expect_input_error ~name:"AshN rejects unknown pair field"
    ~needle:"unknown calibration field \"pairs.P01.phase_rad\""
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~pair_extra:", \"phase_rad\": 0.0" ())));
  expect_input_error ~name:"AshN rejects missing qubits" ~needle:"missing required calibration field \"qubits\""
    (fun () -> ignore (Ashn_calibration.of_string "{}"));
  expect_input_error ~name:"unknown qubit in pair"
    ~needle:"references unknown qubit"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~pair_qubits:"[\"Q0\", \"Q9\"]" ())));
  expect_input_error ~name:"unequal qubit frequencies"
    ~needle:"unequal frequencies"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~q0_frequency:"4.0" ~q1_frequency:"4.05"
              ~resonance:"4.0" ())));
  expect_input_error ~name:"qubit off pair resonance"
    ~needle:"unequal frequencies"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~q0_frequency:"4.0" ~q1_frequency:"4.05"
              ~resonance:"4.02" ())));
  expect_input_error ~name:"unsupported truncation"
    ~needle:"unsupported truncation"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~levels_field:"\"levels\": [3, 2]," ())));
  expect_input_error ~name:"B calibration wrong ratio"
    ~needle:"omega1 / exchange"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~b_omega1:"0.00625" ())));
  expect_input_error ~name:"B calibration wrong angle"
    ~needle:"exchange * duration_ns = pi/2"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~b_duration:"20.0" ())));
  expect_input_error ~name:"B calibration nonzero omega2"
    ~needle:"omega2 = 0"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~b_omega2:"0.001" ())));
  expect_input_error ~name:"B calibration nonzero detuning"
    ~needle:"detuning = 0"
    (fun () ->
      ignore
        (Ashn_calibration.of_string
           (calibration_json ~b_detuning:"0.001" ())));
  expect_input_error ~name:"calibration mode outside circuit modes"
    ~needle:"outside the 1 circuit modes"
    (fun () ->
      ignore
        (Ashn_calibration.of_string ~num_modes:1 (calibration_json ())));
  expect_input_error ~name:"invalid calibration JSON" ~needle:"invalid AshN calibration JSON"
    (fun () -> ignore (Ashn_calibration.of_string "{not json"));
  (* The two calibration formats are mutually exclusive.  A QCIS table has
     QCIS fields (couplers/readout) unknown to AshN, and an AshN table has
     root/qubit fields (levels/pairs/frequency_ghz) unknown to QCIS. *)
  let qcis_json =
    "{
      \"frame\": \"rotating\",
      \"qubits\": {
        \"Q0\": {
          \"mode\": 0, \"f01_ghz\": 4.0, \"anharmonicity_ghz\": -0.2,
          \"pi\": {\"shape\": \"cosine\", \"duration_ns\": 40.0, \"peak_amp\": 0.5},
          \"pi_half\": {\"shape\": \"cosine\", \"duration_ns\": 20.0, \"peak_amp\": 0.5}
        }
      },
      \"couplers\": {}
    }"
  in
  parse "QCIS table passed to Ashn_calibration" qcis_json;
  let ashn_json = calibration_json () in
  expect_input_error ~name:"AshN table passed to QCIS calibration"
    ~needle:"unknown calibration field"
    (fun () -> ignore (Calibration.Table.of_string ashn_json));
  (* QCIS validation is not used by AshN: AshN instruction names are its
     own, and a QCIS ISA-tagged physical operation is rejected by Ashn. *)
  let qcis_physical : Compilation.located_operation =
    Compilation.located_physical
      (Compilation.Physical_op.make ~isa:"qcis" ~name:"X2P"
         ~targets:[ "Q0" ] ())
  in
  expect_input_error ~name:"foreign QCIS physical op in Ashn"
    ~needle:"belongs to target"
    (fun () -> ignore (Ashn.instruction_of_physical qcis_physical))

let suite =
  "p107_ashn_isa"
  >::: [
         "calibration roundtrip and lookup" >:: test_calibration_roundtrip_and_lookup;
         "schedule synchronized channels and timing"
         >:: test_schedule_synchronized_channels_and_timing;
         "pair calibrated and parameterized pulses"
         >:: test_pair_calibrated_and_parameterized_pulses;
         "virtual-Z rules" >:: test_virtual_z_rules;
         "conflicts and device references"
         >:: test_conflicts_and_device_references;
         "terminal measurement legality"
         >:: test_terminal_measurement_legality;
         "calibration rejections and QCIS independence"
         >:: test_calibration_rejections_and_qcis_independence;
       ]

let () = run_test_tt_main suite
