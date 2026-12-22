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

let expect_input_error ?needle f =
  match f () with
  | _ -> assert_failure "expected Frontend.Input_error"
  | exception Frontend.Input_error message ->
      (match needle with
      | None -> ()
      | Some needle ->
          assert_bool
            (Printf.sprintf "expected error containing %S, got %S" needle
               message)
            (contains_substring ~needle message))

let test_shared_envelope_parser_and_qcis_schema _ =
  let source =
    {|
    {
      "qubits": {
        "Q01": {
          "mode": 0,
          "f01_ghz": 5.0,
          "anharmonicity_ghz": -0.3,
          "pi": {"shape": "cosine", "duration_ns": 20.0, "peak_amp": 0.25},
          "pi_half": {
            "shape": "gaussian",
            "duration_ns": 10.0,
            "peak_amp": 0.12,
            "sigma": 2.5
          }
        }
      }
    }
    |}
  in
  let table = Calibration.Table.of_string source in
  let qubit =
    match Calibration.Table.find_qubit table "Q01" with
    | Some qubit -> qubit
    | None -> assert_failure "expected Q01 in calibration table"
  in
  let pi = qubit.pi in
  assert_equal Waveform.Shape.Cosine pi.shape;
  assert_equal 20.0 pi.duration_ns;
  assert_equal 0.25 pi.peak_amp;
  assert_equal None pi.sigma_ns;
  assert_equal 0.0 pi.drag_coeff;
  let envelope : Calibration_common.Envelope.t = pi in
  assert_equal
    (Calibration_common.Envelope.to_waveform ~anharmonicity_ghz:qubit.anharmonicity_ghz
       envelope)
    (Calibration_common.Envelope.to_waveform
       ~anharmonicity_ghz:qubit.anharmonicity_ghz envelope);
  let parsed_common : Calibration_common.Envelope.t =
    Calibration_common.Envelope.of_json ~path:"calibration field flux" ~flux:true
      (Yojson.Safe.from_string
         {|{"shape":"triangle","duration_ns":8.0,"peak_amp":0.1}|})
  in
  assert_equal Waveform.Shape.Triangle parsed_common.shape;
  assert_equal None parsed_common.sigma_ns;
  assert_equal 0.0 parsed_common.drag_coeff;
  expect_input_error ~needle:"drag_coeff" (fun () ->
      ignore
        (Calibration_common.Envelope.of_json ~path:"calibration field flux"
           ~flux:true
           (Yojson.Safe.from_string
              {|{"shape":"cosine","duration_ns":8.0,"peak_amp":0.1,"drag_coeff":0.2}|})))

let test_qcis_validator_rejects_foreign_calibration_fields _ =
  expect_input_error ~needle:"unknown calibration field"
    (fun () ->
      ignore
        (Calibration.Table.of_string
           {|{"exchange_g_ghz":0.00625,"qubits":{}}|}));
  expect_input_error ~needle:"unknown calibration field"
    (fun () ->
      ignore
        (Calibration.Table.of_string
           {|{"qubits":{"Q01":{"mode":0,"f01_ghz":5.0,"anharmonicity_ghz":-0.3,"pi":{"shape":"cosine","duration_ns":20.0,"peak_amp":0.25},"pi_half":{"shape":"cosine","duration_ns":10.0,"peak_amp":0.12},"exchange_g_ghz":0.1}}} |}))

type fake_channel = Fake_ch of string

type fake_kind = Fake_pulse of float | Fake_measure

type fake_barrier = { fake_barrier_line : int }

type fake_instruction =
  | Fake_action of {
      fake_line : int;
      fake_channel_inst : fake_channel;
      fake_kind_inst : fake_kind;
      fake_duration_ns : float;
      fake_base_phase_rad : float option;
    }
  | Fake_measurement of { fake_measure_line : int; fake_qubit : string }
  | Fake_barrier_inst of fake_barrier

let test_generic_scheduler_is_target_independent _ =
  let module Core = Pulse_schedule_core in
  let instructions =
    [
      Fake_action
        {
          fake_line = 1;
          fake_channel_inst = Fake_ch "A";
          fake_kind_inst = Fake_pulse 1.0;
          fake_duration_ns = 20.0;
          fake_base_phase_rad = Some 0.5;
        };
      Fake_action
        {
          fake_line = 2;
          fake_channel_inst = Fake_ch "B";
          fake_kind_inst = Fake_pulse 2.0;
          fake_duration_ns = 40.0;
          fake_base_phase_rad = Some 1.0;
        };
      Fake_barrier_inst { fake_barrier_line = 3 };
      Fake_action
        {
          fake_line = 4;
          fake_channel_inst = Fake_ch "A";
          fake_kind_inst = Fake_pulse 3.0;
          fake_duration_ns = 10.0;
          fake_base_phase_rad = Some 2.0;
        };
      Fake_barrier_inst { fake_barrier_line = 5 };
      Fake_measurement { fake_measure_line = 6; fake_qubit = "A" };
    ]
  in
  let line_of = function
    | Fake_action instruction -> instruction.fake_line
    | Fake_measurement instruction -> instruction.fake_measure_line
    | Fake_barrier_inst barrier -> barrier.fake_barrier_line
  in
  let barrier_of = function
    | Fake_barrier_inst barrier -> Some barrier
    | Fake_action _ | Fake_measurement _ -> None
  in
  let target =
    {
      Core.instructions;
      line_of;
      barrier_of;
      validate =
        (fun _instructions ->
          (* Target-supplied legality rules run before any scheduling. *)
          ());
      channel_name = (fun (Fake_ch name) -> "fake channel " ^ name);
      expand =
        (fun ~instruction_index:_ ~virtual_z -> function
          | Fake_action instruction ->
              let vz =
                match instruction.fake_channel_inst with
                | Fake_ch name -> Some (virtual_z name)
              in
              let phase =
                match (instruction.fake_base_phase_rad, vz) with
                | Some base, Some vz -> Some (base +. vz)
                | Some base, None -> Some base
                | None, _ -> None
              in
              [
                {
                  Core.spec_channel = instruction.fake_channel_inst;
                  spec_kind = instruction.fake_kind_inst;
                  spec_duration_ns = instruction.fake_duration_ns;
                  spec_phase_rad = phase;
                  spec_virtual_z_rad = vz;
                };
              ]
          | Fake_measurement instruction ->
              [
                {
                  Core.spec_channel = Fake_ch instruction.fake_qubit;
                  spec_kind = Fake_measure;
                  spec_duration_ns = 0.0;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z instruction.fake_qubit);
                };
              ]
          | Fake_barrier_inst _ -> assert false);
      validate_block =
        (fun ~items ->
          let measurements =
            List.filter
              (fun (item : (fake_channel, fake_kind) Core.item) ->
                match item.item_kind with
                | Fake_measure -> true
                | Fake_pulse _ -> false)
              items
          in
          match measurements with
          | [] -> None
          | measurement :: _ ->
              List.iter
                (fun (item : (fake_channel, fake_kind) Core.item) ->
                  match item.item_kind with
                  | Fake_measure -> ()
                  | Fake_pulse _ ->
                      Frontend.input_error
                        "line %d: measurement must be alone in its block"
                        item.item_line)
                items;
              let qubits =
                List.filter_map
                  (fun (item : (fake_channel, fake_kind) Core.item) ->
                    match item.item_channel with
                    | Fake_ch name -> Some name)
                  measurements
              in
              Some (measurement.item_line, qubits));
      virtual_z_targets = [ "A"; "B" ];
      validate_virtual_z_target =
        (fun target_name ->
          if target_name <> "A" && target_name <> "B" then
            Frontend.input_error "fake target %S is unknown" target_name);
      virtual_z_basis_phase =
        (fun ~target:_ ~accumulated_rad -> accumulated_rad *. 2.0);
    }
  in
  let schedule =
    Core.schedule
      ~virtual_z_ops:
        [ { Core.at_instruction_index = 1; qubit = "A"; radians = 0.25 } ]
      ~target ()
  in
  assert_equal 3 (List.length schedule.blocks);
  assert_equal 50.0 schedule.total_duration_ns;
  let first_block = List.hd schedule.blocks in
  assert_equal 40.0 first_block.duration_ns;
  assert_equal (Some { fake_barrier_line = 3 }) first_block.barrier;
  let first_block_events = first_block.events in
  assert_equal 2 (List.length first_block_events);
  let second_event = List.nth first_block_events 1 in
  assert_equal (Some 1.0) second_event.drive_phase_rad;
  assert_equal (Some 0.0) second_event.virtual_z_rad;
  assert_equal 0.0 second_event.idle_after_ns;
  let first_event = List.hd first_block_events in
  assert_equal 20.0 first_event.idle_after_ns;
  let second_block = List.nth schedule.blocks 1 in
  assert_equal 40.0 second_block.start_ns;
  assert_equal 10.0 second_block.duration_ns;
  let second_block_event = List.hd second_block.events in
  assert_equal (Some 2.25) second_block_event.drive_phase_rad;
  assert_equal (Some 0.25) second_block_event.virtual_z_rad;
  assert_equal [ "A" ] schedule.measurements;
  match schedule.measurement with
  | None -> assert_failure "expected measurement metadata"
  | Some measurement ->
      assert_equal 6 measurement.line;
      assert_equal [ "A" ] measurement.qubits;
      assert_equal 50.0 measurement.time_ns;
      assert_equal [ ("A", 0.5); ("B", 0.0) ]
        measurement.basis_virtual_z_rad;
  assert_equal
    [
      {
        Core.before_instruction_index = 1;
        qubit = "A";
        delta_rad = 0.25;
        accumulated_rad = 0.25;
      };
    ]
    schedule.virtual_z_steps;
  assert_equal [ ("A", 0.5); ("B", 0.0) ] schedule.virtual_z

let test_generic_scheduler_uses_target_legality_and_overlap_names _ =
  let module Core = Pulse_schedule_core in
  let make_target ~validate ~instructions =
    {
      Core.instructions;
      line_of = (fun (_ : int) -> 1);
      barrier_of = (fun (_ : int) -> None);
      validate;
      channel_name = (fun (channel : string) -> channel);
      expand =
        (fun ~instruction_index:_ ~virtual_z:_ instruction ->
          [
            {
              Core.spec_channel = "A";
              spec_kind = instruction;
              spec_duration_ns = 10.0;
              spec_phase_rad = None;
              spec_virtual_z_rad = None;
            };
          ]);
      validate_block = (fun ~items:_ -> None);
      virtual_z_targets = [];
      validate_virtual_z_target = (fun target_name -> failwith target_name);
      virtual_z_basis_phase = (fun ~target:_ ~accumulated_rad -> accumulated_rad);
    }
  in
  let legal_target =
    make_target ~validate:(fun _ -> ()) ~instructions:[ 1; 2 ]
  in
  expect_input_error ~needle:"target A overlaps line 1"
    (fun () -> ignore (Core.schedule ~target:legal_target ()));
  let illegal_target =
    make_target
      ~validate:(fun _ -> Frontend.input_error "fake ISA legality failure")
      ~instructions:[ 1 ]
  in
  expect_input_error ~needle:"fake ISA legality failure"
    (fun () ->
      ignore (Core.schedule ~target:illegal_target ()))

let suite =
  "p101 calibration and scheduler split"
  >::: [
         "shared envelope parser and QCIS schema"
         >:: test_shared_envelope_parser_and_qcis_schema;
         "QCIS validator rejects foreign fields"
         >:: test_qcis_validator_rejects_foreign_calibration_fields;
         "generic scheduler is target independent"
         >:: test_generic_scheduler_is_target_independent;
         "generic scheduler uses target legality and overlap names"
         >:: test_generic_scheduler_uses_target_legality_and_overlap_names;
       ]

let () = run_test_tt_main suite
