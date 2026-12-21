(* AshN scheduler adapter over [Pulse_schedule_core].  AshN owns channel
   expansion, calibration validation, synchronized drive/exchange events,
   virtual-Z crossing legality and terminal measurement rules. *)

open Pulse_schedule_core

exception Input_error = Frontend.Input_error

let input_error fmt =
  Printf.ksprintf (fun message -> raise (Input_error message)) fmt

type channel = Qubit of string | Pair of string

type pair_pulse = B | CalibratedAshN | NativeAshN

type event_kind =
  | SinglePulse of { gate : Ashn.single_qubit_gate; base_phase_rad : float }
  | Exchange of {
      pulse : pair_pulse;
      controls : Ashn.controls;
      model : Ashn_model.controls;
    }
  | PairDrive of { pulse : pair_pulse; omega_over_2pi_ghz : float }
  | Idle
  | Measure

type event = (channel, event_kind) Pulse_schedule_core.event

type block = (channel, event_kind, Ashn.barrier) Pulse_schedule_core.block

type measurement = Pulse_schedule_core.measurement = {
  line : int;
  qubits : string list;
  time_ns : float;
  basis_virtual_z_rad : (string * float) list;
}

type virtual_z_op = Pulse_schedule_core.virtual_z_op = {
  at_instruction_index : int;
  qubit : string;
  radians : float;
}

type virtual_z_step = Pulse_schedule_core.virtual_z_step = {
  before_instruction_index : int;
  qubit : string;
  delta_rad : float;
  accumulated_rad : float;
}

type t = (channel, event_kind, Ashn.barrier) Pulse_schedule_core.schedule

let channel_name = function
  | Qubit qubit -> Printf.sprintf "qubit %s" qubit
  | Pair pair -> Printf.sprintf "pair %s" pair

let require_qubit_line table ~line name =
  try Ashn_calibration.qubit table name
  with Input_error message -> input_error "line %d: %s" line message

let require_pair_line table ~line (q0, q1) =
  try Ashn_calibration.pair table (q0, q1)
  with Input_error message -> input_error "line %d: %s" line message

let single_envelope (entry : Ashn_calibration.qubit) = function
  | Ashn.PiHalf -> entry.pi_half
  | Ashn.Pi -> entry.pi

let single_envelope_duration_ns table ~qubit gate =
  let entry = require_qubit_line table ~line:0 qubit in
  (single_envelope entry gate).duration_ns

let checked_positive ~line ~what value =
  if not (Float.is_finite value && value > 0.0) then
    input_error "line %d: %s must be a positive finite duration (got %g)" line
      what value

let resolve_pair_controls ~line (pair : Ashn_calibration.pair) instruction =
  match instruction with
  | Ashn.B _ -> Ashn_calibration.controls_of_pulse pair.b
  | Ashn.AshN { controls = Some controls; _ } ->
      Ashn.validate_controls ~line controls;
      controls
  | Ashn.AshN { controls = None; _ } -> (
      match pair.ashn with
      | Some pulse -> Ashn_calibration.controls_of_pulse pulse
      | None ->
          input_error
            "line %d: AshN pulse on pair %S requests the calibrated default but the pair has no \"ashn\" calibration entry"
            line pair.name)
  | _ ->
      invalid_arg "Ashn_schedule.resolve_pair_controls: expected B or AshN"

let pair_controls table ~qubit_pair instruction =
  let line =
    match instruction with
    | Ashn.B { line; _ } | Ashn.AshN { line; _ } -> line
    | _ ->
        invalid_arg
          "Ashn_schedule.pair_controls: expected a B or AshN instruction"
  in
  let pair = require_pair_line table ~line qubit_pair in
  resolve_pair_controls ~line pair instruction

let pair_pulse_of_instruction = function
  | Ashn.B { line; _ } -> (line, B)
  | Ashn.AshN { line; controls = None; _ } -> (line, CalibratedAshN)
  | Ashn.AshN { line; controls = Some _; _ } -> (line, NativeAshN)
  | _ ->
      invalid_arg
        "Ashn_schedule.pair_pulse_of_instruction: expected B or AshN"

let model_controls_of_pair ~line (pair : Ashn_calibration.pair) controls =
  try
    let model =
      Ashn_calibration.model_controls pair controls
    in
    Ashn_model.validate_controls model;
    model
  with Invalid_argument message ->
    input_error "line %d: invalid AshN pulse controls for pair %S: %s" line
      pair.name message

let validate_virtual_z_not_crossed ~line
    (pair : Ashn_calibration.pair) pair_pulse virtual_z =
  let q0, q1 = pair.qubits in
  List.iter
    (fun qubit ->
      let accumulated = virtual_z qubit in
      if Float.abs accumulated > 1e-12 then
        let pulse_name =
          match pair_pulse with B -> "B" | CalibratedAshN | NativeAshN -> "AshN"
        in
        input_error
          "line %d: unsupported virtual-Z crossing of AshN two-qubit pulse %s on pair %S: qubit %S has accumulated virtual-Z %g rad (schedule a physical single-qubit phase pulse instead of virtual-Z before a two-qubit AshN pulse)"
          line pulse_name pair.Ashn_calibration.name qubit accumulated)
    [ q0; q1 ]

let validate_instruction_against_calibration table instruction =
  match instruction with
  | Ashn.Single { line; qubit; gate; _ } ->
      let entry = require_qubit_line table ~line qubit in
      let duration = (single_envelope entry gate).duration_ns in
      checked_positive ~line ~what:"single-qubit AshN envelope duration" duration
  | Ashn.B { line; qubits } ->
      let pair = require_pair_line table ~line qubits in
      let controls = resolve_pair_controls ~line pair instruction in
      let model = model_controls_of_pair ~line pair controls in
      (try Ashn_model.validate_b_point model
       with Invalid_argument message ->
         input_error "line %d: invalid AshN B calibration for pair %S: %s" line
           pair.name message)
  | Ashn.AshN { line; qubits; _ } ->
      let pair = require_pair_line table ~line qubits in
      let controls = resolve_pair_controls ~line pair instruction in
      ignore (model_controls_of_pair ~line pair controls)
  | Ashn.Idle { line; qubit; duration_ns } ->
      ignore (require_qubit_line table ~line qubit);
      checked_positive ~line ~what:"idle duration" duration_ns
  | Ashn.Measure { line; qubits } ->
      List.iter
        (fun qubit -> ignore (require_qubit_line table ~line qubit))
        qubits
  | Ashn.Barrier { line; targets } ->
      List.iter
        (fun target ->
          if
            Ashn_calibration.find_qubit table target = None
            && not (List.mem target (Ashn_calibration.pair_names table))
          then
            input_error
              "line %d: barrier target %S is not a configured AshN qubit or pair"
              line target)
        targets

let validate_program_against_calibration table instructions =
  let blocks = Ashn.build_blocks instructions in
  Ashn.validate_program { Ashn.instructions; blocks };
  List.iter (validate_instruction_against_calibration table) instructions

(* Build the AshN target description for the shared scheduler core. *)
let schedule ?(virtual_z_ops = []) (program : Ashn.program)
    (table : Ashn_calibration.table) =
  let instructions = program.instructions in
  let target :
      (Ashn.instruction, channel, event_kind, Ashn.barrier)
      Pulse_schedule_core.target =
    {
      instructions;
      line_of =
        (function
          | Ashn.Single { line; _ }
          | Ashn.B { line; _ }
          | Ashn.AshN { line; _ }
          | Ashn.Idle { line; _ }
          | Ashn.Measure { line; _ }
          | Ashn.Barrier { line; _ } -> line);
      barrier_of =
        (function Ashn.Barrier barrier -> Some barrier | _ -> None);
      validate = (fun instructions -> validate_program_against_calibration table instructions);
      channel_name;
      expand =
        (fun ~instruction_index:_ ~virtual_z instruction ->
          match instruction with
          | Ashn.Single { line; gate; qubit; phase_rad } ->
              let entry = require_qubit_line table ~line qubit in
              let envelope = single_envelope entry gate in
              let duration = envelope.duration_ns in
              checked_positive ~line ~what:"single-qubit AshN envelope duration"
                duration;
              let vz = virtual_z qubit in
              let phase = Ashn.drive_phase_rad phase_rad ~virtual_z_rad:vz in
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind =
                    SinglePulse { gate; base_phase_rad = phase_rad };
                  spec_duration_ns = duration;
                  spec_phase_rad = Some phase;
                  spec_virtual_z_rad = Some vz;
                };
              ]
          | Ashn.B { line; qubits } as instruction ->
              let pair = require_pair_line table ~line qubits in
              let line_pulse, pulse = pair_pulse_of_instruction instruction in
              ignore line_pulse;
              let controls = resolve_pair_controls ~line pair instruction in
              let model = model_controls_of_pair ~line pair controls in
              (try Ashn_model.validate_b_point model
               with Invalid_argument message ->
                 input_error
                   "line %d: invalid AshN B calibration for pair %S: %s" line
                   pair.name message);
              validate_virtual_z_not_crossed ~line pair pulse virtual_z;
              let q0, q1 = pair.qubits in
              let duration = controls.duration_ns in
              checked_positive ~line ~what:"AshN pair pulse duration" duration;
              [
                {
                  Pulse_schedule_core.spec_channel = Pair pair.name;
                  spec_kind = Exchange { pulse; controls; model };
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = None;
                };
                {
                  Pulse_schedule_core.spec_channel = Qubit q0;
                  spec_kind =
                    PairDrive
                      {
                        pulse;
                        omega_over_2pi_ghz = controls.omega1_over_2pi_ghz;
                      };
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z q0);
                };
                {
                  Pulse_schedule_core.spec_channel = Qubit q1;
                  spec_kind =
                    PairDrive
                      {
                        pulse;
                        omega_over_2pi_ghz = controls.omega2_over_2pi_ghz;
                      };
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z q1);
                };
              ]
          | Ashn.AshN { line; qubits; _ } as instruction ->
              let pair = require_pair_line table ~line qubits in
              let line_pulse, pulse = pair_pulse_of_instruction instruction in
              ignore line_pulse;
              let controls = resolve_pair_controls ~line pair instruction in
              let model = model_controls_of_pair ~line pair controls in
              validate_virtual_z_not_crossed ~line pair pulse virtual_z;
              let q0, q1 = pair.qubits in
              let duration = controls.duration_ns in
              checked_positive ~line ~what:"AshN pair pulse duration" duration;
              [
                {
                  Pulse_schedule_core.spec_channel = Pair pair.name;
                  spec_kind = Exchange { pulse; controls; model };
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = None;
                };
                {
                  Pulse_schedule_core.spec_channel = Qubit q0;
                  spec_kind =
                    PairDrive
                      {
                        pulse;
                        omega_over_2pi_ghz = controls.omega1_over_2pi_ghz;
                      };
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z q0);
                };
                {
                  Pulse_schedule_core.spec_channel = Qubit q1;
                  spec_kind =
                    PairDrive
                      {
                        pulse;
                        omega_over_2pi_ghz = controls.omega2_over_2pi_ghz;
                      };
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z q1);
                };
              ]
          | Ashn.Idle { line; qubit; duration_ns } ->
              ignore (require_qubit_line table ~line qubit);
              checked_positive ~line ~what:"idle duration" duration_ns;
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind = Idle;
                  spec_duration_ns = duration_ns;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z qubit);
                };
              ]
          | Ashn.Measure { line; qubits } ->
              List.iter
                (fun qubit -> ignore (require_qubit_line table ~line qubit))
                qubits;
              List.map
                (fun qubit ->
                  {
                    Pulse_schedule_core.spec_channel = Qubit qubit;
                    spec_kind = Measure;
                    spec_duration_ns = 0.0;
                    spec_phase_rad = None;
                    spec_virtual_z_rad = Some (virtual_z qubit);
                  })
                qubits
          | Ashn.Barrier _ -> assert false);
      validate_block =
        (fun ~items ->
          let contains_measure =
            List.exists
              (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                match item.item_kind with Measure -> true | _ -> false)
              items
          in
          (match items with
          | _
            when contains_measure
                 && List.exists
                      (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                        match item.item_kind with Measure -> false | _ -> true)
                      items ->
              let measure_line =
                List.find_map
                  (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                    match item.item_kind with
                    | Measure -> Some item.item_line
                    | _ -> None)
                  items
                |> Option.get
              in
              input_error
                "line %d: terminal measurement M must be the only instruction \
                 in its block; separate preceding instructions with barrier B"
                measure_line
          | _ -> ());
          match
            List.find_opt
              (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                match item.item_kind with Measure -> true | _ -> false)
              items
          with
          | Some measure_item ->
              let qubits =
                List.filter_map
                  (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                    match item.item_channel with
                    | Qubit qubit -> Some qubit
                    | Pair _ -> None)
                  items
              in
              Some (measure_item.item_line, qubits)
          | None -> None);
      virtual_z_targets = Ashn_calibration.qubit_names table;
      validate_virtual_z_target =
        (fun name ->
          match Ashn_calibration.find_qubit table name with
          | Some _ -> ()
          | None ->
              input_error
                "virtual-Z insertion references unknown AshN qubit %S (not in \
                 AshN calibration)"
                name);
      virtual_z_basis_phase =
        (fun ~target:_ ~accumulated_rad ->
          Ashn.measurement_basis_rad ~virtual_z_rad:accumulated_rad);
    }
  in
  Pulse_schedule_core.schedule ~virtual_z_ops ~target ()

let virtual_z_of (schedule : t) qubit =
  match List.assoc_opt qubit schedule.virtual_z with
  | Some value -> value
  | None -> 0.0

let events_on (schedule : t) channel =
  List.filter (fun (event : event) -> event.channel = channel) schedule.events
