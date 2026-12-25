(* QCIS adapter for [Pulse_schedule_core].  It supplies QCIS-specific channel
   names, gate/idle/CZ/measurement expansion, phase conventions and terminal
   measurement validation; the exposed schedule types alias the core ones. *)

open Pulse_schedule_core

let input_error = Frontend.input_error

type channel = Qubit of string | Coupler of string | Readout of string

type event_kind =
  | Gate of Qcis.Gate.t
  | Virtual_z of Qcis.Phase_gate.t
  | Flux
  | Idle
  | Lru
  | Rst
  | Erst
  | Measure

type event = (channel, event_kind) Pulse_schedule_core.event

type block = (channel, event_kind, Qcis.barrier) Pulse_schedule_core.block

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

type t = (channel, event_kind, Qcis.barrier) Pulse_schedule_core.schedule

(* Human-readable channel label used in overlap and calibration errors. *)
let channel_name = function
  | Qubit qubit -> "qubit " ^ qubit
  | Coupler coupler -> "coupler " ^ coupler
  | Readout line -> "readout " ^ line

(* Gate phase convention: X/X2P have 0 drive phase, Y/Y2P pi/2, X2M pi,
   Y2M -pi/2.  Virtual-Z adds to the drive phase and to the measurement basis. *)
let gate_phase_rad = Qcis.Gate.phase_rad

let require_qubit_line table ~line name =
  match Calibration.Table.find_qubit table name with
  | Some qubit -> qubit
  | None ->
      input_error "line %d: qubit %S is not in the calibration table" line name

let require_coupler_line table ~line name =
  match Calibration.Table.find_coupler table name with
  | Some coupler -> coupler
  | None ->
      input_error "line %d: coupler %S is not in the calibration table" line name

(* Cross-check a coupler's endpoints against the configured qubits. *)
let validate_coupler_pair table ~line (coupler : Calibration.coupler) =
  let first, second = coupler.Calibration.qubits in
  if first = second then
    input_error
      "line %d: calibration coupler %S pairs the same qubit %S with itself"
      line coupler.name first;
  List.iter
    (fun endpoint ->
      match Calibration.Table.find_qubit table endpoint with
      | Some _ -> ()
      | None ->
          input_error
            "line %d: calibration coupler %S references unknown qubit %S"
            line coupler.name endpoint)
    [ first; second ]

let checked_positive ~line ~what value =
  if not (Float.is_finite value) || value <= 0.0 then
    input_error "line %d: %s must be a positive finite duration (got %g)" line
      what value

let require_resonator_calibration ~line ~what qubit (entry : Calibration.qubit) =
  match entry.Calibration.resonator with
  | Some resonator -> resonator
  | None ->
      input_error
        "line %d: qubit %S is missing calibration field \"resonator\" required \
         by %s"
        line qubit what

let require_sideband_calibration ~line ~what ~field qubit descriptor =
  match descriptor with
  | Some descriptor -> descriptor
  | None ->
      input_error
        "line %d: qubit %S is missing calibration field %S required by %s"
        line qubit field what

let reset_duration_ns ~line ~what (sideband : Calibration.Sideband.t) =
  let duration = sideband.Calibration.Sideband.duration_ns in
  checked_positive ~line ~what duration;
  duration

let qubit_envelope (qubit : Calibration.qubit) = function
  | Qcis.Gate.X | Qcis.Gate.Y | Qcis.Gate.XY _ -> qubit.pi
  | Qcis.Gate.X2P | Qcis.Gate.X2M | Qcis.Gate.Y2P | Qcis.Gate.Y2M | Qcis.Gate.XY2P _ | Qcis.Gate.XY2M _ ->
      qubit.pi_half

let gate_envelope_duration_ns table ~qubit gate =
  let entry = Calibration.Table.qubit table qubit in
  (qubit_envelope entry gate).Calibration_common.Envelope.duration_ns

let validate_measurement table ~line qubits =
  let rec check seen = function
    | [] -> ()
    | qubit :: rest ->
        if List.mem qubit seen then
          input_error "line %d: duplicate qubit %S in terminal measurement M"
            line qubit;
        ignore (require_qubit_line table ~line qubit);
        check (qubit :: seen) rest
  in
  check [] qubits

(* Enforce the QCIS structural rule: at most one M and nothing after it. *)
let check_terminal_structure table instructions =
  let seen_measure = ref false in
  List.iter
    (fun instruction ->
      match instruction with
      | Qcis.Measure { line; qubits } ->
          if !seen_measure then
            input_error "line %d: only one terminal measurement M is allowed" line;
          seen_measure := true;
          validate_measurement table ~line qubits
      | Qcis.Barrier _ -> ()
      | Qcis.Gate { line; _ }
      | Qcis.Virtual_z { line; _ }
      | Qcis.Rotation { line; _ }
      | Qcis.Cz { line; _ }
      | Qcis.Cnot { line; _ }
      | Qcis.Idle { line; _ }
      | Qcis.Lru { line; _ }
      | Qcis.Rst { line; _ }
      | Qcis.Erst { line; _ } ->
          if !seen_measure then
            input_error "line %d: instruction after terminal measurement M" line)
    instructions

(* Build the QCIS target description and invoke the neutral scheduler.
   Measurement M emits zero-time measure items whose block becomes the
   terminal measurement record; CZ pulses occupy the coupler flux channel.
   Overlapping channels in one block are rejected, and a block containing M
   must contain nothing else. *)
let schedule ?(virtual_z_ops = []) program (table : Calibration.Table.t) =
  let instructions =
    match (program : Qcis.program) with { instructions; _ } -> instructions
  in
  let textual_ops =
    List.concat
      (List.mapi
         (fun index (instruction : Qcis.instruction) ->
           match instruction with
           | Qcis.Virtual_z { line; qubit; phase } ->
               let radians = Qcis.Phase_gate.radians phase in
               if not (Float.is_finite radians) then
                 input_error
                   "line %d: virtual-Z angle on %S must be finite" line qubit;
               [
                 {
                   at_instruction_index = index;
                   qubit;
                   radians;
                 };
               ]
           | _ -> [])
         instructions)
  in
  let all_virtual_z_ops =
    match (virtual_z_ops, textual_ops) with
    | [], ops | ops, [] -> ops
    | provided, textual ->
        List.stable_sort
          (fun left right ->
            compare left.at_instruction_index right.at_instruction_index)
          (provided @ textual)
  in
  let qcis_target :
      (Qcis.instruction, channel, event_kind, Qcis.barrier)
      Pulse_schedule_core.target =
    {
      instructions;
      line_of =
        (function
          | Qcis.Gate { line; _ }
          | Qcis.Rotation { line; _ }
          | Qcis.Virtual_z { line; _ }
          | Qcis.Cz { line; _ }
          | Qcis.Cnot { line; _ }
          | Qcis.Idle { line; _ }
          | Qcis.Lru { line; _ }
          | Qcis.Rst { line; _ }
          | Qcis.Erst { line; _ }
          | Qcis.Measure { line; _ }
          | Qcis.Barrier { line; _ } -> line);
      barrier_of =
        (function Qcis.Barrier barrier -> Some barrier | _ -> None);
      validate = (fun instructions -> check_terminal_structure table instructions);
      channel_name;
      expand =
        (fun ~instruction_index:_ ~virtual_z instruction ->
          match instruction with
          | Qcis.Gate { line; gate; qubit } ->
              let entry = require_qubit_line table ~line qubit in
              let envelope = qubit_envelope entry gate in
              let duration = envelope.Calibration_common.Envelope.duration_ns in
              checked_positive ~line ~what:"gate envelope duration" duration;
              let virtual_z = virtual_z qubit in
              let phase = Qcis.Gate.drive_phase_rad gate ~virtual_z_rad:virtual_z in
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind = Gate gate;
                  spec_duration_ns = duration;
                  spec_phase_rad = Some phase;
                  spec_virtual_z_rad = Some virtual_z;
                };
              ]
          | Qcis.Virtual_z { line; qubit; phase } ->
              ignore (require_qubit_line table ~line qubit);
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind = Virtual_z phase;
                  spec_duration_ns = 0.0;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z qubit);
                };
              ]
          | Qcis.Idle { line; qubit; duration_ns } ->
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
          | Qcis.Lru { line; qubit } ->
              let entry = require_qubit_line table ~line qubit in
              ignore (require_resonator_calibration ~line ~what:"LRU" qubit entry);
              let sideband =
                require_sideband_calibration ~line ~what:"LRU" ~field:"lru"
                  qubit entry.Calibration.lru
              in
              let duration = reset_duration_ns ~line ~what:"LRU pulse duration" sideband in
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind = Lru;
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z qubit);
                };
              ]
          | Qcis.Rst { line; qubit } ->
              let entry = require_qubit_line table ~line qubit in
              ignore (require_resonator_calibration ~line ~what:"RST" qubit entry);
              let rst =
                require_sideband_calibration ~line ~what:"RST" ~field:"rst"
                  qubit entry.Calibration.rst
              in
              let f_duration =
                reset_duration_ns ~line ~what:"RST f_lru pulse duration"
                  rst.Calibration.f_lru
              in
              let e_duration =
                reset_duration_ns ~line ~what:"RST e_rst pulse duration"
                  rst.Calibration.e_rst
              in
              let duration = f_duration +. e_duration in
              checked_positive ~line ~what:"RST total pulse duration" duration;
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind = Rst;
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z qubit);
                };
              ]
          | Qcis.Erst { line; qubit } ->
              let entry = require_qubit_line table ~line qubit in
              ignore
                (require_resonator_calibration ~line ~what:"ERST" qubit entry);
              let rst =
                require_sideband_calibration ~line ~what:"ERST" ~field:"rst"
                  qubit entry.Calibration.rst
              in
              let duration =
                reset_duration_ns ~line ~what:"ERST e_rst pulse duration"
                  rst.Calibration.e_rst
              in
              [
                {
                  Pulse_schedule_core.spec_channel = Qubit qubit;
                  spec_kind = Erst;
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = Some (virtual_z qubit);
                };
              ]
          | Qcis.Cz { line; coupler } ->
              let entry = require_coupler_line table ~line coupler in
              validate_coupler_pair table ~line entry;
              let duration = entry.Calibration.flux.Calibration_common.Envelope.duration_ns in
              checked_positive ~line ~what:"CZ flux envelope duration" duration;
              [
                {
                  Pulse_schedule_core.spec_channel = Coupler coupler;
                  spec_kind = Flux;
                  spec_duration_ns = duration;
                  spec_phase_rad = None;
                  spec_virtual_z_rad = None;
                };
              ]
          | Qcis.Measure { line; qubits } ->
              validate_measurement table ~line qubits;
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
          | Qcis.Rotation { line; _ } ->
              input_error
                "line %d: textual rotation must be lowered before scheduling"
                line
          | Qcis.Cnot { line; _ } ->
              input_error
                "line %d: CNOT must be lowered before scheduling" line
          | Qcis.Barrier _ -> assert false);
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
          let reset_items =
            List.filter
              (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                match item.item_kind with
                | Lru | Rst | Erst -> true
                | _ -> false)
              items
          in
          (match reset_items with
          | [] -> ()
          | _ :: (_ :: _ as rest) ->
              let second = List.hd rest in
              input_error
                "line %d: only one LRU/RST instruction is allowed in a block; \
                 separate resets with barrier B"
                second.item_line
          | [ reset ] ->
              List.iter
                (fun (item : (channel, event_kind) Pulse_schedule_core.item) ->
                  if
                    item.item_channel = reset.item_channel
                    && item.item_instruction_index
                       <> reset.item_instruction_index
                  then
                    let line = max reset.item_line item.item_line in
                    input_error
                      "line %d: LRU/RST cannot overlap another instruction on %s \
                       in the same block (separate them with barrier B)"
                      line (channel_name reset.item_channel))
                items);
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
                    | Coupler _ | Readout _ -> None)
                  items
              in
              Some (measure_item.item_line, qubits)
          | None -> None);
      virtual_z_targets = Calibration.Table.qubit_names table;
      validate_virtual_z_target =
        (fun name ->
          match Calibration.Table.find_qubit table name with
          | Some _ -> ()
          | None ->
              input_error
                "virtual-Z insertion references unknown qubit %S (not in \
                 calibration)"
                name);
      virtual_z_basis_phase =
        (fun ~target:_ ~accumulated_rad ->
          Qcis.measurement_basis_rad ~virtual_z_rad:accumulated_rad);
    }
  in
  Pulse_schedule_core.schedule ~virtual_z_ops:all_virtual_z_ops
    ~target:qcis_target ()

(* Query helpers used by lowering and tests. *)
let virtual_z_of (schedule : t) qubit =
  match List.assoc_opt qubit schedule.virtual_z with
  | Some value -> value
  | None -> input_error "qubit %S is not in the schedule" qubit

let events_on (schedule : t) channel =
  List.filter (fun event -> event.channel = channel) schedule.events
