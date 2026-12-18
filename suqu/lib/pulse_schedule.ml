let input_error = Frontend.input_error

type channel = Qubit of string | Coupler of string | Readout of string

type event_kind = Gate of Qcis.gate | Flux | Idle | Measure

type event = {
  block : int;
  instruction_index : int;
  channel : channel;
  kind : event_kind;
  line : int;
  start_ns : float;
  end_ns : float;
  pulse_duration_ns : float;
  idle_after_ns : float;
  drive_phase_rad : float option;
  virtual_z_rad : float option;
}

type block = {
  index : int;
  start_ns : float;
  end_ns : float;
  duration_ns : float;
  events : event list;
  barrier : Qcis.barrier option;
}

type measurement = {
  line : int;
  qubits : string list;
  time_ns : float;
  basis_virtual_z_rad : (string * float) list;
}

type virtual_z_op = {
  at_instruction_index : int;
  qubit : string;
  radians : float;
}

type virtual_z_step = {
  before_instruction_index : int;
  qubit : string;
  delta_rad : float;
  accumulated_rad : float;
}

type t = {
  blocks : block list;
  events : event list;
  total_duration_ns : float;
  measurements : string list;
  measurement : measurement option;
  virtual_z : (string * float) list;
  virtual_z_steps : virtual_z_step list;
}

let channel_name = function
  | Qubit qubit -> "qubit " ^ qubit
  | Coupler coupler -> "coupler " ^ coupler
  | Readout line -> "readout " ^ line

let gate_phase_rad = function
  | Qcis.X | Qcis.X2P -> 0.0
  | Qcis.Y | Qcis.Y2P -> Float.pi /. 2.0
  | Qcis.X2M -> Float.pi
  | Qcis.Y2M -> -.Float.pi /. 2.0

let require_qubit_line table ~line name =
  match Calibration.find_qubit table name with
  | Some qubit -> qubit
  | None ->
      input_error "line %d: qubit %S is not in the calibration table" line name

let require_coupler_line table ~line name =
  match Calibration.find_coupler table name with
  | Some coupler -> coupler
  | None ->
      input_error "line %d: coupler %S is not in the calibration table" line name

let validate_coupler_pair table ~line (coupler : Calibration.coupler) =
  let first, second = coupler.Calibration.qubits in
  if first = second then
    input_error
      "line %d: calibration coupler %S pairs the same qubit %S with itself"
      line coupler.name first;
  List.iter
    (fun endpoint ->
      match Calibration.find_qubit table endpoint with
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

let qubit_envelope (qubit : Calibration.qubit) = function
  | Qcis.X | Qcis.Y -> qubit.pi
  | Qcis.X2P | Qcis.X2M | Qcis.Y2P | Qcis.Y2M -> qubit.pi_half

let gate_envelope_duration_ns table ~qubit gate =
  let entry = Calibration.qubit table qubit in
  (qubit_envelope entry gate).Calibration.duration_ns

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
      | Qcis.Gate { line; _ } | Qcis.Cz { line; _ } | Qcis.Idle { line; _ } ->
          if !seen_measure then
            input_error "line %d: instruction after terminal measurement M" line)
    instructions

type scheduled_channel = {
  target_channel : channel;
  target_kind : event_kind;
  target_line : int;
  target_instruction_index : int;
  target_duration_ns : float;
  target_phase_rad : float option;
  target_virtual_z_rad : float option;
}

let schedule ?(virtual_z_ops = []) program (table : Calibration.table) =
  let instructions =
    match (program : Qcis.program) with { instructions; _ } -> instructions
  in
  let instruction_count = List.length instructions in
  check_terminal_structure table instructions;
  let virtual_z_table = Hashtbl.create 16 in
  List.iter
    (fun name -> Hashtbl.replace virtual_z_table name 0.0)
    (Calibration.qubit_names table);
  let ops_by_index = Array.make (instruction_count + 1) [] in
  List.iter
    (fun (op : virtual_z_op) ->
      if
        op.at_instruction_index < 0
        || op.at_instruction_index > instruction_count
      then
        input_error
          "virtual-Z insertion index %d is outside the program (0..%d)"
          op.at_instruction_index instruction_count;
      (match Calibration.find_qubit table op.qubit with
      | Some _ -> ()
      | None ->
          input_error
            "virtual-Z insertion references unknown qubit %S (not in calibration)"
            op.qubit);
      if not (Float.is_finite op.radians) then
        input_error "virtual-Z rotation on %S must be finite (got %g)" op.qubit
          op.radians;
      ops_by_index.(op.at_instruction_index) <-
        ops_by_index.(op.at_instruction_index) @ [ op ])
    virtual_z_ops;
  let steps = ref [] in
  let apply_virtual_z_ops index =
    List.iter
      (fun (op : virtual_z_op) ->
        let current = Hashtbl.find virtual_z_table op.qubit in
        let accumulated = current +. op.radians in
        Hashtbl.replace virtual_z_table op.qubit accumulated;
        steps :=
          {
            before_instruction_index = index;
            qubit = op.qubit;
            delta_rad = op.radians;
            accumulated_rad = accumulated;
          }
          :: !steps)
      ops_by_index.(index)
  in
  let virtual_z_snapshot () =
    List.map
      (fun name -> (name, Hashtbl.find virtual_z_table name))
      (Calibration.qubit_names table)
  in
  let schedule_instruction instruction_index instruction =
    match instruction with
    | Qcis.Gate { line; gate; qubit } ->
        let entry = require_qubit_line table ~line qubit in
        let envelope = qubit_envelope entry gate in
        let duration = envelope.Calibration.duration_ns in
        checked_positive ~line ~what:"gate envelope duration" duration;
        let virtual_z = Hashtbl.find virtual_z_table qubit in
        let phase = gate_phase_rad gate +. virtual_z in
        [
          {
            target_channel = Qubit qubit;
            target_kind = Gate gate;
            target_line = line;
            target_instruction_index = instruction_index;
            target_duration_ns = duration;
            target_phase_rad = Some phase;
            target_virtual_z_rad = Some virtual_z;
          };
        ]
    | Qcis.Idle { line; qubit; duration_ns } ->
        ignore (require_qubit_line table ~line qubit);
        checked_positive ~line ~what:"idle duration" duration_ns;
        [
          {
            target_channel = Qubit qubit;
            target_kind = Idle;
            target_line = line;
            target_instruction_index = instruction_index;
            target_duration_ns = duration_ns;
            target_phase_rad = None;
            target_virtual_z_rad = Some (Hashtbl.find virtual_z_table qubit);
          };
        ]
    | Qcis.Cz { line; coupler } ->
        let entry = require_coupler_line table ~line coupler in
        validate_coupler_pair table ~line entry;
        let duration = entry.Calibration.flux.Calibration.duration_ns in
        checked_positive ~line ~what:"CZ flux envelope duration" duration;
        [
          {
            target_channel = Coupler coupler;
            target_kind = Flux;
            target_line = line;
            target_instruction_index = instruction_index;
            target_duration_ns = duration;
            target_phase_rad = None;
            target_virtual_z_rad = None;
          };
        ]
    | Qcis.Measure { line; qubits } ->
        validate_measurement table ~line qubits;
        List.map
          (fun qubit ->
            {
              target_channel = Qubit qubit;
              target_kind = Measure;
              target_line = line;
              target_instruction_index = instruction_index;
              target_duration_ns = 0.0;
              target_phase_rad = None;
              target_virtual_z_rad = Some (Hashtbl.find virtual_z_table qubit);
            })
          qubits
    | Qcis.Barrier _ -> assert false
  in
  let blocks = ref [] in
  let all_events = ref [] in
  let total = ref 0.0 in
  let block_index = ref 0 in
  let pending = ref [] in
  let measurement = ref None in
  let measurements = ref [] in
  let finalize_block barrier =
    let block_items = List.rev !pending in
    pending := [];
    match block_items with
    | [] -> ()
    | _ ->
        let contains_measure =
          List.exists
            (fun (item : scheduled_channel) ->
              match item.target_kind with Measure -> true | _ -> false)
            block_items
        in
        (match block_items with
        | _
          when contains_measure
               && List.exists
                    (fun (item : scheduled_channel) ->
                      match item.target_kind with Measure -> false | _ -> true)
                    block_items ->
            let measure_line =
              List.find_map
                (fun (item : scheduled_channel) ->
                  match item.target_kind with
                  | Measure -> Some item.target_line
                  | _ -> None)
                block_items
              |> Option.get
            in
            input_error
              "line %d: terminal measurement M must be the only instruction in \
               its block; separate preceding instructions with barrier B"
              measure_line
        | _ -> ());
        let seen_channels = Hashtbl.create 8 in
        List.iter
          (fun (item : scheduled_channel) ->
            match Hashtbl.find_opt seen_channels item.target_channel with
            | None ->
                Hashtbl.add seen_channels item.target_channel item.target_line
            | Some previous_line ->
                input_error
                  "line %d: target %s overlaps line %d in the same block \
                   (separate concurrent work with barrier B)"
                  item.target_line (channel_name item.target_channel)
                  previous_line)
          block_items;
        let block_duration =
          List.fold_left
            (fun maximum (item : scheduled_channel) ->
              Float.max maximum item.target_duration_ns)
            0.0 block_items
        in
        let block_start = !total in
        let block_end = block_start +. block_duration in
        let index = !block_index in
        block_index := index + 1;
        let events =
          List.map
            (fun (item : scheduled_channel) ->
              let end_ns = block_start +. item.target_duration_ns in
              {
                block = index;
                instruction_index = item.target_instruction_index;
                channel = item.target_channel;
                kind = item.target_kind;
                line = item.target_line;
                start_ns = block_start;
                end_ns;
                pulse_duration_ns = item.target_duration_ns;
                idle_after_ns = block_end -. end_ns;
                drive_phase_rad = item.target_phase_rad;
                virtual_z_rad = item.target_virtual_z_rad;
              })
            block_items
        in
        (match
           List.find_opt
             (fun (item : scheduled_channel) ->
               match item.target_kind with Measure -> true | _ -> false)
             block_items
         with
        | Some measure_item ->
            let qubits =
              List.filter_map
                (fun (item : scheduled_channel) ->
                  match item.target_channel with
                  | Qubit qubit -> Some qubit
                  | Coupler _ | Readout _ -> None)
                block_items
            in
            measurements := qubits;
            measurement :=
              Some
                {
                  line = measure_item.target_line;
                  qubits;
                  time_ns = block_end;
                  basis_virtual_z_rad = virtual_z_snapshot ();
                }
        | None -> ());
        blocks :=
          {
            index;
            start_ns = block_start;
            end_ns = block_end;
            duration_ns = block_duration;
            events;
            barrier;
          }
          :: !blocks;
        all_events := !all_events @ events;
        total := block_end
  in
  List.iteri
    (fun instruction_index instruction ->
      apply_virtual_z_ops instruction_index;
      match instruction with
      | Qcis.Barrier barrier -> finalize_block (Some barrier)
      | other ->
          let items = schedule_instruction instruction_index other in
          pending := List.rev_append items !pending)
    instructions;
  apply_virtual_z_ops instruction_count;
  finalize_block None;
  {
    blocks = List.rev !blocks;
    events = !all_events;
    total_duration_ns = !total;
    measurements = !measurements;
    measurement = !measurement;
    virtual_z = virtual_z_snapshot ();
    virtual_z_steps = List.rev !steps;
  }

let virtual_z_of (schedule : t) qubit =
  match List.assoc_opt qubit schedule.virtual_z with
  | Some value -> value
  | None -> input_error "qubit %S is not in the schedule" qubit

let events_on (schedule : t) channel =
  List.filter (fun event -> event.channel = channel) schedule.events
