(* Target-neutral pulse scheduler.  It knows only blocks, channels, event
   specs and virtual-Z insertions; the target adapter supplies instruction
   validation, channel expansion, measurement detection and basis phase
   conversion.  A block runs all its instructions in parallel (duration = max
   event duration); channels may appear at most once per block; a barrier
   finalises the current block, and zero-time events keep their start=end
   timestamp. *)

let input_error = Frontend.input_error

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

type ('channel, 'kind) event_spec = {
  spec_channel : 'channel;
  spec_kind : 'kind;
  spec_duration_ns : float;
  spec_phase_rad : float option;
  spec_virtual_z_rad : float option;
}

type ('channel, 'kind) item = {
  item_channel : 'channel;
  item_kind : 'kind;
  item_line : int;
  item_instruction_index : int;
  item_duration_ns : float;
  item_phase_rad : float option;
  item_virtual_z_rad : float option;
}

type ('channel, 'kind) event = {
  block : int;
  instruction_index : int;
  channel : 'channel;
  kind : 'kind;
  line : int;
  start_ns : float;
  end_ns : float;
  pulse_duration_ns : float;
  idle_after_ns : float;
  drive_phase_rad : float option;
  virtual_z_rad : float option;
}

type ('channel, 'kind, 'barrier) block = {
  index : int;
  start_ns : float;
  end_ns : float;
  duration_ns : float;
  events : ('channel, 'kind) event list;
  barrier : 'barrier option;
}

type measurement = {
  line : int;
  qubits : string list;
  time_ns : float;
  basis_virtual_z_rad : (string * float) list;
}

type ('channel, 'kind, 'barrier) schedule = {
  blocks : ('channel, 'kind, 'barrier) block list;
  events : ('channel, 'kind) event list;
  total_duration_ns : float;
  measurements : string list;
  measurement : measurement option;
  virtual_z : (string * float) list;
  virtual_z_steps : virtual_z_step list;
}

type ('instruction, 'channel, 'kind, 'barrier) target = {
  instructions : 'instruction list;
  line_of : 'instruction -> int;
  barrier_of : 'instruction -> 'barrier option;
  validate : 'instruction list -> unit;
  channel_name : 'channel -> string;
  expand :
    instruction_index:int ->
    virtual_z:(string -> float) ->
    'instruction ->
    ('channel, 'kind) event_spec list;
  validate_block :
    items:('channel, 'kind) item list -> (int * string list) option;
  virtual_z_targets : string list;
  validate_virtual_z_target : string -> unit;
  virtual_z_basis_phase : target:string -> accumulated_rad:float -> float;
}

(* Main scheduler entry point.  Virtual-Z ops are applied immediately before
   the instruction at their insertion index (including the end-of-program
   index), and accumulated rotations are snapshotted into measurement basis
   metadata so terminal readout can undo them if needed. *)
let schedule ?(virtual_z_ops = [])
    ~(target : ('instruction, 'channel, 'kind, 'barrier) target) () =
  let instructions = target.instructions in
  let instruction_count = List.length instructions in
  target.validate instructions;
  let virtual_z_table = Hashtbl.create 16 in
  List.iter
    (fun name -> Hashtbl.replace virtual_z_table name 0.0)
    target.virtual_z_targets;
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
      target.validate_virtual_z_target op.qubit;
      if not (Float.is_finite op.radians) then
        input_error "virtual-Z rotation on %S must be finite (got %g)" op.qubit
          op.radians;
      ops_by_index.(op.at_instruction_index) <-
        ops_by_index.(op.at_instruction_index) @ [ op ])
    virtual_z_ops;
  let virtual_z_value target_name = Hashtbl.find virtual_z_table target_name in
  let steps = ref [] in
  let apply_virtual_z_ops index =
    List.iter
      (fun (op : virtual_z_op) ->
        let current = virtual_z_value op.qubit in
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
      (fun name ->
        ( name,
          target.virtual_z_basis_phase ~target:name
            ~accumulated_rad:(virtual_z_value name) ))
      target.virtual_z_targets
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
        let block_measurement =
          target.validate_block ~items:block_items
        in
        let seen_channels = Hashtbl.create 8 in
        List.iter
          (fun (item : ('channel, 'kind) item) ->
            match Hashtbl.find_opt seen_channels item.item_channel with
            | None ->
                Hashtbl.add seen_channels item.item_channel item.item_line
            | Some previous_line ->
                input_error
                  "line %d: target %s overlaps line %d in the same block \
                   (separate concurrent work with barrier B)"
                  item.item_line (target.channel_name item.item_channel)
                  previous_line)
          block_items;
        let block_duration =
          List.fold_left
            (fun maximum (item : ('channel, 'kind) item) ->
              Float.max maximum item.item_duration_ns)
            0.0 block_items
        in
        let block_start = !total in
        let block_end = block_start +. block_duration in
        let index = !block_index in
        block_index := index + 1;
        let events =
          List.map
            (fun (item : ('channel, 'kind) item) ->
              let end_ns = block_start +. item.item_duration_ns in
              {
                block = index;
                instruction_index = item.item_instruction_index;
                channel = item.item_channel;
                kind = item.item_kind;
                line = item.item_line;
                start_ns = block_start;
                end_ns;
                pulse_duration_ns = item.item_duration_ns;
                idle_after_ns = block_end -. end_ns;
                drive_phase_rad = item.item_phase_rad;
                virtual_z_rad = item.item_virtual_z_rad;
              })
            block_items
        in
        (match block_measurement with
        | Some (measure_line, qubits) ->
            measurements := qubits;
            measurement :=
              Some
                {
                  line = measure_line;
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
      match target.barrier_of instruction with
      | Some barrier -> finalize_block (Some barrier)
      | None ->
          let items =
            List.map
              (fun (spec : ('channel, 'kind) event_spec) ->
                {
                  item_channel = spec.spec_channel;
                  item_kind = spec.spec_kind;
                  item_line = target.line_of instruction;
                  item_instruction_index = instruction_index;
                  item_duration_ns = spec.spec_duration_ns;
                  item_phase_rad = spec.spec_phase_rad;
                  item_virtual_z_rad = spec.spec_virtual_z_rad;
                })
              (target.expand ~instruction_index
                 ~virtual_z:virtual_z_value instruction)
          in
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
