(** Target-neutral timed scheduling core.

    A target instruction set supplies its own instruction representation,
    instruction duration/phase/channel expansion, barrier classification,
    channel labels, virtual-Z key conventions, and legality checks. The core
    only performs the target-independent bookkeeping:

    - barriers split the instruction stream into blocks that run concurrently;
    - channels in one block must be disjoint;
    - a block's duration is the maximum duration of its channel events, with
      later-finishing events idling only until the block ends;
    - virtual-Z operations are inserted at instruction boundaries, accumulated
      per target key, and recorded as steps and terminal measurement basis;
    - target-provided block validation may report a measurement and its qubit
      list, which is recorded with the accumulated measurement basis.

    No instruction-set gate enum or calibration table is part of this
    interface. *)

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

(** A target instruction set's scheduling adapter. *)
type ('instruction, 'channel, 'kind, 'barrier) target = {
  instructions : 'instruction list;
  line_of : 'instruction -> int;
  barrier_of : 'instruction -> 'barrier option;
  validate : 'instruction list -> unit;
      (** Program-level legality rules, run before any timing work. *)
  channel_name : 'channel -> string;
  expand :
    instruction_index:int ->
    virtual_z:(string -> float) ->
    'instruction ->
    ('channel, 'kind) event_spec list;
      (** Turn one instruction into its channel events. The callback receives
          the current virtual-Z accumulator lookup and supplies all target
          gate phases, durations, channel kinds, and coupler handling. *)
  validate_block :
    items:('channel, 'kind) item list -> (int * string list) option;
      (** Target block legality and measurement extraction. Returns
          [Some (measure_line, qubits)] when the block contains a measurement;
          raises [Frontend.Input_error] for illegal blocks. *)
  virtual_z_targets : string list;
  validate_virtual_z_target : string -> unit;
  virtual_z_basis_phase : target:string -> accumulated_rad:float -> float;
}

val schedule :
  ?virtual_z_ops:virtual_z_op list ->
  target:('instruction, 'channel, 'kind, 'barrier) target ->
  unit ->
  ('channel, 'kind, 'barrier) schedule
(** Build the timed schedule. Raises [Frontend.Input_error] for malformed
    virtual-Z insertions, overlapping channels, or target legality violations. *)
