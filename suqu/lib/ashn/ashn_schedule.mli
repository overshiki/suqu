(** Timed AshN pulse schedule derived from AshN instructions and an
    [Ashn_calibration.table].

    Blocks run concurrently (duration = longest channel event in the block);
    channels in a block must be disjoint.  A two-qubit AshN pulse ([B] or
    [AshN]) expands into synchronized channels:
    - one [Pair] channel carrying the exchange/detuning event;
    - one [Qubit] local-drive channel for each of the two qubits, carrying
      their calibrated/local drive amplitudes ([Omega1] on q0, [Omega2] on q1)
      for the same duration.
    Thus a pair pulse conflicts with any scalar pulse, idle or other pair on
    either qubit.

    Single-qubit [PiHalf]/[Pi] pulses occupy that qubit's [Qubit] channel with
    the calibrated envelope duration.  Terminal measurement [M] is zero-time,
    must be the only instruction in its final block, and must be the final
    non-barrier instruction.

    Virtual-Z rules: rotations are accumulated per qubit at explicit
    instruction boundaries.  A virtual-Z before a single-qubit pulse shifts
    its drive phase; a non-zero accumulated virtual-Z crossing an AshN
    two-qubit pulse is rejected (naive virtual-Z is not silently moved across
    [B]/[AshN] pulses; physical phase pulses must be scheduled instead).
    Virtual-Z after the last pair pulse and before readout is recorded in the
    terminal measurement basis. *)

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
(** [index] is the instruction index in [Ashn.program.instructions];
    [drive_phase_rad] is the effective phase (base plus virtual-Z). *)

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

val channel_name : channel -> string
val single_envelope_duration_ns :
  Ashn_calibration.table -> qubit:string -> Ashn.single_qubit_gate -> float
val pair_controls :
  Ashn_calibration.table ->
  qubit_pair:string * string ->
  Ashn.instruction ->
  Ashn.controls
(** Resolve the calibrated pulse controls for a [B]/[AshN] instruction;
    raises [Frontend.Input_error] when the pair is unknown or an AshN pulse
    has neither explicit controls nor a calibrated default. *)

val schedule :
  ?virtual_z_ops:virtual_z_op list ->
  Ashn.program ->
  Ashn_calibration.table ->
  t
(** Build the timed schedule, raising [Frontend.Input_error] with source line
    context for unknown qubits/pairs, malformed calibration controls,
    overlapping channels, invalid terminal measurement placement, or
    unsupported virtual-Z crossing of a two-qubit AshN pulse. *)

val virtual_z_of : t -> string -> float
val events_on : t -> channel -> event list
