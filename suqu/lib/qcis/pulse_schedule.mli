(** Timed pulse schedule derived from parsed QCIS instructions and a
    calibration table.

    A QCIS block (the instructions between two [B] barriers, or between the
    last [B] and the end of the program) runs concurrently. Instructions in a
    block must target disjoint channels. The block duration is the largest
    calibrated envelope duration (or explicit [I] idle duration) in the block;
    shorter channels idle the remainder of the block. [B] itself consumes no
    physical time.

    [M] is terminal: it must be the only instruction in the final block, its
    qubits must exist in the calibration table, and no instruction may follow
    it (a trailing [B] is allowed). Measurement events have zero duration and
    occur at the total schedule time.

    Virtual-Z phases are compiler bookkeeping, not a physical pulse and not an
    IR operation. The v1 QCIS parser has no RZ/XY instruction, so parsed
    programs produce zero virtual-Z on every qubit. The optional
    [virtual_z_ops] argument supplies virtual-Z rotations at explicit
    instruction positions (used by future gates and by tests): each rotation
    adds to that qubit's accumulator in program order, shifts the drive phase
    of every later gate on that qubit, and is recorded in the terminal
    measurement basis. The phase of a gate event is
    [gate_phase_rad gate +. virtual_z] at that point in the program. *)

type channel = Qubit of string | Coupler of string | Readout of string

type event_kind = Gate of Qcis.gate | Flux | Idle | Measure

type event = (channel, event_kind) Pulse_schedule_core.event
(** [index] is the instruction index in [Qcis.program.instructions]
    (barriers included). [pulse_duration_ns] is the calibrated envelope
    duration or explicit idle; [idle_after_ns] is the remainder of the block
    after this channel ends; [drive_phase_rad] is present for [Gate] (base
    phase plus virtual-Z); [virtual_z_rad] is present for qubit-channel
    events. *)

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

val channel_name : channel -> string
val gate_phase_rad : Qcis.gate -> float
(** Base drive-axis phase: X=0, Y=pi/2, X2P=0, X2M=pi, Y2P=pi/2, Y2M=-pi/2. *)

val gate_envelope_duration_ns :
  Calibration.table -> qubit:string -> Qcis.gate -> float
(** Calibrated [pi] duration for X/Y, [pi_half] duration otherwise. *)

val schedule :
  ?virtual_z_ops:virtual_z_op list -> Qcis.program -> Calibration.table -> t
(** Build the timed schedule. Raises [Frontend.Input_error] with a source line
    number for unknown calibration entries, pair-mismatched couplers,
    overlapping channels in one block, non-terminal or duplicate measurements,
    instructions after a measurement, duplicate qubits in [M], invalid idle
    durations, or malformed virtual-Z insertions. *)

val virtual_z_of : t -> string -> float
val events_on : t -> channel -> event list
