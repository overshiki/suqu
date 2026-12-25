(** Shared QCIS lowering helpers and the common lowering signature.

    Each lowering (single-mode, multi-mode, reset product space) is a module
    implementing [S]; [Qcis_compile] owns the shared front half and picks one.

    Helpers cover sampling checks, pulse grids, drive quadrature/carrier
    transforms, measurement outcome enumeration and base program setup. *)

module type S = sig
  val compile :
    ?frame:Calibration.frame ->
    ?sample_dt:float ->
    ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
    Hamiltonian.t ->
    Calibration.Table.t ->
    Qcis.program ->
    Ir.program

  val synthesize_model :
    Calibration.Table.t -> Qcis.program -> Hamiltonian.t
end

val evolution_label : string
(** Result label under which every lowering stores the final evolution (or
    zero-duration state). *)

val two_pi : float

val transmon_ec_ej : Calibration.qubit -> float * float
(** [(ec, ej)] in radians for a calibration-only transmon: Ec from the
    negative anharmonicity, Ej = (2*pi*f01 + Ec)^2 / (8 Ec). *)

val validate_sample_dt : float option -> unit

val envelope_for_gate : Calibration.qubit -> Qcis.Gate.t -> Calibration_common.Envelope.t

val lab_period_limit : Calibration.qubit -> float

val validate_lab_sampling :
  sample_dt:float option ->
  frame:Calibration.frame ->
  qubits:(string option * Calibration.qubit) list ->
  unit
(** Validate the 20-samples-per-carrier-period rule for lab frame sampling.
    A [None] qubit name uses the generic single-qubit message; [Some name]
    names the offending qubit as multi-mode lowering does. *)

val base_dt :
  frame:Calibration.frame ->
  qubits:Calibration.qubit list ->
  float
(** Default maximum sample spacing before the per-pulse 20-sample cap. *)

val block_dt :
  sample_dt:float option ->
  frame:Calibration.frame ->
  qubits:Calibration.qubit list ->
  has_gate:bool ->
  duration_ns:float ->
  float

val grid_intervals : dt:float -> duration_ns:float -> int
(** [max 1 (ceil (duration_ns / dt))], with the shared 1e-12 rounding guard. *)

val waveform_samples :
  anharmonicity_ghz:float -> Calibration_common.Envelope.t -> float array -> Ir.scalar array

val rotating_quadratures :
  cos_phase:float -> sin_phase:float -> Ir.scalar -> float * float
(** Map a complex envelope sample and drive phase to the rotating-frame
    [(x, y)] quadratures (0.5*I, -0.5*Q). *)

val lab_drive_value :
  omega:float -> time:float -> phase:float -> Ir.scalar -> float
(** Carrier-modulated lab-frame drive sample at absolute time [time]. *)

val iter_measurement_outcomes : qubits:string list -> (string -> unit) -> unit
(** Enumerate all outcome bit strings (MSB-first over [qubits]). *)

val emit_single_qubit_measurements :
  Ir_emit.builder ->
  state_index:int ->
  dim:int ->
  qubit_names:string list ->
  unit

val reject_reset_lowering : Qcis.program -> unit
(** Reject [LRU]/[RST]/[ERST] in the closed-system compiler until the
    sideband Lindblad lowering is used; reports the instruction line and
    qubit. *)

val start_program : Hamiltonian.t -> Ir_emit.builder * Hamiltonian.result * int
(** [start_program model] builds the static/base Hamiltonian program, appends
    it to a fresh emission builder, and returns the builder, the Hamiltonian
    build result, and the index of the last appended op. *)
