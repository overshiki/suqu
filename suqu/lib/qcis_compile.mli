(** Compile the supported QCIS v1 subset into an IR v1 program.

    Item 94 implements single-qubit programs: calibrated [X], [Y], [X2P],
    [X2M], [Y2P], [Y2M], barriers [B], explicit idle [I] and a terminal
    measurement [M], lowered onto the existing Hamiltonian-build/eigenbasis/RWA
    dataflow operations of IR v1. [CZ] and multi-qubit content are rejected
    until item 95. *)

val evolution_label : string
(** Result label under which the final evolution (or zero-duration state) is
    stored. *)

val measurement_label : qubit:string -> int -> string
(** Result label storing the terminal projector expectation for computational
    level [0] or [1] of [qubit]. *)

val synthesize_model : Calibration.qubit -> Hamiltonian.t
(** Fallback single-mode transmon model used by the CLI when no circuit JSON is
    supplied: matches the calibrated [f01_ghz] and [anharmonicity_ghz] to
    leading transmon order with three levels and zero offset charge. *)

val compile :
  ?frame:Calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
  Hamiltonian.t ->
  Calibration.table ->
  Qcis.program ->
  Ir.program
(** [compile ?frame ?sample_dt ?virtual_z_ops model calibration program]
    validates and schedules [program] and emits one IR v1 program.
    [frame] overrides [calibration.frame] (default rotating). [sample_dt] is the
    maximum physical sample spacing in nanoseconds; by default rotating programs
    use 0.05 ns (with at least 20 samples per pulse) and lab programs also
    respect 20 samples per carrier period. Empty or barrier-only programs emit
    an empty identity IR program. *)


val compile_from_calibration :
  ?frame:Calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
  Calibration.table ->
  Qcis.program ->
  Ir.program
(** Convenience entry point for [suquc --qcis] without a positional circuit
    file: validates the single-qubit program and synthesizes the matching
    single-mode transmon model from the calibrated qubit. *)
