(** Compile the supported QCIS v1 subset into an IR v1 program.

    The shared front half (sample_dt validation, automatic [Qcis_synth]
    expansion, virtual-Z index remap and calibrated coupler residual Z merge)
    runs once, then the dispatcher selects one lowering behind
    [Qcis_lowering.S]: reset programs go to [Qcis_lower_reset], single-mode
    programs without CZ to [Qcis_lower_single], everything else to
    [Qcis_lower_multi]. *)

val evolution_label : string
(** Result label under which the final evolution (or zero-duration state) is
    stored. *)

val measurement_label : qubit:string -> int -> string
(** Result label storing the terminal projector expectation for computational
    level [0] or [1] of [qubit]. *)

val synthesize_model :
  Calibration.Table.t -> Qcis.program -> Hamiltonian.t
(** Calibration-only transmon model for the single qubit named by [program],
    matching the calibrated [f01_ghz] and [anharmonicity_ghz] to leading
    transmon order with three levels and zero offset charge. Re-exported from
    [Qcis_lower_single.synthesize_model]. *)

val residual_virtual_z_ops :
  Calibration.Table.t -> Qcis.program -> Pulse_schedule.virtual_z_op list
(** Virtual-Z operations for calibrated coupler residual local Z phases,
    inserted at [instruction_index + 1] after each [CZ] using that coupler.
    Preserves [coupler.qubits] order and omits zero phases. *)

val compile :
  ?frame:Calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
  Hamiltonian.t ->
  Calibration.Table.t ->
  Qcis.program ->
  Ir.program
(** [compile ?frame ?sample_dt ?virtual_z_ops model calibration program]
    validates and schedules [program] and emits one IR v1 program.
    [frame] overrides [calibration.frame] (default rotating). [sample_dt] is the
    maximum physical sample spacing in nanoseconds; by default rotating programs
    use 0.05 ns (with at least 20 samples per pulse) and lab programs also
    respect 20 samples per carrier period. Calibrated coupler residual Z
    phases ([Calibration.coupler.qubit_phases_rad]) are inserted as virtual-Z
    after each CZ and merged with [virtual_z_ops] (for example those emitted by
    [Qcis_synth.of_compilation_program]). Empty or barrier-only programs emit
    an empty identity IR program. *)

val compile_from_calibration :
  ?frame:Calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
  Calibration.Table.t ->
  Qcis.program ->
  Ir.program
(** Convenience entry point for [suquc --qcis] without a positional circuit
    file: selects the lowering once, synthesizes its model from the
    calibration table, and compiles through [compile]. *)
