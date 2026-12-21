(** AshN physical-program lowering to IR v1.

    A fully physical [Ashn.program] is scheduled with {!Ashn_schedule} and
    lowered to one IR-v1 evolution over the calibrated effective pair model

      H_rot = g(XX+YY)/2 + Delta(ZI+IZ)/2 + Omega1 XI/2 + Omega2 IX/2
              + local phase-controlled single-qubit drives

    with the pair exchange/detuning active during synchronized two-qubit pulse
    windows and local calibrated envelopes active during single-qubit windows.
    The lab path uses the same model in the lab frame with the resonant carrier
    expansion, matching the P106 effective-model conventions.  Terminal
    measurement projectors are emitted as literal matrices, and no IR schema
    or engine changes are required. *)

val evolution_label : string
(** Label of the stored evolution result (["ashn_evolution"]). *)

val measurement_label : qubit:string -> bit:int -> string
(** Label for a single measured qubit outcome bit. *)

val measurement_outcome_label : qubits:string list -> bits:string -> string
(** Label for a multi-qubit measurement outcome bit string, ordered as the
    terminal [M] instruction's qubit list. *)

val compile :
  ?frame:Ashn_calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Ashn_schedule.virtual_z_op list ->
  Ashn_calibration.table ->
  Ashn.program ->
  Ir.program
(** Lower a typed physical AshN program.  The calibration selects the single
    effective pair, exchange coupling, resonance and drive envelopes.  The
    optional [frame] overrides the calibration frame.  Raises
    [Frontend.Input_error] for invalid calibration/frame/sample settings or
    unsupported multi-pair programs. *)

val compile_compilation_program :
  ?frame:Ashn_calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Ashn_schedule.virtual_z_op list ->
  Ashn_calibration.table ->
  Compilation.program ->
  Ir.program
(** Validate that a mixed compilation result is completely physical AshN,
    raise {!Compilation.Incomplete_compilation} otherwise, then lower it. *)
