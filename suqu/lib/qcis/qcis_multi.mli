(** Multi-mode QCIS v1 lowering to IR v1. *)

val compile :
  ?frame:Calibration.frame ->
  ?sample_dt:float ->
  ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
  Hamiltonian.t ->
  Calibration.Table.t ->
  Qcis.program ->
  Ir.program

val synthesize_model_multi :
  Calibration.Table.t -> Qcis.program -> Hamiltonian.t

val measurement_outcome_label : qubits:string list -> bits:string -> string
