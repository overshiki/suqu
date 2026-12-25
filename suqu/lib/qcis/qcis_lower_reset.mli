(** Product-space QCIS v1 LRU/RST/ERST lowering to IR v1. *)

include Qcis_lowering.S

val is_reset_program : Qcis.program -> bool
(** [true] when the program contains an [LRU], [RST], or [ERST] instruction. *)
