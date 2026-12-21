(** QCIS compilation target.

    This is the QCIS directory's small adapter to the common {!Target}
    interface. It owns QCIS format adaptation, instruction-set resolution via
    {!Qcis}, and the {!Qcis_synth} compilation pass. *)

include Target.S

val named_program_of_qcis_format : Qcis_format.program -> Target.named_program
(** Adapt the syntax-only QCIS AST to the generic named-operation program. *)

val qcis_format_of_named_program : Target.named_program -> Qcis_format.program
(** Adapt a generic named-operation program to the QCIS syntax AST. Missing
    locations use line 1. *)
