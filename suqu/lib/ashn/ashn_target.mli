(** AshN compilation target.

    This is the AshN directory's small adapter to the common {!Target}
    interface. It is independent of the QCIS target: its ISA, calibration and
    scheduler live in this directory, and its pass list will grow as the AshN
    compilation passes are implemented. *)

include Target.S
