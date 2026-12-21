(** Physical AshN JSON format.

    Syntax-only JSON parser for already-physical AshN programs.  The document
    has the shape [[
      {"version": 1, "operations": [
        {"op": "Ashn.B", "qubits": ["Q0", "Q1"]},
        {"op": "Ashn.AshN", "qubits": ["Q0", "Q1"],
         "omega1_over_2pi_ghz": 0.01, "omega2_over_2pi_ghz": 0.0,
         "detuning_over_2pi_ghz": 0.0, "duration_ns": 30.0},
        {"op": "Ashn.PiHalf", "qubits": ["Q0"], "phase_rad": 0.0},
        {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
        {"op": "Ashn.Measure", "qubits": ["Q0", "Q1"]}
      ]}
    ]]
    Parameter fields for [Ashn.AshN] may be given as top-level fields or inside
    a nested ["parameters"] object.  Unknown fields and malformed values are
    rejected with an indexed path ([operations[2].qubits]).  This format is
    AshN-owned and is never accepted by the QCIS target. *)

val parse_string : string -> Compilation.program
val parse_file : string -> Compilation.program
