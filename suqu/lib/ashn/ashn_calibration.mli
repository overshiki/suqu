(** Strict AshN physical calibration table (P107).

    This schema is owned by the AshN target and is deliberately separate
    from the QCIS calibration schema in [Calibration]: it uses AshN-specific
    fields ([frequency_ghz], [pairs], [exchange_over_2pi_ghz], [b], [ashn])
    and rejects unknown or misspelled fields instead of sharing QCIS keys.

    JSON shape:
    {
      "frame": "rotating" | "lab",          (* optional, default rotating *)
      "levels": [2, 2],                     (* optional, only 2x2 supported *)
      "qubits": {
        "Q0": {
          "mode": 0,                        (* non-negative unique mode *)
          "frequency_ghz": 4.0,             (* cyclic f01 in GHz, > 0 *)
          "pi_half": <envelope>,            (* calibrated pi/2 pulse *)
          "pi": <envelope>                  (* calibrated pi pulse *)
        }
      },
      "pairs": {
        "P01": {
          "qubits": ["Q0", "Q1"],           (* ordered q0 left, q1 right *)
          "resonance_ghz": 4.0,             (* common resonance, cyclic GHz *)
          "exchange_over_2pi_ghz": 0.00625, (* g/(2*pi), cyclic GHz *)
          "b": {                            (* calibrated B point controls *)
            "omega1_over_2pi_ghz": ...,
            "omega2_over_2pi_ghz": ...,
            "detuning_over_2pi_ghz": ...,
            "duration_ns": ...
          },
          "ashn": { ... }                   (* optional default AshN controls *)
        }
      }
    }

    Envelopes reuse the shared [Calibration_common.Envelope.t] schema
    (shape, duration_ns, peak_amp, sigma), but DRAG is rejected for AshN
    single-qubit pulses: the effective model is a two-level computational
    subspace and has no anharmonicity/leakage channel.  Amplitude
    [peak_amp] is the calibrated cyclic drive amplitude Omega/(2*pi) in
    GHz; conversion to the angular model uses
    [Ashn_model.angular_from_cyclic_ghz].

    Pair rules:
    - pair targets are ordered and must reference configured qubits;
    - both qubit frequencies must match the pair resonance frequency within
      [resonance_tolerance_ghz] (unequal-frequency pairs are rejected);
    - B controls must satisfy [Ashn_model.validate_b_point] for the pair's
      exchange coupling;
    - [levels] must be exactly [2,2] (unsupported truncations are rejected).
*)

type frame = Rotating | Lab

type qubit = {
  name : string;
  mode : int;
  frequency_ghz : float;
  pi_half : Calibration_common.Envelope.t;
  pi : Calibration_common.Envelope.t;
}

type pulse_controls = {
  omega1_over_2pi_ghz : float;
  omega2_over_2pi_ghz : float;
  detuning_over_2pi_ghz : float;
  duration_ns : float;
}

type pair = {
  name : string;
  qubits : string * string;
  resonance_ghz : float;
  exchange_over_2pi_ghz : float;
  b : pulse_controls;
  ashn : pulse_controls option;
}

type table = {
  frame : frame;
  levels : int * int;
  qubits : (string * qubit) list;
  pairs : (string * pair) list;
}

val resonance_tolerance_ghz : float
(** Absolute tolerance for qubit/qubit and qubit/pair resonance matching,
    1e-6 GHz. *)

val frame_of_string : string -> frame
val frame_to_string : frame -> string

val of_json : ?num_modes:int -> Yojson.Safe.t -> table
val of_string : ?num_modes:int -> string -> table
val of_file : ?num_modes:int -> string -> table
(** Parse and strictly validate an AshN calibration table.  All failures raise
    [Frontend.Input_error] with a path-qualified field name. *)

val qubit_names : table -> string list
val pair_names : table -> string list
val find_qubit : table -> string -> qubit option
val qubit : table -> string -> qubit
val find_pair : table -> string * string -> pair option
val pair : table -> string * string -> pair
val find_pair_by_name : table -> string -> pair option
val pair_by_name : table -> string -> pair
(** Ordered-pair lookup: [pair table ("Q0","Q1")] only matches a calibration
    pair configured in that tensor order. *)

val controls_of_pulse : pulse_controls -> Ashn.controls
(** Embed a calibration pulse-control record in the ISA record. *)

val model_controls : pair -> Ashn.controls -> Ashn_model.controls
(** Convert cyclic AshN controls plus the pair's exchange coupling into the
    angular [Ashn_model.controls] record used for model validation/preview. *)
