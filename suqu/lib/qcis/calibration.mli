(** QCIS calibration table.

    QCIS instructions name qubits ([Qnn]) and couplers ([Gnnnn]) but carry no
    pulse parameters. A calibration JSON supplies the physical pulse envelopes
    and mode assignment for each named object. It is mandatory for
    [suquc --qcis].

    The root object accepts:

    - ["frame"] (optional): ["rotating"] (default) or ["lab"];
    - ["qubits"] (required, non-empty object keyed by [Qnn]): each value has
      ["mode"] (non-negative integer), ["f01_ghz"] (positive),
      ["anharmonicity_ghz"] (finite), and envelope objects ["pi"] and
      ["pi_half"];
    - ["couplers"] (optional object keyed by [Gnnnn]): each value has
      ["qubits"] (two known, distinct qubit names), ["target_mode"]
      (non-negative integer), and a real ["flux"] envelope whose
      ["peak_amp"] is an Ej modulation amplitude in GHz;
    - ["readout"] (optional object): optional ["line"] ([Rnn]),
      ["qubits"] (known qubit names), ["duration_ns"] and ["frequency_ghz"].

    An envelope object has required ["shape"] (gaussian, cosine, square or
    triangle), ["duration_ns"] (positive finite), ["peak_amp"] (positive
    finite), and optional ["sigma"] (positive finite, default duration/4) and
    ["drag_coeff"] (finite, default 0; must be 0 for flux envelopes). The
    envelope representation and its parser live in [Calibration_common]; this
    module defines the QCIS-specific table schema and validation on top.

    Validation rejects unknown fields, duplicate JSON keys, malformed names,
    unknown qubit references, duplicate mode assignments, mode indices outside
    [num_modes] when supplied, and non-positive/non-finite values, with an
    [Input_error] naming the bad field and value. *)

type frame = Rotating | Lab

val frame_of_string : string -> frame
val frame_to_string : frame -> string

type envelope = Calibration_common.envelope = {
  shape : Waveform.shape;
  duration_ns : float;
  peak_amp : float;
  sigma_ns : float option;
  drag_coeff : float;
}

val envelope_to_waveform : anharmonicity_ghz:float -> envelope -> Waveform.envelope
(** Convert a calibrated envelope to the waveform sampler's representation,
    using the qubit anharmonicity as the DRAG denominator. *)

type qubit = {
  name : string;
  mode : int;
  f01_ghz : float;
  anharmonicity_ghz : float;
  pi : envelope;
  pi_half : envelope;
}

type coupler = {
  name : string;
  qubits : string * string;
  target_mode : int;
  flux : envelope;
}

type readout = {
  line : string option;
  qubits : string list;
  duration_ns : float option;
  frequency_ghz : float option;
}

type table = {
  frame : frame;
  qubits : qubit list;
  couplers : coupler list;
  readout : readout option;
}

val qubit_names : table -> string list
val find_qubit : table -> string -> qubit option
val qubit : table -> string -> qubit
val find_coupler : table -> string -> coupler option
val coupler : table -> string -> coupler

val of_json : ?num_modes:int -> Yojson.Safe.t -> table
val of_string : ?num_modes:int -> string -> table
val of_file : ?num_modes:int -> string -> table
