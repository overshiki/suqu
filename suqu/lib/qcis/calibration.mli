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
      ["pi_half"], plus optional reset/LRU calibration:
      ["resonator"] (object with ["levels"] at least 2, positive
      ["frequency_ghz"], positive ["kappa_per_ns"] giving the collapse
      [L = sqrt(kappa_per_ns) * b] with time in ns, and so ringdown
      [T_ringdown = 1/kappa_per_ns], and positive base ["coupling_ghz"] in
      cycles GHz), optional ["lru"] sideband descriptor, and optional ["rst"]
      object with ordered sideband descriptors ["f_lru"] and ["e_rst"];
    - ["couplers"] (optional object keyed by [Gnnnn]): each value has
      ["qubits"] (two known, distinct qubit names), ["target_mode"]
      (non-negative integer), a real ["flux"] envelope whose ["peak_amp"] is
      an Ej modulation amplitude in GHz, and optional ["qubit_phases_rad"]
      (two finite numbers, default [[0, 0]], ordered like ["qubits"]) giving
      residual local Z rotations emitted as virtual-Z after each using CZ;
    - ["readout"] (optional object): optional ["line"] ([Rnn]),
      ["qubits"] (known qubit names), ["duration_ns"] and ["frequency_ghz"].

    An envelope object has required ["shape"] (gaussian, cosine, square,
    triangle, or erf_flat_top with positive ["rise_ns"] satisfying
    [2*rise_ns < duration_ns]; flux envelopes also accept ["table"] and
    ["slepian"]), ["duration_ns"] (positive finite), ["peak_amp"] (positive
    finite), and optional ["sigma"] (positive finite, default duration/4) and
    ["drag_coeff"] (finite, default 0; must be 0 for flux envelopes; table and
    slepian are flux-only). The envelope representation and its parser live in
    [Calibration_common.Envelope]; this module defines the QCIS-specific table
    schema and validation on top.

    A sideband descriptor provides ["frequency_ghz"] (positive dressed
    sideband frequency in cycles GHz), ["effective_coupling_ghz"] (positive
    calibrated effective coupling in cycles GHz), ["duration_ns"] (positive
    total window including padding), ["padding_ns"] (non-negative per side
    with [2*padding_ns < duration_ns]), and ["shape"]: either
    ["erf_flat_top"] with required positive ["rise_ns"] satisfying
    [2*rise_ns < duration_ns - 2*padding_ns], or ["table"] with required
    ["points"] validated with Waveform table semantics over the active window
    [0, duration_ns - 2*padding_ns]. Other fields are rejected. All reset/LRU
    values are user inputs; no chip constants are assumed.

    Validation rejects unknown fields, duplicate JSON keys, malformed names,
    unknown qubit references, duplicate mode assignments, mode indices outside
    [num_modes] when supplied, and non-positive/non-finite/out-of-range values,
    with an [Input_error] naming the bad field and value. *)

type frame = Rotating | Lab

val frame_of_string : string -> frame
val frame_to_string : frame -> string

type resonator = {
  levels : int;
  frequency_ghz : float;
  kappa_per_ns : float;
  coupling_ghz : float;
}

module Sideband : sig
  type shape =
    | Erf_flat_top of { rise_ns : float }
    | Table of (float * float) array

  type t = {
    frequency_ghz : float;
    effective_coupling_ghz : float;
    duration_ns : float;
    padding_ns : float;
    shape : shape;
  }

  val active_duration_ns : t -> float
  (** [duration_ns - 2 * padding_ns], validated positive. *)

  val to_waveform : t -> Waveform.Envelope.t
  (** Unit-peak baseband envelope over the active window; table points use
      active-window time coordinates. *)

  val of_json : path:string -> Yojson.Safe.t -> t
  (** Strict parser for one sideband pulse descriptor. *)
end

type rst = {
  f_lru : Sideband.t;
  e_rst : Sideband.t;
}

type flux_modulation = {
  ec_ghz : float;
  ej0_ghz : float;
  flux_bias_phi0 : float;
  modulation_amplitude_phi0 : float;
}
(** Optional alternative full flux-modulated transmon-resonator model inputs:
    positive charging energy [ec_ghz], positive zero-flux Josephson energy
    [ej0_ghz], finite static reduced flux bias [flux_bias_phi0] in units of
    [Phi_0], and positive peak modulation amplitude [modulation_amplitude_phi0]
    in units of [Phi_0].  When absent, reset instructions use the default effective RWA
    model unchanged. *)

type qubit = {
  name : string;
  mode : int;
  f01_ghz : float;
  anharmonicity_ghz : float;
  pi : Calibration_common.Envelope.t;
  pi_half : Calibration_common.Envelope.t;
  resonator : resonator option;
  lru : Sideband.t option;
  rst : rst option;
  flux_modulation : flux_modulation option;
}

type coupler = {
  name : string;
  qubits : string * string;
  target_mode : int;
  flux : Calibration_common.Envelope.t;
  qubit_phases_rad : float * float;
}

type readout = {
  line : string option;
  qubits : string list;
  duration_ns : float option;
  frequency_ghz : float option;
}

module Table : sig
  type t = {
    frame : frame;
    qubits : qubit list;
    couplers : coupler list;
    readout : readout option;
  }

  val qubit_names : t -> string list
  val find_qubit : t -> string -> qubit option
  val qubit : t -> string -> qubit
  val find_coupler : t -> string -> coupler option
  val coupler : t -> string -> coupler

  val of_json : ?num_modes:int -> Yojson.Safe.t -> t
  val of_string : ?num_modes:int -> string -> t
  val of_file : ?num_modes:int -> string -> t
end
