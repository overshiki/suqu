(** Shared calibration primitives used by target-specific calibration schemas.

    This module owns the common waveform envelope representation, conversion
    to [Waveform.Envelope.t], and strict JSON validation helpers. It contains
    no instruction-set names, gate vocabulary, or target-specific table
    fields; targets such as QCIS and AshN define their own table schemas and
    validators on top of these primitives. *)

module Envelope : sig
  type t = {
    shape : Waveform.Shape.t;
    duration_ns : float;
    peak_amp : float;
    sigma_ns : float option;
    drag_coeff : float;
  }

  val of_json : path:string -> flux:bool -> Yojson.Safe.t -> t
  (** Parse the shared envelope schema ([shape], [duration_ns], [peak_amp],
      optional [sigma], optional [drag_coeff]), with the shared strict
      validation errors. When [flux] is true, a non-zero [drag_coeff] is
      rejected. *)

  val validate : path:string -> flux:bool -> t -> unit
  (** Re-check all envelope invariants on an already-built value, including
      shape-specific table and Slepian constraints. *)

  val to_waveform : anharmonicity_ghz:float -> t -> Waveform.Envelope.t
  (** Convert a calibrated envelope to the waveform sampler's representation,
      using the qubit anharmonicity as the DRAG denominator. *)
end

val json_value : Yojson.Safe.t -> string

val object_fields :
  path:string -> Yojson.Safe.t -> (string * Yojson.Safe.t) list
(** Require a JSON object and reject duplicate keys. *)

val reject_unknown_fields :
  path:string -> (string * Yojson.Safe.t) list -> string list -> unit

val lookup :
  (string * Yojson.Safe.t) list -> string -> Yojson.Safe.t option

val field_path : string -> string -> string

val required_field :
  (string * Yojson.Safe.t) list -> string -> string -> Yojson.Safe.t

val parse_float : path:string -> Yojson.Safe.t -> float
val parse_positive_float : path:string -> Yojson.Safe.t -> float
val parse_int : path:string -> Yojson.Safe.t -> int
val parse_nonnegative_int : path:string -> Yojson.Safe.t -> int
val parse_string : path:string -> Yojson.Safe.t -> string
