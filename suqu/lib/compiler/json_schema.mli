(** Shared strict JSON schema parsing helpers.

    Both facades validate duplicate object keys, reject unknown fields, require
    declared fields, and parse finite numbers, integers, strings and string
    arrays. They differ only in the diagnostic wording: [Calibration] speaks
    of calibration fields for target calibration tables, while [Program] uses
    path-prefixed messages for physical program JSON. *)

module type S = sig
  val json_value : Yojson.Safe.t -> string
  val lookup : (string * Yojson.Safe.t) list -> string -> Yojson.Safe.t option
  val field_path : string -> string -> string

  val object_fields :
    path:string -> Yojson.Safe.t -> (string * Yojson.Safe.t) list
  (** Require a JSON object and reject duplicate keys. *)

  val reject_unknown_fields :
    path:string -> (string * Yojson.Safe.t) list -> string list -> unit

  val required_field :
    (string * Yojson.Safe.t) list -> string -> string -> Yojson.Safe.t

  val parse_float : path:string -> Yojson.Safe.t -> float
  val parse_positive_float : path:string -> Yojson.Safe.t -> float
  val parse_int : path:string -> Yojson.Safe.t -> int
  val parse_nonnegative_int : path:string -> Yojson.Safe.t -> int
  val parse_string : path:string -> Yojson.Safe.t -> string

  val parse_string_list : path:string -> Yojson.Safe.t -> string list
  (** Require a JSON array of non-empty strings. *)
end

module Calibration : S
module Program : S
