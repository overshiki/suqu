(* Shared strict JSON schema parsing helpers.  Target modules choose one of
   the two wording facades below so field paths and error text stay specific
   to their format while duplicate-key, unknown-field, missing-field and
   numeric validation stay in one place. *)

let input_error = Frontend.input_error

let json_value json =
  try Yojson.Safe.to_string json with Yojson.Json_error _ -> "non-finite number"

let lookup fields key = List.assoc_opt key fields

let field_path path key = if path = "" then key else path ^ "." ^ key

type wording = Calibration_wording | Program_wording

let program_error path fmt =
  Printf.ksprintf
    (fun message -> input_error "%s: %s" path message)
    fmt

let object_fields ~wording ~path json =
  match json with
  | `Assoc fields ->
      let seen = Hashtbl.create (List.length fields) in
      List.iter
        (fun (key, _) ->
          if Hashtbl.mem seen key then (
            match wording with
            | Calibration_wording ->
                input_error "calibration field %S appears more than once"
                  (field_path path key)
            | Program_wording ->
                program_error path "duplicate field %S" key);
          Hashtbl.add seen key ())
        fields;
      fields
  | _ -> (
      match wording with
      | Calibration_wording ->
          input_error "calibration field %S must be an object (got %s)" path
            (json_value json)
      | Program_wording -> program_error path "expected a JSON object")

let reject_unknown_fields ~wording ~path fields allowed =
  List.iter
    (fun (key, _) ->
      if not (List.mem key allowed) then
        match wording with
        | Calibration_wording ->
            input_error "unknown calibration field %S" (field_path path key)
        | Program_wording ->
            program_error path "unknown field %S (allowed: %s)" key
              (String.concat ", " allowed))
    fields

let required_field ~wording fields path key =
  match lookup fields key with
  | Some value -> value
  | None -> (
      match wording with
      | Calibration_wording ->
          input_error "missing required calibration field %S"
            (field_path path key)
      | Program_wording ->
          program_error (field_path path key) "missing required field %S" key)

let parse_float ~wording ~path json =
  match wording with
  | Calibration_wording ->
      let value =
        match json with
        | `Float value -> value
        | `Int value -> float_of_int value
        | `Intlit value -> (
            match float_of_string_opt value with
            | Some value -> value
            | None ->
                input_error "calibration field %S must be finite (got %s)" path
                  (json_value json))
        | _ ->
            input_error "calibration field %S must be a number (got %s)" path
              (json_value json)
      in
      if not (Float.is_finite value) then
        input_error "calibration field %S must be finite (got %s)" path
          (json_value json);
      value
  | Program_wording -> (
      match json with
      | `Float value when Float.is_finite value -> value
      | `Int value -> float_of_int value
      | `Intlit text -> (
          match Float.of_string_opt text with
          | Some value when Float.is_finite value -> value
          | _ ->
              program_error path "expected a finite number, got %S" text)
      | _ -> program_error path "expected a finite number")

let parse_positive_float ~wording ~path json =
  let value = parse_float ~wording ~path json in
  if value <= 0.0 then (
    match wording with
    | Calibration_wording ->
        input_error "calibration field %S must be positive (got %s)" path
          (json_value json)
    | Program_wording ->
        program_error path "must be positive (got %g)" value);
  value

let parse_int ~wording ~path json =
  match json with
  | `Int value -> value
  | `Intlit value -> (
      match int_of_string_opt value with
      | Some value -> value
      | None -> (
          match wording with
          | Calibration_wording ->
              input_error "calibration field %S must be an integer (got %s)"
                path (json_value json)
          | Program_wording ->
              program_error path "expected an integer, got %S" value))
  | `Float value
    when Float.is_finite value && Float.equal value (Float.trunc value)
         && value >= float_of_int min_int && value <= float_of_int max_int ->
      int_of_float value
  | _ -> (
      match wording with
      | Calibration_wording ->
          input_error "calibration field %S must be an integer (got %s)" path
            (json_value json)
      | Program_wording -> program_error path "expected an integer")

let parse_nonnegative_int ~wording ~path json =
  let value = parse_int ~wording ~path json in
  if value < 0 then (
    match wording with
    | Calibration_wording ->
        input_error "calibration field %S must be non-negative (got %s)" path
          (json_value json)
    | Program_wording ->
        program_error path "must be non-negative (got %d)" value);
  value

let parse_string ~wording ~path json =
  match json with
  | `String value -> value
  | _ -> (
      match wording with
      | Calibration_wording ->
          input_error "calibration field %S must be a string (got %s)" path
            (json_value json)
      | Program_wording -> program_error path "expected a string")

let parse_string_list ~wording ~path json =
  match json with
  | `List items ->
      List.mapi
        (fun index item ->
          match item with
          | `String text when text <> "" -> text
          | _ -> (
              match wording with
              | Calibration_wording ->
                  input_error
                    "calibration field %s[%d] must be a non-empty string (got %s)"
                    path index (json_value item)
              | Program_wording ->
                  program_error
                    (Printf.sprintf "%s[%d]" path index)
                    "expected a non-empty string"))
        items
  | _ -> (
      match wording with
      | Calibration_wording ->
          input_error
            "calibration field %S must be an array of strings (got %s)" path
            (json_value json)
      | Program_wording ->
          program_error path "expected an array of strings")

module type S = sig
  val json_value : Yojson.Safe.t -> string
  val lookup : (string * Yojson.Safe.t) list -> string -> Yojson.Safe.t option
  val field_path : string -> string -> string

  val object_fields :
    path:string -> Yojson.Safe.t -> (string * Yojson.Safe.t) list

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
end

module Make (W : sig
  val wording : wording
end) : S = struct
  let json_value = json_value
  let lookup = lookup
  let field_path = field_path

  let object_fields ~path json = object_fields ~wording:W.wording ~path json

  let reject_unknown_fields ~path fields allowed =
    reject_unknown_fields ~wording:W.wording ~path fields allowed

  let required_field fields path key =
    required_field ~wording:W.wording fields path key

  let parse_float ~path json = parse_float ~wording:W.wording ~path json

  let parse_positive_float ~path json =
    parse_positive_float ~wording:W.wording ~path json

  let parse_int ~path json = parse_int ~wording:W.wording ~path json

  let parse_nonnegative_int ~path json =
    parse_nonnegative_int ~wording:W.wording ~path json

  let parse_string ~path json = parse_string ~wording:W.wording ~path json

  let parse_string_list ~path json =
    parse_string_list ~wording:W.wording ~path json
end

module Calibration = Make (struct
  let wording = Calibration_wording
end)

module Program = Make (struct
  let wording = Program_wording
end)
