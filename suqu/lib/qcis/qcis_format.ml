(** Syntax-only parser for the QCIS v1 line-oriented text format. *)

type operation = {
  line : int;
  name : string;
  arguments : string list;
}

type program = {
  operations : operation list;
}

(* Lexical helpers for QCIS agent tokens: Qnn qubits, Gnnnn couplers, Rnn
   readout lines.  The parser deliberately does not validate gate names or
   argument counts; that belongs to the QCIS instruction-set resolver. *)
let is_digits text =
  let length = String.length text in
  length > 0
  &&
  let rec loop index =
    if index >= length then true
    else
      match text.[index] with
      | '0' .. '9' -> loop (index + 1)
      | _ -> false
  in
  loop 0

let has_prefixed_digits prefix token =
  String.length token > String.length prefix
  && String.sub token 0 (String.length prefix) = prefix
  && is_digits
       (String.sub token (String.length prefix)
          (String.length token - String.length prefix))

let is_qubit token = has_prefixed_digits "Q" token
let is_coupler token = has_prefixed_digits "G" token
let is_readout token = has_prefixed_digits "R" token
let is_agent token = is_qubit token || is_coupler token || is_readout token

(* Whitespace tokenization for one QCIS line (spaces and tabs, empty tokens
   dropped). *)
let split_tokens text =
  String.split_on_char ' ' text
  |> List.concat_map (String.split_on_char '\t')
  |> List.filter (fun token -> token <> "")

(* Parse text into raw named operations, skipping blank lines and "#"
   comments and preserving 1-based source line numbers.  Unknown names are
   retained verbatim for the resolver to reject with context. *)
let parse text =
  let lines = String.split_on_char '\n' text in
  let operations =
    List.mapi
      (fun index line ->
        let trimmed = String.trim line in
        if trimmed = "" || trimmed.[0] = '#' then None
        else
          match split_tokens trimmed with
          | [] -> None
          | name :: arguments -> Some { line = index + 1; name; arguments })
      lines
    |> List.filter_map Fun.id
  in
  { operations }

(* Read a whole QCIS file and parse it; I/O failures raise
   [Frontend.Input_error]. *)
let parse_file path =
  let channel =
    try open_in path
    with Sys_error message -> raise (Frontend.Input_error message)
  in
  Fun.protect
    ~finally:(fun () -> close_in_noerr channel)
    (fun () ->
      let length = in_channel_length channel in
      let text = really_input_string channel length in
      parse text)
