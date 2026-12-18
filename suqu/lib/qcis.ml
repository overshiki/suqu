exception Input_error = Frontend.Input_error

type gate = X | Y | X2P | X2M | Y2P | Y2M

type barrier = { line : int; targets : string list }

type instruction =
  | Gate of { line : int; gate : gate; qubit : string }
  | Cz of { line : int; coupler : string }
  | Idle of { line : int; qubit : string; duration_ns : float }
  | Measure of { line : int; qubits : string list }
  | Barrier of barrier

type block = {
  instructions : instruction list;
  barrier : barrier option;
}

type program = {
  instructions : instruction list;
  blocks : block list;
}

let gate_name = function
  | X -> "X"
  | Y -> "Y"
  | X2P -> "X2P"
  | X2M -> "X2M"
  | Y2P -> "Y2P"
  | Y2M -> "Y2M"

let error line fmt =
  Printf.ksprintf
    (fun message -> raise (Input_error (Printf.sprintf "QCIS line %d: %s" line message)))
    fmt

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
  && is_digits (String.sub token (String.length prefix) (String.length token - String.length prefix))

let is_qubit token = has_prefixed_digits "Q" token
let is_coupler token = has_prefixed_digits "G" token
let is_readout token = has_prefixed_digits "R" token
let is_agent token = is_qubit token || is_coupler token || is_readout token

let require_qubit line ~role token =
  if not (is_qubit token) then
    error line "invalid %s %S (expected a Q target followed by digits)" role token;
  token

let require_coupler line token =
  if not (is_coupler token) then
    error line "invalid coupler target %S (expected a G target followed by digits)" token;
  token

let check_unique line ~what targets =
  let seen = Hashtbl.create (List.length targets) in
  List.iter
    (fun target ->
      if Hashtbl.mem seen target then
        error line "duplicate %s target %S" what target;
      Hashtbl.add seen target ())
    targets

let split_tokens text =
  String.split_on_char ' ' text
  |> List.concat_map (String.split_on_char '\t')
  |> List.filter (fun token -> token <> "")

let parse_idle_duration line text =
  match float_of_string_opt text with
  | Some value when Float.is_finite value && value > 0.0 -> value
  | Some value when Float.is_finite value ->
      error line "idle duration %s must be positive" text
  | _ ->
      error line "idle duration %S must be a positive finite number of nanoseconds" text

let parse_gate line opcode token =
  let gate =
    match opcode with
    | "X" -> X
    | "Y" -> Y
    | "X2P" -> X2P
    | "X2M" -> X2M
    | "Y2P" -> Y2P
    | "Y2M" -> Y2M
    | _ -> assert false
  in
  let qubit = require_qubit line ~role:"qubit target" token in
  Gate { line; gate; qubit }

let parse_instruction line tokens =
  match tokens with
  | [] -> assert false
  | opcode :: arguments -> (
      match opcode with
      | "X" | "Y" | "X2P" | "X2M" | "Y2P" | "Y2M" -> (
          match arguments with
          | [ token ] -> parse_gate line opcode token
          | _ ->
              error line "instruction %S takes exactly one Q target" opcode)
      | "CZ" -> (
          match arguments with
          | [ token ] -> Cz { line; coupler = require_coupler line token }
          | _ -> error line "instruction \"CZ\" takes exactly one G coupler target")
      | "I" -> (
          match arguments with
          | [ token; duration ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let value = parse_idle_duration line duration in
              Idle { line; qubit; duration_ns = value }
          | _ ->
              error line "instruction %S takes a Q target and a duration in ns" opcode)
      | "M" -> (
          match arguments with
          | [] -> error line "measurement M requires at least one Q target"
          | _ ->
              let qubits =
                List.map (require_qubit line ~role:"qubit target") arguments
              in
              check_unique line ~what:"measurement" qubits;
              Measure { line; qubits })
      | "B" -> (
          match arguments with
          | [] -> error line "barrier B requires at least one target"
          | _ ->
              List.iter
                (fun target ->
                  if not (is_agent target) then
                    error line "invalid barrier target %S (expected Q, G, or R target)" target)
                arguments;
              check_unique line ~what:"barrier" arguments;
              Barrier { line; targets = arguments })
      | "RZ" | "XY" ->
          error line "unsupported QCIS instruction %S" opcode
      | other ->
          error line "unsupported QCIS instruction %S" other)

let parse text =
  let lines = String.split_on_char '\n' text in
  let tokens =
    List.mapi
      (fun index line ->
        let trimmed = String.trim line in
        if trimmed = "" || trimmed.[0] = '#' then None
        else Some (index + 1, split_tokens trimmed))
      lines
    |> List.filter_map Fun.id
  in
  let instructions =
    List.map (fun (line, tokens) -> parse_instruction line tokens) tokens
  in
  let seen_measure = ref false in
  List.iter
    (fun instruction ->
      match instruction with
      | Measure { line; _ } ->
          if !seen_measure then
            error line "only one terminal measurement M is allowed";
          seen_measure := true
      | Barrier _ -> ()
      | Gate { line; _ } | Cz { line; _ } | Idle { line; _ } ->
          if !seen_measure then
            error line "instruction after terminal measurement M")
    instructions;
  let blocks = ref [] in
  let current = ref [] in
  List.iter
    (fun instruction ->
      match instruction with
      | Barrier barrier ->
          blocks := { instructions = List.rev !current; barrier = Some barrier } :: !blocks;
          current := []
      | other -> current := other :: !current)
    instructions;
  if !current <> [] then
    blocks := { instructions = List.rev !current; barrier = None } :: !blocks;
  { instructions; blocks = List.rev !blocks }

let parse_file path =
  let channel =
    try open_in path with Sys_error message -> raise (Input_error message)
  in
  Fun.protect
    ~finally:(fun () -> close_in_noerr channel)
    (fun () ->
      let length = in_channel_length channel in
      let text = really_input_string channel length in
      parse text)
