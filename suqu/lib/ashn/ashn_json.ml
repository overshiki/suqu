(* Physical AshN JSON format parser.  Target-specific syntax for already
   physical AshN programs; emits a [Compilation.program] whose operations are
   physical operations tagged with the "ashn" ISA. *)

open Frontend
open Json_schema.Program

let fail path fmt =
  Printf.ksprintf (fun message -> input_error "%s: %s" path message) fmt

let parse_qubits ~path ~count fields =
  let qubits =
    parse_string_list ~path:(path ^ ".qubits")
      (required_field fields path "qubits")
  in
  if List.length qubits <> count then
    fail (path ^ ".qubits") "expected %d qubit target%s, got %d" count
      (if count = 1 then "" else "s")
      (List.length qubits);
  qubits

let parse_controls ~path fields =
  let nested =
    match List.assoc_opt "parameters" fields with
    | None -> []
    | Some json ->
        object_fields ~path:(path ^ ".parameters") json
  in
  let flat =
    List.filter
      (fun (key, _) -> key <> "parameters" && key <> "op" && key <> "qubits")
      fields
  in
  let all = nested @ flat in
  reject_unknown_fields ~path:path all
    [
      "omega1_over_2pi_ghz";
      "omega2_over_2pi_ghz";
      "detuning_over_2pi_ghz";
      "duration_ns";
    ];
  let field key =
    match List.assoc_opt key all with
    | Some value -> value
    | None -> fail (path ^ "." ^ key) "missing required field %S" key
  in
  Ashn.
    {
      omega1_over_2pi_ghz =
        parse_float ~path:(path ^ ".omega1_over_2pi_ghz")
          (field "omega1_over_2pi_ghz");
      omega2_over_2pi_ghz =
        parse_float ~path:(path ^ ".omega2_over_2pi_ghz")
          (field "omega2_over_2pi_ghz");
      detuning_over_2pi_ghz =
        parse_float ~path:(path ^ ".detuning_over_2pi_ghz")
          (field "detuning_over_2pi_ghz");
      duration_ns =
        parse_positive_float ~path:(path ^ ".duration_ns")
          (field "duration_ns");
    }

let parse_operation index = function
  | `Assoc fields ->
      let path = Printf.sprintf "operations[%d]" index in
      let op =
        match required_field fields path "op" with
        | `String name -> name
        | _ -> fail (path ^ ".op") "expected a string operation name"
      in
      let line = index + 1 in
      (match op with
      | "Ashn.B" ->
          let qubits = parse_qubits ~path ~count:2 fields in
          reject_unknown_fields ~path fields [ "op"; "qubits" ];
          Ashn.B { line; qubits = (List.nth qubits 0, List.nth qubits 1) }
      | "Ashn.AshN" ->
          let qubits = parse_qubits ~path ~count:2 fields in
          let controls = parse_controls ~path fields in
          Ashn.AshN
            {
              line;
              qubits = (List.nth qubits 0, List.nth qubits 1);
              controls = Some controls;
            }
      | "Ashn.PiHalf" | "Ashn.Pi" ->
          let qubits = parse_qubits ~path ~count:1 fields in
          let phase_rad =
            match List.assoc_opt "phase_rad" fields with
            | None -> 0.0
            | Some json ->
                parse_float ~path:(path ^ ".phase_rad") json
          in
          reject_unknown_fields ~path fields [ "op"; "qubits"; "phase_rad" ];
          Ashn.Single
            {
              line;
              gate =
                (if op = "Ashn.PiHalf" then Ashn.PiHalf else Ashn.Pi);
              qubit = List.hd qubits;
              phase_rad;
            }
      | "Ashn.Idle" ->
          let qubits = parse_qubits ~path ~count:1 fields in
          let duration_ns =
            parse_positive_float ~path:(path ^ ".duration_ns")
              (required_field fields path "duration_ns")
          in
          reject_unknown_fields ~path fields [ "op"; "qubits"; "duration_ns" ];
          Ashn.Idle { line; qubit = List.hd qubits; duration_ns }
      | "Ashn.Barrier" ->
          let targets =
            parse_string_list ~path:(path ^ ".qubits")
              (required_field fields path "qubits")
          in
          reject_unknown_fields ~path fields [ "op"; "qubits" ];
          Ashn.Barrier { line; targets }
      | "Ashn.Measure" ->
          let qubits = parse_string_list ~path:(path ^ ".qubits")
              (required_field fields path "qubits")
          in
          reject_unknown_fields ~path fields [ "op"; "qubits" ];
          Ashn.Measure { line; qubits }
      | other ->
          fail (path ^ ".op")
            "unknown AshN physical operation %S (expected Ashn.B, Ashn.AshN, Ashn.PiHalf, Ashn.Pi, Ashn.Idle, Ashn.Barrier, or Ashn.Measure)"
            other)
  | _ -> fail (Printf.sprintf "operations[%d]" index) "expected an object"

let parse_json json =
  let fields = object_fields ~path:"$" json in
  reject_unknown_fields ~path:"$" fields [ "version"; "operations" ];
  (match List.assoc_opt "version" fields with
  | None | Some (`Int 1) -> ()
  | Some (`Int other) -> fail "$.version" "unsupported AshN JSON version %d" other
  | Some _ -> fail "$.version" "version must be the integer 1");
  let operations =
    match required_field fields "$" "operations" with
    | `List items -> List.mapi parse_operation items
    | _ -> fail "$.operations" "expected an array"
  in
  Ashn.make_program operations |> Ashn.to_compilation_program

let parse_string source =
  let json =
    try Yojson.Safe.from_string source
    with Yojson.Json_error message ->
      fail "$" "invalid JSON: %s" message
  in
  parse_json json

let parse_file path =
  let text =
    try
      let channel = open_in_bin path in
      Fun.protect
        ~finally:(fun () -> close_in_noerr channel)
        (fun () -> really_input_string channel (in_channel_length channel))
    with Sys_error message -> fail path "%s" message
  in
  parse_string text
