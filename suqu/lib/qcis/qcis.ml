(** QCIS v1 instruction set and resolver.

    This module owns the QCIS ISA semantics: legal native gates (X, Y, X2P,
    X2M, Y2P, Y2M), CZ on G couplers, idle, barrier and terminal measurement;
    target naming rules; phase conventions; and conversion to/from the
    format-neutral [Compilation] mixed-circuit representation.  Syntax lives
    in [Qcis_format] and calibration/scheduling live in their own modules. *)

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

let gate_of_string = function
  | "X" -> Some X
  | "Y" -> Some Y
  | "X2P" -> Some X2P
  | "X2M" -> Some X2M
  | "Y2P" -> Some Y2P
  | "Y2M" -> Some Y2M
  | _ -> None

let gate_phase_rad = function
  | X | X2P -> 0.0
  | Y | Y2P -> Float.pi /. 2.0
  | X2M -> Float.pi
  | Y2M -> -.Float.pi /. 2.0

(* Effective drive phase = intrinsic gate phase + accumulated virtual-Z.
   The measurement basis phase cancels the accumulated virtual-Z at readout. *)
let drive_phase_rad gate ~virtual_z_rad =
  if not (Float.is_finite virtual_z_rad) then
    invalid_arg "drive_phase_rad: virtual_z_rad must be finite";
  gate_phase_rad gate +. virtual_z_rad

let measurement_basis_rad ~virtual_z_rad =
  if not (Float.is_finite virtual_z_rad) then
    invalid_arg "measurement_basis_rad: virtual_z_rad must be finite";
  virtual_z_rad

let error line fmt =
  Printf.ksprintf
    (fun message -> raise (Input_error (Printf.sprintf "QCIS line %d: %s" line message)))
    fmt

let is_qubit = Qcis_format.is_qubit
let is_coupler = Qcis_format.is_coupler
let is_readout = Qcis_format.is_readout
let is_agent = Qcis_format.is_agent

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

let parse_idle_duration line text =
  match float_of_string_opt text with
  | Some value when Float.is_finite value && value > 0.0 -> value
  | Some value when Float.is_finite value ->
      error line "idle duration %s must be positive" text
  | _ ->
      error line "idle duration %S must be a positive finite number of nanoseconds" text

(* Turn one raw named operation into a typed instruction, validating arity,
   target token shape, and duration.  Unsupported QCIS mnemonics are explicit
   errors, not silently unknown operations. *)
let resolve_instruction (operation : Qcis_format.operation) =
  let line = operation.line in
  let opcode = operation.name in
  let arguments = operation.arguments in
  match gate_of_string opcode with
  | Some gate -> (
      match arguments with
      | [ token ] ->
          let qubit = require_qubit line ~role:"qubit target" token in
          Gate { line; gate; qubit }
      | _ -> error line "instruction %S takes exactly one Q target" opcode)
  | None -> (
      match opcode with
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
                    error line "invalid barrier target %S (expected Q, G, or R target)"
                      target)
                arguments;
              check_unique line ~what:"barrier" arguments;
              Barrier { line; targets = arguments })
      | "RZ" | "XY" -> error line "unsupported QCIS instruction %S" opcode
      | other -> error line "unsupported QCIS instruction %S" other)

let validate_instruction (instruction : instruction) =
  match instruction with
  | Gate { line; gate = _; qubit } ->
      ignore (require_qubit line ~role:"qubit target" qubit)
  | Cz { line; coupler } -> ignore (require_coupler line coupler)
  | Idle { line; qubit; duration_ns } ->
      ignore (require_qubit line ~role:"qubit target" qubit);
      if not (Float.is_finite duration_ns) then
        error line "idle duration must be a positive finite number of nanoseconds"
      else if duration_ns <= 0.0 then
        error line "idle duration %g must be positive" duration_ns
  | Measure { line; qubits } ->
      if qubits = [] then
        error line "measurement M requires at least one Q target";
      List.iter (fun qubit -> ignore (require_qubit line ~role:"qubit target" qubit))
        qubits;
      check_unique line ~what:"measurement" qubits
  | Barrier { line; targets } ->
      if targets = [] then error line "barrier B requires at least one target";
      List.iter
        (fun target ->
          if not (is_agent target) then
            error line "invalid barrier target %S (expected Q, G, or R target)" target)
        targets;
      check_unique line ~what:"barrier" targets

(* Program-level rule: a single terminal measurement M, with no gates/idles
   after it.  Barriers may still appear around it. *)
let validate_program (program : program) =
  let seen_measure = ref false in
  List.iter
    (fun instruction ->
      validate_instruction instruction;
      match instruction with
      | Measure { line; _ } ->
          if !seen_measure then
            error line "only one terminal measurement M is allowed";
          seen_measure := true
      | Barrier _ -> ()
      | Gate { line; _ } | Cz { line; _ } | Idle { line; _ } ->
          if !seen_measure then
            error line "instruction after terminal measurement M")
    program.instructions

(* Split a flat instruction list into parallel blocks at barriers.  The
   barrier belongs to the block it terminates. *)
let build_blocks instructions =
  let blocks = ref [] in
  let current = ref [] in
  List.iter
    (fun instruction ->
      match instruction with
      | Barrier barrier ->
          blocks :=
            { instructions = List.rev !current; barrier = Some barrier } :: !blocks;
          current := []
      | other -> current := other :: !current)
    instructions;
  if !current <> [] then
    blocks := { instructions = List.rev !current; barrier = None } :: !blocks;
  List.rev !blocks

(* Resolve all raw operations, build blocks and validate the result. *)
let resolve (raw : Qcis_format.program) =
  let instructions = List.map resolve_instruction raw.operations in
  let program = { instructions; blocks = build_blocks instructions } in
  validate_program program;
  program

let parse text = resolve (Qcis_format.parse text)
let parse_file path = resolve (Qcis_format.parse_file path)

let location_of_line line = Compilation.make_location line

let line_of_location = function
  | Some (location : Compilation.location) -> location.line
  | None -> 1

(* Tag a typed QCIS instruction as a physical operation in the qcis ISA.
   The parameter list carries idle duration; gate phases are derived later
   from the gate's intrinsic phase and virtual-Z state. *)
let physical_of_instruction (instruction : instruction) =
  let location =
    match instruction with
    | Gate { line; _ }
    | Cz { line; _ }
    | Idle { line; _ }
    | Measure { line; _ }
    | Barrier { line; _ } ->
        Some (location_of_line line)
  in
  let physical =
    match instruction with
    | Gate { gate; qubit; _ } ->
        Compilation.make_physical_op ~isa:"qcis" ~name:(gate_name gate)
          ~targets:[ qubit ] ()
    | Cz { coupler; _ } ->
        Compilation.make_physical_op ~isa:"qcis" ~name:"CZ"
          ~targets:[ coupler ] ()
    | Idle { qubit; duration_ns; _ } ->
        Compilation.make_physical_op ~isa:"qcis" ~name:"I"
          ~targets:[ qubit ]
          ~parameters:[ ("duration_ns", Compilation.Float duration_ns) ]
          ()
    | Measure { qubits; _ } ->
        Compilation.make_physical_op ~isa:"qcis" ~name:"M" ~targets:qubits ()
    | Barrier { targets; _ } ->
        Compilation.make_physical_op ~isa:"qcis" ~name:"B" ~targets ()
  in
  Compilation.located_physical ?location physical

(* Embed a resolved QCIS program into a mixed circuit, keeping line numbers
   as locations so later passes/synthesis can report source positions. *)
let to_compilation_program (program : program) =
  Compilation.make_program
    (List.map physical_of_instruction program.instructions)

(* Decode a completed qcis physical operation back to the typed instruction
   form; abstract ops and physical ops from other ISAs are rejected. *)
let instruction_of_physical (operation : Compilation.located_operation) =
  let line = line_of_location operation.location in
  match operation.operation with
  | Compilation.Abstract _ ->
      error line "abstract operation remained after QCIS compilation"
  | Compilation.Physical physical ->
      let physical_name = physical.name in
      let targets = physical.targets in
      let parameters = physical.parameters in
      if Compilation.isa_id_to_string physical.isa <> "qcis" then
        error line "physical operation %S belongs to target %S, not qcis"
          physical_name (Compilation.isa_id_to_string physical.isa);
      (match gate_of_string physical_name with
      | Some gate -> (
          match targets with
          | [ qubit ] -> Gate { line; gate; qubit }
          | _ ->
              error line
                "QCIS physical gate %S requires exactly one qubit target"
                physical_name)
      | None -> (
          match physical_name with
          | "CZ" -> (
              match targets with
              | [ coupler ] -> Cz { line; coupler }
              | _ ->
                  error line
                    "QCIS physical operation CZ requires exactly one coupler target")
          | "I" -> (
              match (targets, List.assoc_opt "duration_ns" parameters) with
              | [ qubit ], Some (Compilation.Float duration_ns) ->
                  Idle { line; qubit; duration_ns }
              | _ ->
                  error line
                    "QCIS physical operation I requires one qubit target and a \
                     float duration_ns parameter")
          | "M" -> Measure { line; qubits = targets }
          | "B" -> Barrier { line; targets }
          | _ ->
              error line "unsupported QCIS physical operation %S" physical_name))

(* Require complete compilation to qcis, decode, rebuild blocks and validate
   the typed program (terminal-M rule included). *)
let of_compilation_program (program : Compilation.program) =
  let completed = Compilation.require_complete ~target:"qcis" program in
  let instructions =
    List.map instruction_of_physical completed.operations
  in
  let result = { instructions; blocks = build_blocks instructions } in
  validate_program result;
  result
