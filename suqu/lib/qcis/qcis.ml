(** QCIS v1 instruction set and resolver.

    This module owns the QCIS ISA semantics: native gates (X, Y, X2P, X2M,
    Y2P, Y2M and azimuth-bearing XY/XY2P/XY2M), virtual-Z phase gates (Z, S,
    SD, T, TD, RZ), rotation macros (H, RX, RY, RXY), CZ on G couplers, CNOT,
    idle, reset instructions (LRU, RST, ERST), barrier and terminal measurement (M or
    its exact alias MEASURE); target naming rules; phase conventions; and conversion to/from the
    format-neutral [Compilation] mixed-circuit representation.  Syntax lives
    in [Qcis_format] and calibration/scheduling live in their own modules. *)

exception Input_error = Frontend.Input_error

module Gate = struct
  type t =
    | X
    | Y
    | X2P
    | X2M
    | Y2P
    | Y2M
    | XY of float
    | XY2P of float
    | XY2M of float

  let name = function
    | X -> "X"
    | Y -> "Y"
    | X2P -> "X2P"
    | X2M -> "X2M"
    | Y2P -> "Y2P"
    | Y2M -> "Y2M"
    | XY _ -> "XY"
    | XY2P _ -> "XY2P"
    | XY2M _ -> "XY2M"

  let of_string = function
    | "X" -> Some X
    | "Y" -> Some Y
    | "X2P" -> Some X2P
    | "X2M" -> Some X2M
    | "Y2P" -> Some Y2P
    | "Y2M" -> Some Y2M
    | _ -> None

  let phase_rad = function
    | X | X2P -> 0.0
    | Y | Y2P -> Float.pi /. 2.0
    | X2M -> Float.pi
    | Y2M -> -.Float.pi /. 2.0
    | XY azimuth_rad | XY2P azimuth_rad -> azimuth_rad
    | XY2M azimuth_rad -> azimuth_rad -. Float.pi

  (* Effective drive phase = intrinsic gate phase + accumulated virtual-Z. *)
  let drive_phase_rad gate ~virtual_z_rad =
    if not (Float.is_finite virtual_z_rad) then
      invalid_arg "drive_phase_rad: virtual_z_rad must be finite";
    phase_rad gate +. virtual_z_rad
end

(** Textual virtual-Z gate with zero physical duration. *)
module Phase_gate = struct
  type t = Z | S | SD | T | TD | RZ of float

  let name = function
    | Z -> "Z"
    | S -> "S"
    | SD -> "SD"
    | T -> "T"
    | TD -> "TD"
    | RZ _ -> "RZ"

  let radians = function
    | Z -> Float.pi
    | S -> Float.pi /. 2.0
    | SD -> -.Float.pi /. 2.0
    | T -> Float.pi /. 4.0
    | TD -> -.Float.pi /. 4.0
    | RZ angle -> angle
end

module Rotation = struct
  type t =
    | H
    | RX of float
    | RY of float
    | RXY of { azimuth_rad : float; angle_rad : float }
end

open Gate
open Phase_gate
open Rotation

type barrier = { line : int; targets : string list }

type instruction =
  | Gate of { line : int; gate : Gate.t; qubit : string }
  | Rotation of { line : int; qubit : string; rotation : Rotation.t }
  | Virtual_z of { line : int; qubit : string; phase : Phase_gate.t }
  | Cz of { line : int; coupler : string }
  | Cnot of { line : int; control : string; target : string }
  | Idle of { line : int; qubit : string; duration_ns : float }
  | Lru of { line : int; qubit : string }
  | Rst of { line : int; qubit : string }
  | Erst of { line : int; qubit : string }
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

(* The measurement basis phase cancels accumulated virtual-Z at readout. *)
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

(* QCIS v1 deliberately leaves these opcodes out; reject them with an
   explicit message instead of treating them as unknown mnemonics. *)
let deferred_instructions =
  [
    "SET";
    "CMT";
    "SWP";
    "ISWP";
    "SISWP";
    "FSIM";
    "CP";
    "X12";
    "X23";
    "AXY";
    "DTN";
    "PLS";
    "PLSXY";
    "R";
  ]

let is_deferred_instruction opcode = List.mem opcode deferred_instructions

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

let parse_phase_angle line text =
  match float_of_string_opt text with
  | Some value when Float.is_finite value -> value
  | _ ->
      error line "RZ angle %S must be a finite number of radians" text

let parse_azimuth line text =
  match float_of_string_opt text with
  | Some value when Float.is_finite value -> value
  | _ ->
      error line "XY azimuth %S must be a finite number of radians" text

let parse_rotation_angle line ~what text =
  match float_of_string_opt text with
  | Some value when Float.is_finite value -> value
  | _ ->
      error line "%s %S must be a finite number of radians" what text

let phase_gate_of_name = function
  | "Z" -> Some Z
  | "S" -> Some S
  | "SD" -> Some SD
  | "T" -> Some T
  | "TD" -> Some TD
  | _ -> None

(* Turn one raw named operation into a typed instruction, validating arity,
   target token shape, and duration.  Unsupported QCIS mnemonics are explicit
   errors, not silently unknown operations. *)
let resolve_instruction (operation : Qcis_format.operation) =
  let line = operation.line in
  let opcode = operation.name in
  let arguments = operation.arguments in
  match Gate.of_string opcode with
  | Some gate -> (
      match arguments with
      | [ token ] ->
          let qubit = require_qubit line ~role:"qubit target" token in
          Gate { line; gate; qubit }
      | _ -> error line "instruction %S takes exactly one Q target" opcode)
  | None -> (
      match opcode with
      | "Z" | "S" | "SD" | "T" | "TD" -> (
          match arguments with
          | [ token ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let phase =
                match phase_gate_of_name opcode with
                | Some phase -> phase
                | None -> assert false
              in
              Virtual_z { line; qubit; phase }
          | _ -> error line "instruction %S takes exactly one Q target" opcode)
      | "RZ" -> (
          match arguments with
          | [ token; angle ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let radians = parse_phase_angle line angle in
              Virtual_z { line; qubit; phase = RZ radians }
          | _ ->
              error line
                "instruction \"RZ\" takes a Q target and an angle in radians")
      | "XY" | "XY2P" | "XY2M" -> (
          match arguments with
          | [ token; azimuth ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let radians = parse_azimuth line azimuth in
              let gate =
                match opcode with
                | "XY" -> XY radians
                | "XY2P" -> XY2P radians
                | "XY2M" -> XY2M radians
                | _ -> assert false
              in
              Gate { line; gate; qubit }
          | _ ->
              error line
                "instruction %S takes a Q target and an azimuth in radians" opcode)
      | "H" -> (
          match arguments with
          | [ token ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              Rotation { line; qubit; rotation = H }
          | _ -> error line "instruction \"H\" takes exactly one Q target")
      | "RX" | "RY" -> (
          match arguments with
          | [ token; angle ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let radians = parse_rotation_angle line ~what:opcode angle in
              let rotation = if opcode = "RX" then RX radians else RY radians in
              Rotation { line; qubit; rotation }
          | _ ->
              error line
                "instruction %S takes a Q target and an angle in radians" opcode)
      | "RXY" -> (
          match arguments with
          | [ token; azimuth; angle ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let azimuth_rad = parse_rotation_angle line ~what:"RXY azimuth" azimuth in
              let angle_rad = parse_rotation_angle line ~what:"RXY angle" angle in
              Rotation { line; qubit; rotation = RXY { azimuth_rad; angle_rad } }
          | _ ->
              error line
                "instruction \"RXY\" takes a Q target, an azimuth and an angle \
                 in radians")
      | "CZ" -> (
          match arguments with
          | [ token ] -> Cz { line; coupler = require_coupler line token }
          | _ -> error line "instruction \"CZ\" takes exactly one G coupler target")
      | "CNOT" -> (
          match arguments with
          | [ control_token; target_token ] ->
              let control =
                require_qubit line ~role:"control qubit target" control_token
              in
              let target =
                require_qubit line ~role:"target qubit target" target_token
              in
              if control = target then
                error line
                  "CNOT control and target must be distinct qubits (got %S)"
                  control;
              Cnot { line; control; target }
          | _ ->
              error line "instruction \"CNOT\" takes two Q targets (control and target)")
      | "I" -> (
          match arguments with
          | [ token; duration ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              let value = parse_idle_duration line duration in
              Idle { line; qubit; duration_ns = value }
          | _ ->
              error line "instruction %S takes a Q target and a duration in ns" opcode)
      | "LRU" -> (
          match arguments with
          | [ token ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              Lru { line; qubit }
          | _ -> error line "instruction \"LRU\" takes exactly one Q target")
      | "RST" -> (
          match arguments with
          | [ token ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              Rst { line; qubit }
          | _ -> error line "instruction \"RST\" takes exactly one Q target")
      | "ERST" -> (
          match arguments with
          | [ token ] ->
              let qubit = require_qubit line ~role:"qubit target" token in
              Erst { line; qubit }
          | _ -> error line "instruction \"ERST\" takes exactly one Q target")
      | "M" | "MEASURE" -> (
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
      | other when is_deferred_instruction other ->
          error line
            "unsupported QCIS instruction %S (not implemented in the QCIS v1 \
             subset)"
            other
      | other -> error line "unsupported QCIS instruction %S" other)

let validate_instruction (instruction : instruction) =
  match instruction with
  | Gate { line; gate; qubit } ->
      ignore (require_qubit line ~role:"qubit target" qubit);
      (match gate with
      | XY azimuth | XY2P azimuth | XY2M azimuth ->
          if not (Float.is_finite azimuth) then
            error line "XY azimuth must be a finite number of radians"
      | X | Y | X2P | X2M | Y2P | Y2M -> ())
  | Rotation { line; qubit; rotation } ->
      ignore (require_qubit line ~role:"qubit target" qubit);
      (match rotation with
      | H -> ()
      | RX angle | RY angle ->
          if not (Float.is_finite angle) then
            error line "rotation angle must be a finite number of radians"
      | RXY { azimuth_rad; angle_rad } ->
          if not (Float.is_finite azimuth_rad) then
            error line "RXY azimuth must be a finite number of radians";
          if not (Float.is_finite angle_rad) then
            error line "RXY angle must be a finite number of radians")
  | Virtual_z { line; qubit; phase } ->
      ignore (require_qubit line ~role:"qubit target" qubit);
      if not (Float.is_finite (Phase_gate.radians phase)) then
        error line "RZ angle must be a finite number of radians"
  | Cz { line; coupler } -> ignore (require_coupler line coupler)
  | Cnot { line; control; target } ->
      ignore (require_qubit line ~role:"control qubit target" control);
      ignore (require_qubit line ~role:"target qubit target" target);
      if control = target then
        error line "CNOT control and target must be distinct qubits (got %S)"
          control
  | Idle { line; qubit; duration_ns } ->
      ignore (require_qubit line ~role:"qubit target" qubit);
      if not (Float.is_finite duration_ns) then
        error line "idle duration must be a positive finite number of nanoseconds"
      else if duration_ns <= 0.0 then
        error line "idle duration %g must be positive" duration_ns
  | Lru { line; qubit } | Rst { line; qubit } | Erst { line; qubit } ->
      ignore (require_qubit line ~role:"qubit target" qubit)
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
      | Gate { line; _ } | Rotation { line; _ } | Virtual_z { line; _ }
      | Cz { line; _ } | Cnot { line; _ } | Idle { line; _ }
      | Lru { line; _ } | Rst { line; _ } | Erst { line; _ } ->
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

let of_instructions instructions =
  let program = { instructions; blocks = build_blocks instructions } in
  validate_program program;
  program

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
    | Rotation { line; _ }
    | Virtual_z { line; _ }
    | Cz { line; _ }
    | Cnot { line; _ }
    | Idle { line; _ }
    | Lru { line; _ }
    | Rst { line; _ }
    | Erst { line; _ }
    | Measure { line; _ }
    | Barrier { line; _ } ->
        Some (location_of_line line)
  in
  let physical =
    match instruction with
    | Gate { gate; qubit; _ } ->
        let parameters =
          match gate with
          | XY azimuth | XY2P azimuth | XY2M azimuth ->
              [ ("azimuth_rad", Compilation.Physical_op.Parameter.Float azimuth) ]
          | X | Y | X2P | X2M | Y2P | Y2M -> []
        in
        Compilation.Physical_op.make ~isa:"qcis" ~name:(Gate.name gate)
          ~targets:[ qubit ] ~parameters ()
    | Rotation { rotation; qubit; _ } -> (
        match rotation with
        | H ->
            Compilation.Physical_op.make ~isa:"qcis" ~name:"H"
              ~targets:[ qubit ] ()
        | RX angle ->
            Compilation.Physical_op.make ~isa:"qcis" ~name:"RX"
              ~targets:[ qubit ]
              ~parameters:[ ("angle_rad", Compilation.Physical_op.Parameter.Float angle) ]
              ()
        | RY angle ->
            Compilation.Physical_op.make ~isa:"qcis" ~name:"RY"
              ~targets:[ qubit ]
              ~parameters:[ ("angle_rad", Compilation.Physical_op.Parameter.Float angle) ]
              ()
        | RXY { azimuth_rad; angle_rad } ->
            Compilation.Physical_op.make ~isa:"qcis" ~name:"RXY"
              ~targets:[ qubit ]
              ~parameters:
                [
                  ("azimuth_rad", Compilation.Physical_op.Parameter.Float azimuth_rad);
                  ("angle_rad", Compilation.Physical_op.Parameter.Float angle_rad);
                ]
              ())
    | Virtual_z { phase; qubit; _ } ->
        let parameters =
          match phase with
          | RZ angle -> [ ("radians", Compilation.Physical_op.Parameter.Float angle) ]
          | Z | S | SD | T | TD -> []
        in
        Compilation.Physical_op.make ~isa:"qcis"
          ~name:(Phase_gate.name phase) ~targets:[ qubit ] ~parameters ()
    | Cz { coupler; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"CZ"
          ~targets:[ coupler ] ()
    | Cnot { control; target; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"CNOT"
          ~targets:[ control; target ] ()
    | Idle { qubit; duration_ns; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"I"
          ~targets:[ qubit ]
          ~parameters:[ ("duration_ns", Compilation.Physical_op.Parameter.Float duration_ns) ]
          ()
    | Lru { qubit; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"LRU"
          ~targets:[ qubit ] ()
    | Rst { qubit; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"RST"
          ~targets:[ qubit ] ()
    | Erst { qubit; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"ERST"
          ~targets:[ qubit ] ()
    | Measure { qubits; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"M" ~targets:qubits ()
    | Barrier { targets; _ } ->
        Compilation.Physical_op.make ~isa:"qcis" ~name:"B" ~targets ()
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
      (match physical_name with
      | "X" | "Y" | "X2P" | "X2M" | "Y2P" | "Y2M" ->
          let gate =
            match Gate.of_string physical_name with
            | Some gate -> gate
            | None -> assert false
          in
          (match targets with
          | [ qubit ] -> Gate { line; gate; qubit }
          | _ ->
              error line
                "QCIS physical gate %S requires exactly one qubit target"
                physical_name)
      | "XY" | "XY2P" | "XY2M" -> (
          match (targets, List.assoc_opt "azimuth_rad" parameters) with
          | [ qubit ], Some (Compilation.Physical_op.Parameter.Float azimuth)
            when Float.is_finite azimuth ->
              let gate =
                match physical_name with
                | "XY" -> XY azimuth
                | "XY2P" -> XY2P azimuth
                | "XY2M" -> XY2M azimuth
                | _ -> assert false
              in
              Gate { line; gate; qubit }
          | _ ->
              error line
                "QCIS physical operation %S requires one qubit target and a \
                 finite azimuth_rad parameter"
                physical_name)
      | "H" -> (
          match targets with
          | [ qubit ] -> Rotation { line; qubit; rotation = H }
          | _ ->
              error line
                "QCIS physical operation H requires exactly one qubit target")
      | "RX" | "RY" -> (
          match (targets, List.assoc_opt "angle_rad" parameters) with
          | [ qubit ], Some (Compilation.Physical_op.Parameter.Float angle) when Float.is_finite angle ->
              let rotation = if physical_name = "RX" then RX angle else RY angle in
              Rotation { line; qubit; rotation }
          | _ ->
              error line
                "QCIS physical operation %S requires one qubit target and a \
                 finite angle_rad parameter"
                physical_name)
      | "RXY" -> (
          match
            ( targets,
              List.assoc_opt "azimuth_rad" parameters,
              List.assoc_opt "angle_rad" parameters )
          with
          | [ qubit ],
            Some (Compilation.Physical_op.Parameter.Float azimuth_rad),
            Some (Compilation.Physical_op.Parameter.Float angle_rad)
            when Float.is_finite azimuth_rad && Float.is_finite angle_rad ->
              Rotation { line; qubit; rotation = RXY { azimuth_rad; angle_rad } }
          | _ ->
              error line
                "QCIS physical operation RXY requires one qubit target plus \
                 finite azimuth_rad and angle_rad parameters")
      | _ -> (
          match physical_name with
          | "Z" | "S" | "SD" | "T" | "TD" -> (
              match targets with
              | [ qubit ] ->
                  let phase =
                    match phase_gate_of_name physical_name with
                    | Some phase -> phase
                    | None -> assert false
                  in
                  Virtual_z { line; qubit; phase }
              | _ ->
                  error line
                    "QCIS physical virtual-Z operation %S requires exactly one \
                     qubit target"
                    physical_name)
          | "RZ" -> (
              match (targets, List.assoc_opt "radians" parameters) with
              | [ qubit ], Some (Compilation.Physical_op.Parameter.Float radians)
                when Float.is_finite radians ->
                  Virtual_z { line; qubit; phase = RZ radians }
              | _ ->
                  error line
                    "QCIS physical operation RZ requires one qubit target and \
                     a finite radians parameter")
          | "CZ" -> (
              match targets with
              | [ coupler ] -> Cz { line; coupler }
              | _ ->
                  error line
                    "QCIS physical operation CZ requires exactly one coupler target")
          | "CNOT" -> (
              match targets with
              | [ control; target ] when control <> target ->
                  Cnot { line; control; target }
              | [ _; _ ] ->
                  error line
                    "CNOT control and target must be distinct qubits"
              | _ ->
                  error line
                    "QCIS physical operation CNOT requires two qubit targets")
          | "I" -> (
              match (targets, List.assoc_opt "duration_ns" parameters) with
              | [ qubit ], Some (Compilation.Physical_op.Parameter.Float duration_ns) ->
                  Idle { line; qubit; duration_ns }
              | _ ->
                  error line
                    "QCIS physical operation I requires one qubit target and a \
                     float duration_ns parameter")
          | "LRU" -> (
              match targets with
              | [ qubit ] -> Lru { line; qubit }
              | _ ->
                  error line
                    "QCIS physical operation LRU requires exactly one qubit target")
          | "RST" -> (
              match targets with
              | [ qubit ] -> Rst { line; qubit }
              | _ ->
                  error line
                    "QCIS physical operation RST requires exactly one qubit target")
          | "ERST" -> (
              match targets with
              | [ qubit ] -> Erst { line; qubit }
              | _ ->
                  error line
                    "QCIS physical operation ERST requires exactly one qubit target")
          | "M" | "MEASURE" -> Measure { line; qubits = targets }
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
