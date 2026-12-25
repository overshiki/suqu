(** QCIS v1 compiler: calibration table + circuit -> IR v1.

    The shared front half runs exactly once: sample_dt validation, automatic
    [Qcis_synth.expand_program] lowering, virtual-Z index remap and the merge
    of calibrated coupler residual Z phases.  Then one lowering implementing
    [Qcis_lowering.S] is selected:
    - programs with [LRU]/[RST]/[ERST] use [Qcis_lower_reset];
    - one mode and no [CZ] use [Qcis_lower_single];
    - everything else uses [Qcis_lower_multi]. *)

open Qcis_lowering

let evolution_label = Qcis_lowering.evolution_label

let measurement_label ~qubit bit = Ir_emit.measurement_label ~qubit ~bit

let synthesize_model = Qcis_lower_single.synthesize_model

(* Calibrated residual local Z rotations: after each CZ using coupler [G],
   insert one virtual-Z op per nonzero phase on the coupler's qubit pair,
   ordered like [coupler.qubits]. Unknown couplers are skipped here so the
   scheduler keeps reporting the existing calibration error. *)
let residual_virtual_z_ops (calibration : Calibration.Table.t)
    (program : Qcis.program) =
  List.concat
    (List.mapi
       (fun index (instruction : Qcis.instruction) ->
         match instruction with
         | Qcis.Cz { coupler; _ } -> (
             match Calibration.Table.find_coupler calibration coupler with
             | None -> []
             | Some
                 {
                   qubits = left, right;
                   qubit_phases_rad = p_left, p_right;
                   _;
                 } ->
                 let op qubit radians =
                   if radians = 0.0 then []
                   else
                     [
                       {
                         Pulse_schedule.at_instruction_index = index + 1;
                         qubit;
                         radians;
                       };
                     ]
                 in
                 op left p_left @ op right p_right)
         | _ -> [])
       program.instructions)

let merge_residual_virtual_z_ops ?virtual_z_ops calibration program =
  let residual = residual_virtual_z_ops calibration program in
  match (virtual_z_ops, residual) with
  | None, [] -> None
  | Some ops, [] -> Some ops
  | None, residual -> Some residual
  | Some ops, residual ->
      Some
        (List.stable_sort
           (fun (left : Pulse_schedule.virtual_z_op)
                (right : Pulse_schedule.virtual_z_op) ->
             compare left.at_instruction_index right.at_instruction_index)
           (ops @ residual))

let remap_virtual_z_ops (boundary_map : int array) ops =
  let count_original = Array.length boundary_map - 1 in
  let map_index index =
    if index <= count_original then boundary_map.(index)
    else boundary_map.(count_original) + (index - count_original)
  in
  List.map
    (fun (op : Pulse_schedule.virtual_z_op) ->
      { op with at_instruction_index = map_index op.at_instruction_index })
    ops

let compile ?frame ?sample_dt ?virtual_z_ops (model : Hamiltonian.t)
    (calibration : Calibration.Table.t) (program : Qcis.program) =
  if Qcis_lower_reset.is_reset_program program then
    Qcis_lower_reset.compile ?frame ?sample_dt ?virtual_z_ops model calibration
      program
  else begin
    validate_sample_dt sample_dt;
    let program, boundary_map = Qcis_synth.expand_program calibration program in
    let virtual_z_ops =
      Option.map (remap_virtual_z_ops boundary_map) virtual_z_ops
    in
    let has_cz =
      List.exists
        (function Qcis.Cz _ -> true | _ -> false)
        program.instructions
    in
    let virtual_z_ops =
      merge_residual_virtual_z_ops ?virtual_z_ops calibration program
    in
    if List.length model.nlevel = 1 && not has_cz then
      Qcis_lower_single.compile ?frame ?sample_dt ?virtual_z_ops model
        calibration program
    else
      Qcis_lower_multi.compile ?frame ?sample_dt ?virtual_z_ops model
        calibration program
  end

(* Unique qubit names referenced by a QCIS program, in first-use order. *)
let program_qubit_names (program : Qcis.program) =
  let seen = Hashtbl.create 8 in
  let names = ref [] in
  let add name =
    if not (Hashtbl.mem seen name) then begin
      Hashtbl.add seen name ();
      names := name :: !names
    end
  in
  List.iter
    (fun (instruction : Qcis.instruction) ->
      match instruction with
      | Qcis.Gate { qubit; _ }
      | Qcis.Rotation { qubit; _ }
      | Qcis.Virtual_z { qubit; _ }
      | Qcis.Idle { qubit; _ }
      | Qcis.Lru { qubit; _ }
      | Qcis.Rst { qubit; _ }
      | Qcis.Erst { qubit; _ } -> add qubit
      | Qcis.Measure { qubits; _ } -> List.iter add qubits
      | Qcis.Cnot { control; target; _ } ->
          add control;
          add target
      | Qcis.Cz _ | Qcis.Barrier _ -> ())
    program.instructions;
  List.rev !names

let program_has_coupler (program : Qcis.program) =
  List.exists
    (function Qcis.Cz _ | Qcis.Cnot _ -> true | _ -> false)
    program.instructions

(* Compile without a circuit JSON: pick the lowering once, let it synthesize
   the matching model from the calibration table, then run the same dispatcher
   as [compile].  A program with CZ or multiple qubits synthesizes a coupled
   model (which cannot define static coupling, so CZ is rejected there); a
   single qubit uses the calibration-derived three-level transmon. *)
let compile_from_calibration ?frame ?sample_dt ?virtual_z_ops
    (calibration : Calibration.Table.t) (program : Qcis.program) =
  let lowering : (module Qcis_lowering.S) option =
    if Qcis_lower_reset.is_reset_program program then
      Some (module Qcis_lower_reset : Qcis_lowering.S)
    else
      let qubits = program_qubit_names program in
      let needs_multi =
        program_has_coupler program
        ||
        match qubits with
        | [] | [ _ ] -> false
        | _ -> true
      in
      if needs_multi then Some (module Qcis_lower_multi : Qcis_lowering.S)
      else if qubits = [] then None
      else Some (module Qcis_lower_single : Qcis_lowering.S)
  in
  match lowering with
  | None -> { Ir.ops = [] }
  | Some (module L : Qcis_lowering.S) ->
      let model = L.synthesize_model calibration program in
      compile ?frame ?sample_dt ?virtual_z_ops model calibration program
