(** QCIS v1 single-qubit compiler: calibration + schedule -> IR v1. *)

open Frontend
open Ir_emit
open Qcis_lowering

let evolution_label = "qcis_evolution"

let measurement_label ~qubit bit = Ir_emit.measurement_label ~qubit ~bit

(* Calibration-only transmon model for a single qubit.  Negative
   anharmonicity determines Ec = -2*pi*alpha; f01 gives the harmonic scale and
   Ej = harmonic^2 / (8 Ec).  No circuit JSON is needed, so the model keeps
   three levels and zero inductive energy. *)
let synthesize_model (qubit : Calibration.qubit) =
  let ec = -.two_pi *. qubit.anharmonicity_ghz in
  if not (Float.is_finite ec) || ec <= 0.0 then
    input_error
      "qubit %S has anharmonicity_ghz %g; a negative anharmonicity is required \
       to synthesize a single-mode model without a circuit file"
      qubit.name qubit.anharmonicity_ghz;
  let harmonic = (two_pi *. qubit.f01_ghz) +. ec in
  if not (Float.is_finite harmonic) || harmonic <= 0.0 then
    input_error "qubit %S has invalid f01_ghz %g" qubit.name qubit.f01_ghz;
  let ej = harmonic *. harmonic /. (8.0 *. ec) in
  {
    Hamiltonian.nlevel = [ 3 ];
    charges = [| 0.0 |];
    ec = [| [| ec |] |];
    el = [| [| 0.0 |] |];
    ej = [| [| ej |] |];
  }

(* Validate that a program is single-qubit and contains no coupler gates.
   Returns the single target qubit name, if any instruction names one. *)
let validate_single_qubit (program : Qcis.program) =
  let seen = Hashtbl.create 4 in
  let first_qubit = ref None in
  List.iter
    (fun (instruction : Qcis.instruction) ->
      match instruction with
      | Qcis.Cz { line; coupler } ->
          input_error
            "QCIS line %d: CZ on coupler %S requires a multi-mode coupled \
             circuit"
            line coupler
      | Qcis.Cnot { line; control; target } ->
          input_error
            "QCIS line %d: CNOT on qubits %S and %S requires a multi-mode \
             coupled circuit"
            line control target
      | Qcis.Gate { line; gate = _; qubit }
      | Qcis.Rotation { line; qubit; rotation = _ }
      | Qcis.Virtual_z { line; qubit; phase = _ } ->
          if not (Hashtbl.mem seen qubit) then begin
            Hashtbl.add seen qubit ();
            match !first_qubit with
            | None -> first_qubit := Some qubit
            | Some other when other = qubit -> ()
            | Some other ->
                input_error
                  "QCIS line %d: program targets multiple qubits (%S and %S); \
                   single-qubit QCIS compilation supports one qubit"
                  line other qubit
          end
      | Qcis.Idle { line; qubit; duration_ns = _ } ->
          if not (Hashtbl.mem seen qubit) then begin
            Hashtbl.add seen qubit ();
            match !first_qubit with
            | None -> first_qubit := Some qubit
            | Some other when other = qubit -> ()
            | Some other ->
                input_error
                  "QCIS line %d: program targets multiple qubits (%S and %S); \
                   single-qubit QCIS compilation supports one qubit"
                  line other qubit
          end
      | Qcis.Measure { line; qubits } ->
          (match qubits with
          | [] -> assert false
          | [ qubit ] ->
              if not (Hashtbl.mem seen qubit) then begin
                Hashtbl.add seen qubit ();
                match !first_qubit with
                | None -> first_qubit := Some qubit
                | Some other when other = qubit -> ()
                | Some other ->
                    input_error
                      "QCIS line %d: program targets multiple qubits (%S and \
                       %S); single-qubit QCIS compilation supports one qubit"
                      line other qubit
              end
          | _ ->
              input_error
                "QCIS line %d: terminal measurement M names multiple qubits; \
                 multi-qubit measurement is not supported until item 95"
                line)
      | Qcis.Barrier _ -> ())
    program.instructions;
  !first_qubit

type segment =
  | Gate_segment of {
      start_ns : float;
      duration_ns : float;
      gate : Qcis.Gate.t;
      phase_rad : float;
    }
  | Idle_segment of { start_ns : float; duration_ns : float }

(* Collapse each scheduled block into one gate or idle segment, rejecting
   multiple active single-qubit gates in one block (the single-mode lowering
   models one driven qubit per mode). *)
let segments_of_schedule (schedule : Pulse_schedule.t) =
  List.filter_map
    (fun (block : Pulse_schedule.block) ->
      if block.duration_ns <= 0.0 then None
      else
        let gate_events =
          List.filter
            (fun (event : Pulse_schedule.event) ->
              match event.kind with
              | Pulse_schedule.Gate _ -> true
              | _ -> false)
            block.events
        in
        match gate_events with
        | [] -> Some (Idle_segment { start_ns = block.start_ns; duration_ns = block.duration_ns })
        | [ event ] ->
            let gate =
              match event.kind with
              | Pulse_schedule.Gate gate -> gate
              | _ -> assert false
            in
            let phase_rad =
              match event.drive_phase_rad with
              | Some phase -> phase
              | None -> assert false
            in
            Some
              (Gate_segment
                 {
                   start_ns = event.start_ns;
                   duration_ns = event.end_ns -. event.start_ns;
                   gate;
                   phase_rad;
                 })
        | _ ->
            input_error
              "block %d contains multiple single-qubit gates; single-qubit \
               scheduling requires one active gate per block"
              block.index)
    schedule.blocks

(* Sample the whole schedule onto a shared time grid.
   Each gate block is sampled from its calibrated envelope and rotated into
   either the rotating-frame quadratures (0.5*I, -0.5*Q) or the lab-frame
   carrier oscillation.  Shared block boundaries replace the earlier sample
   (sharp pulse start, no smeared tail); idles contribute zero samples. *)
let timeline ~frame ~qubit ~sample_dt segments =
  let carrier_ghz = qubit.Calibration.f01_ghz in
  validate_lab_sampling ~sample_dt ~frame ~qubits:[ (None, qubit) ];
  let qubits = [ qubit ] in
  let target_for ~has_gate duration_ns =
    block_dt ~sample_dt ~frame ~qubits ~has_gate ~duration_ns
  in
  let omega = two_pi *. carrier_ghz in
  let times = ref [] in
  let values = ref [] in
  let append sample =
    match !times with
    | [] ->
        times := [ fst sample ];
        values := [ snd sample ]
    | last :: _ ->
        let t, value = sample in
        if t > last +. 1.0e-12 then begin
          times := t :: !times;
          values := value :: !values
        end
        else if abs_float (t -. last) <= 1.0e-12 then begin
          (* Shared block boundary: keep the incoming segment's value so the
             new pulse starts sharply and an idle does not smear a pulse tail. *)
          values := value :: List.tl !values
        end
        else
          input_error
            "QCIS schedule is not strictly increasing in time (%g after %g)" t
            last
  in
  List.iter
    (fun segment ->
      match segment with
      | Idle_segment { start_ns; duration_ns } ->
          let dt = target_for ~has_gate:false duration_ns in
          let intervals = grid_intervals ~dt ~duration_ns in
          let step = duration_ns /. float_of_int intervals in
          for k = 0 to intervals do
            let t =
              if k = intervals then start_ns +. duration_ns
              else start_ns +. (float_of_int k *. step)
            in
            let value = (t, (0.0, 0.0)) in
            append value
          done
      | Gate_segment { start_ns; duration_ns; gate; phase_rad } ->
          let envelope = envelope_for_gate qubit gate in
          let dt = target_for ~has_gate:true duration_ns in
          let intervals = grid_intervals ~dt ~duration_ns in
          let step = duration_ns /. float_of_int intervals in
          let local_times =
            Array.init (intervals + 1) (fun k ->
                if k = intervals then duration_ns
                else float_of_int k *. step)
          in
          let samples =
            waveform_samples
              ~anharmonicity_ghz:qubit.Calibration.anharmonicity_ghz envelope
              local_times
          in
          let phase = phase_rad in
          let cos_phi = Float.cos phase and sin_phi = Float.sin phase in
          Array.iteri
            (fun i (coefficient : Ir.scalar) ->
              let t =
                if i = intervals then start_ns +. duration_ns
                else start_ns +. local_times.(i)
              in
              let value =
                match frame with
                | Calibration.Rotating ->
                    rotating_quadratures ~cos_phase:cos_phi ~sin_phase:sin_phi
                      coefficient
                | Calibration.Lab ->
                    (lab_drive_value ~omega ~time:t ~phase coefficient, 0.0)
              in
              append (t, value))
            samples)
    segments;
  let time_points = Array.of_list (List.rev !times) in
  let samples = Array.of_list (List.rev !values) in
  if Array.length time_points < 2 then
    input_error
      "QCIS program has a positive duration but produced fewer than two time \
       points";
  (time_points, samples)

(* Measurement projectors and |0> initial-state literals are emitted as
   literal matrices so the engine needs no basis convention knowledge. *)

(* Single-mode QCIS lowering to IR v1.
   - Rotating frame: diagonalize the truncated transmon Hamiltonian, shift
     eigenvalues by -2*pi*f01*N, and drive with the eigenbasis-transformed
     charge quadrature bands (X = band+ + band-, Y = i(band- - band+)).
   - Lab frame: evolve the bare truncated Hamiltonian with sampled charge
     drive; the initial state is the engine default |0>.
   - An empty/silent program emits no ops; a zero-duration measured program
     emits an explicit identity state for the measurement projectors. *)
let compile_single_mode ?frame ?sample_dt ?virtual_z_ops
    (model : Hamiltonian.t) (calibration : Calibration.Table.t)
    (program : Qcis.program) =
  validate_sample_dt sample_dt;
  if List.length model.nlevel <> 1 then
    input_error
      "QCIS single-qubit compilation requires a single-mode circuit (got %d \
       modes)"
      (List.length model.nlevel);
  let used_qubit_name = validate_single_qubit program in
  match used_qubit_name with
  | None -> { Ir.ops = [] }
  | Some qubit_name ->
      let qubit = Calibration.Table.qubit calibration qubit_name in
      if qubit.mode <> 0 then
        input_error
          "calibration qubit %S uses mode %d but the single-mode circuit has \
           only mode 0"
          qubit.name qubit.mode;
      let frame = Option.value frame ~default:calibration.frame in
      let schedule =
        Pulse_schedule.schedule ?virtual_z_ops program calibration
      in
      let segments = segments_of_schedule schedule in
      let dim = List.hd model.nlevel in
      let measurements = schedule.measurements in
      (if measurements <> [] && dim < 2 then
         input_error
           "terminal measurement requires at least two levels \
            (trunc_ener_level >= 2, got %d)"
           dim);
      let has_measurement = measurements <> [] in
      let builder, _base, truncated_index = start_program model in
      let add = add_op builder in
      let measured_qubits =
        List.map
          (fun measured_qubit ->
            (Calibration.Table.qubit calibration measured_qubit).name)
          measurements
      in
      let zero_duration = schedule.total_duration_ns <= 0.0 in
      if zero_duration then begin
        if not has_measurement then { Ir.ops = [] }
        else begin
          let identity = literal_matrix builder (identity_matrix ~dim) in
          let state_index = apply_e0 builder ~operator:identity ~dim in
          ignore (store_result builder ~label:evolution_label ~operand:state_index);
          emit_single_qubit_measurements builder ~state_index ~dim
            ~qubit_names:measured_qubits;
          program_of_builder builder
        end
      end
      else begin
        let time_points, samples =
          timeline ~frame ~qubit ~sample_dt segments
        in
        let has_gates =
          List.exists
            (function Gate_segment _ -> true | Idle_segment _ -> false)
            segments
        in
        let transform_with eigenvectors eigenvectors_dag operand =
          let right = add (Ir.Matmul { operands = [ operand; eigenvectors ] }) in
          add (Ir.Matmul { operands = [ eigenvectors_dag; right ] })
        in
        let evolve_index =
          match frame with
          | Calibration.Rotating ->
              let spectrum =
                add (Ir.DiagonalizeOperand { matrix = truncated_index })
              in
              let eigenvalues = add (Ir.Eigenvalues { spectrum }) in
              let eigenvectors = add (Ir.Eigenvectors { spectrum }) in
              let eigenvectors_dag =
                add (Ir.Adjoint { operand = eigenvectors })
              in
              let number =
                add
                  (Ir.BuildOperator
                     { kind = Ir.Number; nlevel = model.nlevel; qubit_index = 0 })
              in
              let omega = two_pi *. qubit.f01_ghz in
              let shifted_number =
                add
                  (Ir.Scale
                     { operand = number; factor = Ir.real (-.omega) })
              in
              let static_rot =
                add
                  (Ir.Add { operands = [ eigenvalues; shifted_number ] })
              in
              let drive_operands, drive_samples =
                if not has_gates then ([], [])
                else begin
                  let charge =
                    add
                      (Ir.BuildOperator
                         {
                           kind = Ir.Charge;
                           nlevel = model.nlevel;
                           qubit_index = 0;
                         })
                  in
                  let charge_rot =
                    transform_with eigenvectors eigenvectors_dag charge
                  in
                  let band_plus =
                    add (Ir.Band { operand = charge_rot; offset = 1 })
                  in
                  let band_minus = add (Ir.Adjoint { operand = band_plus }) in
                  let quadrature_x =
                    add (Ir.Add { operands = [ band_plus; band_minus ] })
                  in
                  let neg_band_plus =
                    add
                      (Ir.Scale
                         { operand = band_plus; factor = Ir.real (-1.0) })
                  in
                  let band_difference =
                    add
                      (Ir.Add { operands = [ band_minus; neg_band_plus ] })
                  in
                  let quadrature_y =
                    add
                      (Ir.Scale
                         {
                           operand = band_difference;
                           factor = Ir.complex 0.0 1.0;
                         })
                  in
                  let x_samples =
                    Array.to_list
                      (Array.map
                         (fun (x, _) -> Ir.real x)
                         samples)
                  in
                  let y_samples =
                    Array.to_list
                      (Array.map
                         (fun (_, y) -> Ir.real y)
                         samples)
                  in
                  ( [ quadrature_x; quadrature_y ],
                    [ x_samples; y_samples ] )
                end
              in
              add
                (evolve_op ~static_hamiltonian_operand:static_rot ~drive_operands
                   ~drive_samples ~time_points ~initial_state:(e0_vector ~dim)
                   ()
                )
          | Calibration.Lab ->
              let drive_operands, drive_samples =
                if not has_gates then ([], [])
                else begin
                  let charge =
                    add
                      (Ir.BuildOperator
                         {
                           kind = Ir.Charge;
                           nlevel = model.nlevel;
                           qubit_index = 0;
                         })
                  in
                  let lab_samples =
                    Array.to_list (Array.map (fun (x, _) -> Ir.real x) samples)
                  in
                  ([ charge ], [ lab_samples ])
                end
              in
              add
                (evolve_op ~static_hamiltonian_operand:truncated_index
                   ~drive_operands ~drive_samples ~time_points ())
        in
        ignore (store_result builder ~label:evolution_label ~operand:evolve_index);
        if has_measurement then
          emit_single_qubit_measurements builder ~state_index:evolve_index ~dim
            ~qubit_names:measured_qubits;
        program_of_builder builder
      end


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

(* Public dispatcher: a single-mode program without CZ uses the single-qubit
   lowering; multi-mode or CZ programs use [Qcis_multi.compile]. Calibrated
   coupler residual Z phases are merged with caller/Qcis_synth virtual-Z ops. *)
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
  match List.length model.nlevel with
  | 1 when not has_cz ->
      compile_single_mode ?frame ?sample_dt ?virtual_z_ops model calibration
        program
  | _ ->
      Qcis_multi.compile ?frame ?sample_dt ?virtual_z_ops model calibration
        program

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
      | Qcis.Idle { qubit; _ } -> add qubit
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

(* Compile without a circuit JSON.  A program with CZ or multiple qubits
   synthesizes a coupled model from the calibration table (which cannot define
   static coupling, so CZ is rejected there); a single qubit uses the
   calibration-derived three-level transmon. *)
let compile_from_calibration ?frame ?sample_dt ?virtual_z_ops
    (calibration : Calibration.Table.t) (program : Qcis.program) =
  let qubits = program_qubit_names program in
  let needs_multi =
    program_has_coupler program
    ||
    match qubits with
    | [] | [ _ ] -> false
    | _ -> true
  in
  if needs_multi then
    let model = Qcis_multi.synthesize_model_multi calibration program in
    compile ?frame ?sample_dt ?virtual_z_ops model calibration program
  else
    match validate_single_qubit program with
    | None -> { Ir.ops = [] }
    | Some qubit_name ->
        let qubit = Calibration.Table.qubit calibration qubit_name in
        let model = synthesize_model qubit in
        compile ?frame ?sample_dt ?virtual_z_ops model calibration program

