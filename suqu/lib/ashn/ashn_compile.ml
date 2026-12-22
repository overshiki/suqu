(* AshN physical-program lowering to IR v1.
   The calibrated effective pair model is emitted as literal 4x4 matrices
   (q0 left tensor q1 right) and one IR Evolve operation over a shared time
   grid.  No IR schema or engine change is needed. *)

open Linalg
open Ir_emit

let evolution_label = "ashn_evolution"

let measurement_label ~qubit ~bit = Ir_emit.measurement_label ~qubit ~bit

let measurement_outcome_label ~qubits ~bits =
  Ir_emit.measurement_outcome_label ~qubits ~bits

let input_error fmt =
  Printf.ksprintf (fun message -> raise (Frontend.Input_error message)) fmt

let two_pi = 2.0 *. Float.pi

let ir_scalar (z : complex) : Ir.scalar = Ir.complex z.re z.im

let ir_matrix (m : matrix) : Ir.matrix =
  Array.map (fun row -> Array.map ir_scalar row) m

let ir_vector (vector : complex array) : Ir.vector =
  Array.map ir_scalar vector

let c0 = complex_zero
let c1 = complex_one
let mscale alpha m = matrix_scale (complex alpha 0.0) m

let i2 = matrix_identity 2
let x0 = matrix_kron pauli_x i2
let y0 = matrix_kron pauli_y i2
let z0 = matrix_kron pauli_z i2
let x1 = matrix_kron i2 pauli_x
let y1 = matrix_kron i2 pauli_y
let z1 = matrix_kron i2 pauli_z
let xx = matrix_kron pauli_x pauli_x
let yy = matrix_kron pauli_y pauli_y
let zsum = matrix_add z0 z1
let exchange_pauli = matrix_add xx yy
let zero4 = matrix_zero 4 4

let half_x0 = mscale 0.5 x0
let half_y0 = mscale 0.5 y0
let half_x1 = mscale 0.5 x1
let half_y1 = mscale 0.5 y1
let half_delta = mscale 0.5 zsum
let half_exchange = mscale 0.5 exchange_pauli

let collect_qubits (program : Ashn.program) =
  let seen = Hashtbl.create 8 in
  let add name =
    if not (Hashtbl.mem seen name) then Hashtbl.add seen name ()
  in
  List.iter
    (fun (instruction : Ashn.instruction) ->
      match instruction with
      | Ashn.Single { qubit; _ } -> add qubit
      | Ashn.Idle { qubit; _ } -> add qubit
      | Ashn.Measure { qubits; _ } -> List.iter add qubits
      | Ashn.B _ | Ashn.AshN _ | Ashn.Barrier _ -> ())
    program.Ashn.instructions;
  Hashtbl.fold (fun name () acc -> name :: acc) seen []

let collect_pairs (program : Ashn.program) =
  let pairs = ref [] in
  List.iter
    (fun (instruction : Ashn.instruction) ->
      match instruction with
      | Ashn.B { qubits; _ } | Ashn.AshN { qubits; _ } ->
          if not (List.mem qubits !pairs) then pairs := qubits :: !pairs
      | _ -> ())
    program.Ashn.instructions;
  !pairs

let all_pairs (table : Ashn_calibration.table) =
  List.filter_map
    (fun name -> Ashn_calibration.find_pair_by_name table name)
    (Ashn_calibration.pair_names table)

let select_pair (table : Ashn_calibration.table) (program : Ashn.program) =
  let used_qubits = collect_qubits program in
  match collect_pairs program with
  | [ qubits ] -> Some (Ashn_calibration.pair table qubits)
  | _ :: _ :: _ ->
      input_error
        "AshN lowering: effective pair model supports only one configured AshN pair per program"
  | [] when used_qubits = [] -> None
  | [] ->
      let candidates =
        List.filter
          (fun (pair : Ashn_calibration.pair) ->
            let q0, q1 = pair.qubits in
            List.for_all (fun qubit -> qubit = q0 || qubit = q1) used_qubits)
          (all_pairs table)
      in
      (match candidates with
      | [ pair ] -> Some pair
      | [] ->
          input_error
            "AshN lowering: qubits used by the program are not contained in any calibrated AshN pair"
      | _ ->
          input_error
            "AshN lowering: used qubits match multiple calibrated AshN pairs; the effective pair model requires an unambiguous pair")

let validate_sample_dt sample_dt =
  if not (Float.is_finite sample_dt) || sample_dt <= 0.0 then
    input_error "AshN lowering: sample_dt must be finite and positive"

let time_points_of_schedule ~frame ~sample_dt ~resonance_ghz (schedule : Ashn_schedule.t) =
  let total = schedule.total_duration_ns in
  if total <= 0.0 then [| 0.0 |]
  else begin
    let carrier_period_ns = if resonance_ghz > 0.0 then 1.0 /. resonance_ghz else infinity in
    let dt_target =
      match frame with
      | Ashn_calibration.Rotating -> sample_dt
      | Ashn_calibration.Lab ->
          if sample_dt > carrier_period_ns /. 20.0 then
            input_error
              "AshN lowering: lab-frame sample_dt %.6g ns exceeds 1/20 of the carrier period %.6g ns"
              sample_dt carrier_period_ns;
          min sample_dt (carrier_period_ns /. 40.0)
    in
    let n = max 1 (int_of_float (ceil (total /. dt_target))) in
    let points = ref [ 0.0; total ] in
    let add point =
      if point > 0.0 && point < total then points := point :: !points
    in
    for i = 1 to n - 1 do
      add (total *. float i /. float n)
    done;
    let eps = 1e-7 in
    let add_transition point =
      add (point -. eps);
      add point;
      add (point +. eps)
    in
    List.iter
      (fun (block : Ashn_schedule.block) ->
        add_transition block.start_ns;
        add_transition block.end_ns;
        List.iter
          (fun (event : Ashn_schedule.event) ->
            add_transition event.start_ns;
            add_transition event.end_ns)
          block.events)
      schedule.blocks;
    let ordered =
      !points
      |> List.filter (fun point -> Float.is_finite point && point >= 0.0 && point <= total)
      |> List.sort_uniq compare
    in
    Array.of_list ordered
  end

type lowered_event =
  | Single of {
      start_ns : float;
      end_ns : float;
      side : int;
      phase_rad : float;
      waveform : Waveform.Envelope.t;
    }
  | Exchange of {
      start_ns : float;
      end_ns : float;
      model : Ashn_model.controls;
    }

let lowered_events table (pair : Ashn_calibration.pair) (schedule : Ashn_schedule.t) =
  let q0, q1 = pair.qubits in
  let side_of_qubit qubit =
    if qubit = q0 then 0
    else if qubit = q1 then 1
    else input_error "AshN lowering: qubit %S is not part of pair %S" qubit pair.name
  in
  List.filter_map
    (fun (event : Ashn_schedule.event) ->
      match event.kind with
      | Ashn_schedule.SinglePulse { gate; _ } ->
          let qubit =
            match event.channel with
            | Ashn_schedule.Qubit qubit -> qubit
            | Ashn_schedule.Pair _ ->
                input_error "AshN lowering: single-qubit pulse assigned to pair channel"
          in
          let side = side_of_qubit qubit in
          let calibration_qubit = Ashn_calibration.qubit table qubit in
          let envelope =
            match gate with
            | Ashn.PiHalf -> calibration_qubit.pi_half
            | Ashn.Pi -> calibration_qubit.pi
          in
          let waveform =
            Calibration_common.Envelope.to_waveform ~anharmonicity_ghz:0.0 envelope
          in
          let phase_rad = Option.value event.drive_phase_rad ~default:0.0 in
          Some
            (Single
               {
                 start_ns = event.start_ns;
                 end_ns = event.end_ns;
                 side;
                 phase_rad;
                 waveform;
               })
      | Ashn_schedule.Exchange { model; _ } ->
          Some
            (Exchange
               { start_ns = event.start_ns; end_ns = event.end_ns; model })
      | Ashn_schedule.PairDrive _ | Ashn_schedule.Idle | Ashn_schedule.Measure ->
          None)
    schedule.events

let active at ~start_ns ~end_ns =
  at >= start_ns && at < end_ns

let sample_drive_vectors ~(frame : Ashn_calibration.frame) ~carrier_angular
    (events : lowered_event list) (time_points : float array) =
  let count = Array.length time_points in
  let x0 = Array.make count 0.0
  and y0 = Array.make count 0.0
  and x1 = Array.make count 0.0
  and y1 = Array.make count 0.0
  and exchange = Array.make count 0.0
  and detuning = Array.make count 0.0
  in
  Array.iteri
    (fun index t ->
      let rot_x0 = ref 0.0
      and rot_y0 = ref 0.0
      and rot_x1 = ref 0.0
      and rot_y1 = ref 0.0
      and rot_exchange = ref 0.0
      and rot_detuning = ref 0.0
      in
      List.iter
        (fun (event : lowered_event) ->
          match event with
          | Single { start_ns; end_ns; side; phase_rad; waveform } ->
              if active t ~start_ns ~end_ns then begin
                let local = t -. start_ns in
                let sampled = Waveform.Envelope.samples waveform [| local |] in
                let sample : Ir.scalar = sampled.(0) in
                let cyclic = sample.re in
                let angular = two_pi *. cyclic in
                let cx = angular *. cos phase_rad in
                let cy = angular *. sin phase_rad in
                if side = 0 then begin
                  rot_x0 := !rot_x0 +. cx;
                  rot_y0 := !rot_y0 +. cy
                end
                else begin
                  rot_x1 := !rot_x1 +. cx;
                  rot_y1 := !rot_y1 +. cy
                end
              end
          | Exchange { start_ns; end_ns; model } ->
              if active t ~start_ns ~end_ns then begin
                rot_exchange := !rot_exchange +. model.exchange;
                rot_detuning := !rot_detuning +. model.detuning;
                rot_x0 := !rot_x0 +. model.omega1;
                rot_x1 := !rot_x1 +. model.omega2
              end)
        events;
      let rx0, ry0, rx1, ry1 =
        match frame with
        | Ashn_calibration.Rotating ->
            (!rot_x0, !rot_y0, !rot_x1, !rot_y1)
        | Ashn_calibration.Lab ->
            let theta = carrier_angular *. t in
            let c = cos theta and s = sin theta in
            ( (!rot_x0 *. c) -. (!rot_y0 *. s),
              (!rot_x0 *. s) +. (!rot_y0 *. c),
              (!rot_x1 *. c) -. (!rot_y1 *. s),
              (!rot_x1 *. s) +. (!rot_y1 *. c) )
      in
      x0.(index) <- rx0;
      y0.(index) <- ry0;
      x1.(index) <- rx1;
      y1.(index) <- ry1;
      exchange.(index) <- !rot_exchange;
      detuning.(index) <- !rot_detuning)
    time_points;
  (x0, y0, x1, y1, exchange, detuning)

let pair_projector_matrix ~pair_qubits ~measured ~bits =
  let q0, q1 = pair_qubits in
  let bit_for qubit =
    let rec search position = function
      | [] -> None
      | name :: rest ->
          if name = qubit then Some bits.[position] else search (position + 1) rest
    in
    search 0 measured
  in
  let q0_desired = bit_for q0 in
  let q1_desired = bit_for q1 in
  Array.init 4 (fun row ->
      Array.init 4 (fun column ->
          if row <> column then c0
          else
            let q0_bit = if row / 2 = 1 then '1' else '0' in
            let q1_bit = if row mod 2 = 1 then '1' else '0' in
            let matches =
              (match q0_desired with None -> true | Some bit -> bit = q0_bit)
              && (match q1_desired with None -> true | Some bit -> bit = q1_bit)
            in
            if matches then c1 else c0))
  |> ir_matrix

let compile ?frame ?sample_dt ?virtual_z_ops (table : Ashn_calibration.table)
    (program : Ashn.program) =
  if table.levels <> Ashn_model.supported_levels then
    input_error
      "AshN lowering: calibrated levels %d,%d are unsupported; the effective pair model is 2x2"
      (fst table.levels) (snd table.levels);
  let frame = Option.value frame ~default:table.frame in
  let default_sample_dt =
    match frame with
    | Ashn_calibration.Rotating -> 0.05
    | Ashn_calibration.Lab ->
        let period_ns = 1.0 /. match select_pair table program with Some pair -> pair.resonance_ghz | None -> 1.0 in
        min 0.05 (period_ns /. 400.0)
  in
  let sample_dt = Option.value sample_dt ~default:default_sample_dt in
  validate_sample_dt sample_dt;
  let schedule = Ashn_schedule.schedule ?virtual_z_ops program table in
  match select_pair table program with
  | None ->
      if schedule.measurement <> None then
        input_error
          "AshN lowering: terminal measurement has no active calibrated pair";
      { Ir.ops = [] }
  | Some pair ->
      let q0, q1 = pair.qubits in
      let measurement_qubits =
        match schedule.measurement with
        | None -> []
        | Some measurement -> measurement.qubits
      in
      List.iter
        (fun qubit ->
          if qubit <> q0 && qubit <> q1 then
            input_error
              "AshN lowering: measured qubit %S is not part of active pair %S (%s,%s)"
              qubit pair.name q0 q1)
        measurement_qubits;
      let carrier_angular = two_pi *. pair.resonance_ghz in
      let time_points =
        time_points_of_schedule ~frame ~sample_dt
          ~resonance_ghz:pair.resonance_ghz schedule
      in
      let static_hamiltonian =
        match frame with
        | Ashn_calibration.Rotating -> zero4
        | Ashn_calibration.Lab ->
            mscale (0.5 *. carrier_angular) zsum
      in
      let events = lowered_events table pair schedule in
      let x0, y0, x1, y1, exchange, detuning =
        sample_drive_vectors ~frame ~carrier_angular events time_points
      in
      let initial_state : complex array = [| c1; c0; c0; c0 |] in
      let builder = make_builder () in
      let evolution_index =
        add_op builder
          (evolve_op
             ~static_hamiltonian:(ir_matrix static_hamiltonian)
             ~drive_operators:
               [ ir_matrix half_x0;
                 ir_matrix half_y0;
                 ir_matrix half_x1;
                 ir_matrix half_y1;
                 ir_matrix half_exchange;
                 ir_matrix half_delta ]
             ~drive_samples:
               [ real_samples x0;
                 real_samples y0;
                 real_samples x1;
                 real_samples y1;
                 real_samples exchange;
                 real_samples detuning ]
             ~time_points ~initial_state:(ir_vector initial_state) ())
      in
      ignore
        (store_result builder ~label:evolution_label ~operand:evolution_index);
      (match schedule.measurement with
      | None -> ()
      | Some _measurement ->
          let width = List.length measurement_qubits in
          for outcome = 0 to (1 lsl width) - 1 do
            let bits = bitstring_of_int ~width outcome in
            let projector_index =
              literal_matrix builder
                (pair_projector_matrix ~pair_qubits:(q0, q1)
                   ~measured:measurement_qubits ~bits)
            in
            ignore
              (store_expectation builder ~state:evolution_index
                 ~operator:projector_index
                 ~label:
                   (measurement_outcome_label ~qubits:measurement_qubits ~bits))
          done);
      program_of_builder builder

let compile_compilation_program ?frame ?sample_dt ?virtual_z_ops
    (table : Ashn_calibration.table) (program : Compilation.program) =
  let ashn_program = Ashn.of_compilation_program program in
  compile ?frame ?sample_dt ?virtual_z_ops table ashn_program
