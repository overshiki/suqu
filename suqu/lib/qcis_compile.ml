(** QCIS v1 single-qubit compiler: calibration + schedule -> IR v1. *)

open Frontend

let evolution_label = "qcis_evolution"

let measurement_label ~qubit bit =
  Printf.sprintf "measurement_%s_%d" qubit bit

let two_pi = 2.0 *. Float.pi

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
            "QCIS line %d: CZ on coupler %S is not supported until multi-qubit \
             QCIS compilation"
            line coupler
      | Qcis.Gate { line; gate = _; qubit } ->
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
      gate : Qcis.gate;
      phase_rad : float;
    }
  | Idle_segment of { start_ns : float; duration_ns : float }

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

let envelope_for_gate (qubit : Calibration.qubit) = function
  | Qcis.X | Qcis.Y -> qubit.pi
  | Qcis.X2P | Qcis.X2M | Qcis.Y2P | Qcis.Y2M -> qubit.pi_half

let validate_sample_dt = function
  | None -> ()
  | Some dt ->
      if not (Float.is_finite dt) || dt <= 0.0 then
        input_error "QCIS sample_dt must be a positive finite number (got %g)" dt

let timeline ~frame ~qubit ~sample_dt segments =
  let carrier_ghz = qubit.Calibration.f01_ghz in
  let lab_period_limit = 1.0 /. (20.0 *. carrier_ghz) in
  (match sample_dt with
  | Some dt when frame = Calibration.Lab && dt > lab_period_limit ->
      input_error
        "QCIS lab-frame sample_dt %g needs at least 20 samples per carrier \
         period (got %.1f); use sample_dt <= %g or frame rotating"
        dt (1.0 /. (dt *. carrier_ghz)) lab_period_limit
  | _ -> ());
  let default_base =
    match frame with
    | Calibration.Rotating -> 0.05
    | Calibration.Lab -> min 0.05 lab_period_limit
  in
  let target_for ~has_gate duration_ns =
    match sample_dt with
    | Some dt -> dt
    | None ->
        let base = default_base in
        if has_gate then min base (duration_ns /. 20.0) else base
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
          let intervals =
            max 1 (int_of_float (Float.ceil (duration_ns /. dt -. 1.0e-12)))
          in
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
          let waveform =
            Calibration.envelope_to_waveform
              ~anharmonicity_ghz:qubit.Calibration.anharmonicity_ghz envelope
          in
          let dt = target_for ~has_gate:true duration_ns in
          let intervals =
            max 1 (int_of_float (Float.ceil (duration_ns /. dt -. 1.0e-12)))
          in
          let step = duration_ns /. float_of_int intervals in
          let local_times =
            Array.init (intervals + 1) (fun k ->
                if k = intervals then duration_ns
                else float_of_int k *. step)
          in
          let samples = Waveform.samples waveform local_times in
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
                    let in_phase =
                      (coefficient.re *. cos_phi) -. (coefficient.im *. sin_phi)
                    in
                    let quadrature =
                      (coefficient.re *. sin_phi) +. (coefficient.im *. cos_phi)
                    in
                    (0.5 *. in_phase, -0.5 *. quadrature)
                | Calibration.Lab ->
                    let theta = (omega *. t) +. phase in
                    let value =
                      (coefficient.re *. Float.cos theta)
                      -. (coefficient.im *. Float.sin theta)
                    in
                    (value, 0.0)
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

let projector_matrix ~dim ~level =
  Array.init dim (fun row ->
      Array.init dim (fun column ->
          Ir.real (if row = level && column = level then 1.0 else 0.0)))

let e0_vector ~dim =
  Array.init dim (fun i -> Ir.real (if i = 0 then 1.0 else 0.0))

let compile_single_mode ?frame ?sample_dt ?virtual_z_ops
    (model : Hamiltonian.t) (calibration : Calibration.table)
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
      let qubit = Calibration.qubit calibration qubit_name in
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
      let base = Hamiltonian.build ~store_intermediates:false model in
      let ops = ref [] in
      let add op =
        let index = List.length !ops in
        ops := op :: !ops;
        index
      in
      List.iter (fun op -> ignore (add op)) base.program.Ir.ops;
      let truncated_index = List.length !ops - 1 in
      let zero_duration = schedule.total_duration_ns <= 0.0 in
      if zero_duration then begin
        if not has_measurement then { Ir.ops = [] }
        else begin
          let identity =
            add
              (Ir.LiteralMatrix
                 {
                   matrix =
                     Array.init dim (fun i ->
                         Array.init dim (fun j ->
                             Ir.real (if i = j then 1.0 else 0.0)));
                 })
          in
          let state_index =
            add
              (Ir.ApplyMatrix
                 { operator = identity; vector = e0_vector ~dim })
          in
          ignore
            (add
               (Ir.StoreResult
                  { label = evolution_label; operand = state_index }));
          List.iter
            (fun measured_qubit ->
              let qubit =
                Calibration.qubit calibration measured_qubit
              in
              let operator_for_level level =
                let projector = projector_matrix ~dim ~level in
                ignore frame;
                add (Ir.LiteralMatrix { matrix = projector })
              in
              List.iter
                (fun level ->
                  let operator = operator_for_level level in
                  let expectation =
                    add
                      (Ir.Expectation
                         { state = state_index; operator })
                  in
                  ignore
                    (add
                       (Ir.StoreResult
                          {
                            label =
                              measurement_label ~qubit:qubit.name level;
                            operand = expectation;
                          })))
                [ 0; 1 ])
            measurements;
          { Ir.ops = List.rev !ops }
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
                (Ir.Evolve
                   {
                     static_hamiltonian = None;
                     static_hamiltonian_operand = Some static_rot;
                     drive_operators = [];
                     drive_operands;
                     drive_samples;
                     time_points;
                     initial_state = Some (e0_vector ~dim);
                     initial_state_operand = None;
                     collapse_operators = [];
                     collapse_operands = [];
                   })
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
                (Ir.Evolve
                   {
                     static_hamiltonian = None;
                     static_hamiltonian_operand = Some truncated_index;
                     drive_operators = [];
                     drive_operands;
                     drive_samples;
                     time_points;
                     initial_state = None;
                     initial_state_operand = None;
                     collapse_operators = [];
                     collapse_operands = [];
                   })
        in
        ignore
          (add
             (Ir.StoreResult
                { label = evolution_label; operand = evolve_index }));
        if has_measurement then begin
          List.iter
            (fun measured_qubit ->
              let qubit =
                Calibration.qubit calibration measured_qubit
              in
              List.iter
                (fun level ->
                  let operator =
                    add
                      (Ir.LiteralMatrix
                         { matrix = projector_matrix ~dim ~level })
                  in
                  let expectation =
                    add
                      (Ir.Expectation
                         { state = evolve_index; operator })
                  in
                  ignore
                    (add
                       (Ir.StoreResult
                          {
                            label =
                              measurement_label ~qubit:qubit.name level;
                            operand = expectation;
                          })))
                [ 0; 1 ])
            measurements
        end;
        { Ir.ops = List.rev !ops }
      end


let compile ?frame ?sample_dt ?virtual_z_ops (model : Hamiltonian.t)
    (calibration : Calibration.table) (program : Qcis.program) =
  validate_sample_dt sample_dt;
  match List.length model.nlevel with
  | 1 -> compile_single_mode ?frame ?sample_dt ?virtual_z_ops model calibration program
  | _ -> Qcis_multi.compile ?frame ?sample_dt ?virtual_z_ops model calibration program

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
      | Qcis.Gate { qubit; _ } | Qcis.Idle { qubit; _ } -> add qubit
      | Qcis.Measure { qubits; _ } -> List.iter add qubits
      | Qcis.Cz _ | Qcis.Barrier _ -> ())
    program.instructions;
  List.rev !names

let program_has_coupler (program : Qcis.program) =
  List.exists
    (function Qcis.Cz _ -> true | _ -> false)
    program.instructions

let compile_from_calibration ?frame ?sample_dt ?virtual_z_ops
    (calibration : Calibration.table) (program : Qcis.program) =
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
        let qubit = Calibration.qubit calibration qubit_name in
        let model = synthesize_model qubit in
        compile ?frame ?sample_dt ?virtual_z_ops model calibration program

