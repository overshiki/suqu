(** Product-space QCIS v1 LRU/RST/ERST lowering to IR v1.

    Each reset qubit is modeled as a calibrated sideband product space
    (qutrit coupled to a resonator or other calibrated mode); all reset qubits
    are lifted into one ordered tensor-product space carrying the
    [Qcis_sideband] drives and [Qcis_flux] flux modulation, and the whole
    program lowers to a single Lindblad [Evolve] operation. *)

open Frontend
open Qcis_lowering

let is_reset_program (program : Qcis.program) =
  List.exists
    (function Qcis.Lru _ | Qcis.Rst _ | Qcis.Erst _ -> true | _ -> false)
    program.Qcis.instructions

let reset_qubit_entries (program : Qcis.program) =
  let seen = Hashtbl.create 4 in
  let entries = ref [] in
  List.iter
    (fun (instruction : Qcis.instruction) ->
      match instruction with
      | Qcis.Lru { line; qubit }
      | Qcis.Rst { line; qubit }
      | Qcis.Erst { line; qubit } ->
          if not (Hashtbl.mem seen qubit) then begin
            Hashtbl.add seen qubit ();
            entries := (line, qubit) :: !entries
          end
      | _ -> ())
    program.Qcis.instructions;
  List.rev !entries

let reset_qubit_names (program : Qcis.program) =
  List.map snd (reset_qubit_entries program)

let validate_reset_program_scope (program : Qcis.program) =
  let reset_names = reset_qubit_names program in
  match reset_names with
  | [] -> ()
  | _ ->
      let is_reset_qubit qubit =
        List.exists (String.equal qubit) reset_names
      in
      let reset_list = String.concat ", " reset_names in
      List.iter
        (fun (instruction : Qcis.instruction) ->
          match instruction with
          | Qcis.Cz { line; coupler } ->
              input_error
                "QCIS line %d: LRU/RST product-space lowering does not \
                 support CZ on coupler %S"
                line coupler
          | Qcis.Cnot { line; control; target } ->
              input_error
                "QCIS line %d: LRU/RST product-space lowering does not \
                 support CNOT on qubits %S and %S"
                line control target
          | Qcis.Gate { line; gate; qubit } ->
              ignore qubit;
              input_error
                "QCIS line %d: ordinary gate %s is not modeled by the \
                 effective sideband product-space LRU/RST lowering"
                line (Qcis.Gate.name gate)
          | Qcis.Rotation { line; rotation = _; qubit = _ } ->
              input_error
                "QCIS line %d: ordinary rotation is not modeled by the \
                 effective sideband product-space LRU/RST lowering"
                line
          | Qcis.Lru _ | Qcis.Rst _ | Qcis.Erst _ -> ()
          | Qcis.Idle { line; qubit; duration_ns = _ }
          | Qcis.Virtual_z { line; qubit; phase = _ } ->
              if not (is_reset_qubit qubit) then
                input_error
                  "QCIS line %d: LRU/RST lowering allows idle/virtual-Z only \
                   on reset qubits [%s] (got %S)"
                  line reset_list qubit
          | Qcis.Measure { line; qubits } ->
              List.iter
                (fun qubit ->
                  if not (is_reset_qubit qubit) then
                    input_error
                      "QCIS line %d: LRU/RST lowering terminal measurement \
                       qubit %S is not one of the reset qubits [%s]"
                      line qubit reset_list)
                qubits
          | Qcis.Barrier _ -> ())
        program.Qcis.instructions

let ir_matrix_of_linalg (matrix : Linalg.matrix) =
  Array.map
    (fun row ->
      Array.map (fun (value : Linalg.complex) -> Ir.complex value.re value.im)
        row)
    matrix

let reset_event_qubit (event : Pulse_schedule.event) =
  match event.channel with
  | Pulse_schedule.Qubit name -> name
  | Pulse_schedule.Coupler _ | Pulse_schedule.Readout _ ->
      input_error "QCIS line %d: reset event is not on a qubit channel"
        event.line

let reset_pulses_for_event (product : Qcis_sideband.product)
    (event : Pulse_schedule.event) =
  let qubit_name = reset_event_qubit event in
  let pq = Qcis_sideband.product_qubit product qubit_name in
  match event.kind with
  | Pulse_schedule.Lru -> [ Qcis_sideband.lru_pulse pq.pq_model ]
  | Pulse_schedule.Rst -> Qcis_sideband.rst_pulses pq.pq_model
  | Pulse_schedule.Erst -> [ Qcis_sideband.erst_pulse pq.pq_model ]
  | Pulse_schedule.Idle
  | Pulse_schedule.Virtual_z _
  | Pulse_schedule.Measure
  | Pulse_schedule.Gate _
  | Pulse_schedule.Flux ->
      []

let build_reset_time_points ?sample_dt (schedule : Pulse_schedule.t)
    (product : Qcis_sideband.product) =
  let time_points_rev = ref [] in
  let last_time = ref None in
  let push_time time_ns =
    if not (Float.is_finite time_ns) then
      input_error "LRU/RST product-space time point must be finite (got %g)"
        time_ns;
    match !last_time with
    | None ->
        time_points_rev := [ time_ns ];
        last_time := Some time_ns
    | Some previous ->
        let tolerance = 1.0e-12 *. Float.max 1.0 (Float.max (abs_float previous) (abs_float time_ns)) in
        if time_ns < previous -. tolerance then
          input_error
            "LRU/RST product-space time points are not strictly increasing at %g ns after %g ns"
            time_ns previous
        else if time_ns > previous +. tolerance then begin
          time_points_rev := time_ns :: !time_points_rev;
          last_time := Some time_ns
        end
  in
  let drive_specs = ref [] in
  List.iter
    (fun (block : Pulse_schedule.block) ->
      if block.duration_ns > 0.0 then
        List.iter
          (fun (event : Pulse_schedule.event) ->
            match event.kind with
            | Pulse_schedule.Lru
            | Pulse_schedule.Rst
            | Pulse_schedule.Erst ->
                let qubit_name = reset_event_qubit event in
                let pulses = reset_pulses_for_event product event in
                if pulses <> [] then begin
                  let local_times, _ =
                    Qcis_sideband.sample_pulses ?sample_dt pulses
                  in
                  Array.iter
                    (fun local -> push_time (event.start_ns +. local))
                    local_times;
                  List.iter
                    (fun (pulse : Qcis_sideband.pulse) ->
                      drive_specs :=
                        ( qubit_name,
                          pulse,
                          event.start_ns +. pulse.start_ns )
                        :: !drive_specs)
                    pulses
                end
            | Pulse_schedule.Idle ->
                let dt =
                  match sample_dt with
                  | Some dt -> dt
                  | None -> Qcis_sideband.default_sample_dt
                in
                let intervals =
                  Qcis_lowering.grid_intervals ~dt
                    ~duration_ns:event.pulse_duration_ns
                in
                for index = 0 to intervals do
                  let fraction =
                    float_of_int index /. float_of_int intervals
                  in
                  push_time
                    (event.start_ns +. (event.pulse_duration_ns *. fraction))
                done
            | Pulse_schedule.Virtual_z _
            | Pulse_schedule.Measure
            | Pulse_schedule.Gate _
            | Pulse_schedule.Flux -> ())
          block.events)
    schedule.blocks;
  if !time_points_rev = [] then
    input_error "LRU/RST program produced no evolution time points";
  let time_points = Array.of_list (List.rev !time_points_rev) in
  let drive_specs = List.rev !drive_specs in
  (time_points, drive_specs)

let sample_pulse_on_global_grid pulse global_start time_points =
  let count = Array.length time_points in
  let values = Array.make count 0.0 in
  let tolerance = 1.0e-9 *. Float.max 1.0 pulse.Qcis_sideband.duration_ns in
  let indices = ref [] in
  Array.iteri
    (fun index time_ns ->
      let local = time_ns -. global_start in
      if local >= 0.0 -. tolerance && local <= pulse.duration_ns +. tolerance then
        indices := (index, Float.max 0.0 (Float.min pulse.duration_ns local)) :: !indices)
    time_points;
  let indices = List.rev !indices in
  if indices <> [] then begin
    let local_times = Array.of_list (List.map snd indices) in
    let sampled = Qcis_sideband.sample_pulse pulse local_times in
    List.iteri
      (fun offset (index, _) -> values.(index) <- sampled.(offset))
      indices
  end;
  values

(* Compile without a circuit JSON: a program with LRU/RST only needs a model
   whose mode count covers the reset qubits' calibrated modes. *)
let synthesize_model (calibration : Calibration.Table.t)
    (program : Qcis.program) =
  let max_mode =
    List.fold_left
      (fun current name ->
        match Calibration.Table.find_qubit calibration name with
        | Some qubit -> Int.max current qubit.mode
        | None -> current)
      0 (reset_qubit_names program)
  in
  let mode_count = Int.max 1 (max_mode + 1) in
  {
    Hamiltonian.nlevel = List.init mode_count (fun _ -> 3);
    charges = Array.make mode_count 0.0;
    ec = Array.init mode_count (fun _ -> Array.make mode_count 1.0);
    el = Array.init mode_count (fun _ -> Array.make mode_count 0.0);
    ej = Array.init mode_count (fun _ -> Array.make mode_count 0.0);
  }

let compile ?frame ?sample_dt ?virtual_z_ops
    (model : Hamiltonian.t) (calibration : Calibration.Table.t)
    (program : Qcis.program) =
  validate_reset_program_scope program;
  validate_sample_dt sample_dt;
  let effective_frame = Option.value frame ~default:calibration.frame in
  (match effective_frame with
  | Calibration.Rotating -> ()
  | Calibration.Lab ->
      input_error
        "LRU/RST product-space lowering uses the effective RWA interaction \
         frame; frame=lab is not supported");
  let reset_entries = reset_qubit_entries program in
  if reset_entries = [] then
    input_error "LRU/RST product-space lowering requires an LRU/RST target";
  let reset_count = List.length reset_entries in
  if reset_count > Qcis_sideband.max_product_qubits then begin
    let line, _ = List.nth reset_entries Qcis_sideband.max_product_qubits in
    input_error
      "QCIS line %d: LRU/RST product-space model supports at most %d qubits \
       (got %d)"
      line Qcis_sideband.max_product_qubits reset_count
  end;
  let mode_count = List.length model.nlevel in
  let seen_modes = Hashtbl.create 4 in
  let entries_with_models =
    List.map
      (fun (line, name) ->
        let qubit =
          match Calibration.Table.find_qubit calibration name with
          | Some qubit -> qubit
          | None ->
              input_error
                "QCIS line %d: LRU/RST lowering requires calibrated qubit %S \
                 (uncalibrated mode)"
                line name
        in
        if qubit.mode < 0 || qubit.mode >= mode_count then begin
          input_error
            "QCIS line %d: LRU/RST lowering qubit %S uses uncalibrated mode \
             %d (circuit model has %d modes)"
            line name qubit.mode mode_count
        end;
        (match Hashtbl.find_opt seen_modes qubit.mode with
        | Some other ->
            input_error
              "QCIS line %d: LRU/RST product-space model assigns mode %d to \
               both %S and %S"
              line qubit.mode other name
        | None -> Hashtbl.add seen_modes qubit.mode name);
        let sideband : Qcis_sideband.t =
          try Qcis_sideband.create qubit
          with Frontend.Input_error message ->
            input_error "QCIS line %d: %s" line message
        in
        (line, name, sideband))
      reset_entries
  in
  ignore
    (List.fold_left
       (fun total_dim (line, name, (sideband : Qcis_sideband.t)) ->
         if total_dim > Qcis_sideband.max_product_dim / sideband.dim then begin
           input_error
             "QCIS line %d: LRU/RST product-space dimension for %d qubits \
              exceeds supported limit %d (qubit %S contributes 3 * %d = %d \
              levels)"
             line reset_count Qcis_sideband.max_product_dim name
             sideband.levels sideband.dim
         end;
         total_dim * sideband.dim)
       1 entries_with_models);
  let product =
    Qcis_sideband.create_product calibration (List.map snd reset_entries)
  in
  let schedule =
    Pulse_schedule.schedule ?virtual_z_ops program calibration
  in
  let time_points, drive_specs =
    build_reset_time_points ?sample_dt schedule product
  in
  let flux_qubits =
    List.filter
      (fun (qubit : Qcis_sideband.product_qubit) -> qubit.pq_flux <> None)
      product.p_qubits
  in
  let drive_operators, drive_samples =
    if flux_qubits = [] then
      let drive_operators =
        List.map
          (fun (qubit_name, (pulse : Qcis_sideband.pulse), _) ->
            ir_matrix_of_linalg
              (Qcis_sideband.product_coupling_operator product
                 ~qubit:qubit_name ~kind:pulse.kind pulse.sideband))
          drive_specs
      in
      let drive_samples =
        List.map
          (fun (_, (pulse : Qcis_sideband.pulse), global_start) ->
            let values =
              sample_pulse_on_global_grid pulse global_start time_points
            in
            Array.to_list (Array.map Ir.real values))
          drive_specs
      in
      (drive_operators, drive_samples)
    else begin
      let rwa_specs =
        List.filter
          (fun (qubit_name, _, _) ->
            match
              List.find_opt
                (fun (slot : Qcis_sideband.product_qubit) ->
                  String.equal slot.pq_name qubit_name)
                product.p_qubits
            with
            | Some slot -> slot.pq_flux = None
            | None -> false)
          drive_specs
      in
      let rwa_operators =
        List.map
          (fun (qubit_name, (pulse : Qcis_sideband.pulse), _) ->
            ir_matrix_of_linalg
              (Qcis_sideband.product_coupling_operator product
                 ~qubit:qubit_name ~kind:pulse.kind pulse.sideband))
          rwa_specs
      in
      let rwa_samples =
        List.map
          (fun (_, (pulse : Qcis_sideband.pulse), global_start) ->
            let values =
              sample_pulse_on_global_grid pulse global_start time_points
            in
            Array.to_list (Array.map Ir.real values))
          rwa_specs
      in
      let count = Array.length time_points in
      let flux_operators =
        List.concat_map
          (fun (slot : Qcis_sideband.product_qubit) ->
            match slot.pq_flux with
            | None -> []
            | Some (flux : Qcis_flux.t) ->
                let product_slot =
                  Qcis_sideband.product_slot product slot.pq_name
                in
                let pulse_entries =
                  List.filter
                    (fun (qubit_name, _, _) ->
                      String.equal qubit_name slot.pq_name)
                    drive_specs
                in
                let params =
                  Array.make 4 (Array.make count 0.0)
                  |> Array.map (fun row ->
                         Array.copy row)
                in
                List.iter
                  (fun (_, (pulse : Qcis_sideband.pulse), global_start) ->
                    let tolerance =
                      1.0e-9 *. Float.max 1.0 pulse.duration_ns
                    in
                    let indices = ref [] in
                    Array.iteri
                      (fun index time_ns ->
                        let local = time_ns -. global_start in
                        if
                          local >= 0.0 -. tolerance
                          && local <= pulse.duration_ns +. tolerance
                        then
                          indices :=
                            ( index,
                              Float.max 0.0
                                (Float.min pulse.duration_ns local) )
                            :: !indices)
                      time_points;
                    let indices = List.rev !indices in
                    if indices <> [] then begin
                      let local_times =
                        Array.of_list (List.map snd indices)
                      in
                      let envelopes =
                        Qcis_sideband.sample_pulse pulse local_times
                      in
                      List.iteri
                        (fun offset (index, local_time) ->
                          let envelope = envelopes.(offset) in
                          let phi =
                            flux.Qcis_flux.flux_bias_phi0
                            +. (flux.Qcis_flux.modulation_amplitude_phi0
                              *. envelope
                              *. cos
                                   (2.0 *. Float.pi
                                  *. pulse.sideband.frequency_ghz
                                  *. local_time))
                          in
                          let deltas =
                            Qcis_flux.coefficient_deltas flux
                              ~phi_phi0:phi
                          in
                          for parameter = 0 to 3 do
                            params.(parameter).(index) <-
                              params.(parameter).(index)
                              +. deltas.(parameter)
                          done)
                        indices
                    end)
                  pulse_entries;
                List.init 4 (fun parameter ->
                    let local_operator =
                      List.nth flux.Qcis_flux.flux_operators parameter
                    in
                    let operator =
                      ir_matrix_of_linalg
                        (Qcis_sideband.embed_local_operator product
                           product_slot local_operator)
                    in
                    let samples =
                      Array.to_list
                        (Array.map Ir.real params.(parameter))
                    in
                    (operator, samples)))
          product.p_qubits
      in
      let flux_operators, flux_samples =
        List.split flux_operators
      in
      ( rwa_operators @ flux_operators,
        rwa_samples @ flux_samples )
    end
  in
  let dim = product.p_dim in
  let initial_state =
    Array.init dim (fun index -> if index = 0 then Ir.real 1.0 else Ir.real 0.0)
  in
  let builder = Ir_emit.make_builder () in
  let evolve_index =
    Ir_emit.add_op builder
      (Ir_emit.evolve_op
         ~static_hamiltonian:
           (ir_matrix_of_linalg product.p_static_hamiltonian)
         ~drive_operators ~drive_samples
         ~collapse_operators:
           (List.map ir_matrix_of_linalg product.p_collapse_operators)
         ~time_points ~initial_state ())
  in
  ignore (Ir_emit.store_result builder ~label:evolution_label ~operand:evolve_index);
  Ir_emit.program_of_builder builder
