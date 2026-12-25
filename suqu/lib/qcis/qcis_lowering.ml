(** Shared QCIS lowering helpers: sampling checks, pulse grids, drive
    quadrature/carrier transforms, measurement outcome enumeration and base
    program setup used by both compact single-mode and general multi-mode
    lowering. *)

open Ir_emit

module type S = sig
  val compile :
    ?frame:Calibration.frame ->
    ?sample_dt:float ->
    ?virtual_z_ops:Pulse_schedule.virtual_z_op list ->
    Hamiltonian.t ->
    Calibration.Table.t ->
    Qcis.program ->
    Ir.program

  val synthesize_model :
    Calibration.Table.t -> Qcis.program -> Hamiltonian.t
end

let evolution_label = "qcis_evolution"

let two_pi = 2.0 *. Float.pi

(* Calibration-only transmon parameters for one qubit: Ec from the negative
   anharmonicity, Ej = (2*pi*f01 + Ec)^2 / (8 Ec). *)
let transmon_ec_ej (qubit : Calibration.qubit) =
  let anharmonicity = qubit.anharmonicity_ghz in
  if not (Float.is_finite anharmonicity) || anharmonicity >= 0.0 then
    Frontend.input_error
      "qubit %s has anharmonicity_ghz %g; a negative finite anharmonicity is \
       required to synthesize a transmon model from calibration only"
      qubit.name anharmonicity;
  let ec = -.two_pi *. anharmonicity in
  let harmonic = two_pi *. qubit.f01_ghz in
  if
    not (Float.is_finite harmonic)
    || not (Float.is_finite ec)
    || harmonic +. ec <= 0.0
  then
    Frontend.input_error "qubit %s has invalid f01_ghz %g" qubit.name
      qubit.f01_ghz;
  let ej = (harmonic +. ec) *. (harmonic +. ec) /. (8.0 *. ec) in
  (ec, ej)

let validate_sample_dt = function
  | None -> ()
  | Some dt ->
      if not (Float.is_finite dt) || dt <= 0.0 then
        Frontend.input_error
          "QCIS sample_dt must be a positive finite number (got %g)" dt

let envelope_for_gate (qubit : Calibration.qubit) = function
  | Qcis.Gate.X | Qcis.Gate.Y | Qcis.Gate.XY _ -> qubit.pi
  | Qcis.Gate.X2P | Qcis.Gate.X2M | Qcis.Gate.Y2P | Qcis.Gate.Y2M | Qcis.Gate.XY2P _ | Qcis.Gate.XY2M _ ->
      qubit.pi_half

let lab_period_limit (qubit : Calibration.qubit) =
  1.0 /. (20.0 *. qubit.f01_ghz)

let validate_lab_sampling ~sample_dt ~(frame : Calibration.frame) ~qubits =
  match sample_dt with
  | Some dt when frame = Calibration.Lab ->
      List.iter
        (fun (name, (qubit : Calibration.qubit)) ->
          let limit = lab_period_limit qubit in
          if dt > limit then
            match name with
            | None ->
                Frontend.input_error
                  "QCIS lab-frame sample_dt %g needs at least 20 samples per \
                   carrier period (got %.1f); use sample_dt <= %g or frame \
                   rotating"
                  dt (1.0 /. (dt *. qubit.f01_ghz)) limit
            | Some name ->
                Frontend.input_error
                  "QCIS lab-frame sample_dt %g needs at least 20 samples per \
                   carrier period for %s (got %.1f); use sample_dt <= %g or \
                   frame rotating"
                  dt name (1.0 /. (dt *. qubit.f01_ghz)) limit)
        qubits
  | _ -> ()

let base_dt ~(frame : Calibration.frame) ~(qubits : Calibration.qubit list) =
  match frame with
  | Calibration.Rotating -> 0.05
  | Calibration.Lab ->
      List.fold_left
        (fun current qubit -> min current (lab_period_limit qubit))
        0.05 qubits

let block_dt ~sample_dt ~frame ~qubits ~has_gate ~duration_ns =
  match sample_dt with
  | Some dt -> dt
  | None ->
      let base = base_dt ~frame ~qubits in
      if has_gate then min base (duration_ns /. 20.0) else base

let grid_intervals ~dt ~duration_ns =
  max 1
    (int_of_float (Float.ceil (duration_ns /. dt -. 1.0e-12)))

let waveform_samples ~anharmonicity_ghz
    (envelope : Calibration_common.Envelope.t) times =
  let waveform = Calibration_common.Envelope.to_waveform ~anharmonicity_ghz envelope in
  Waveform.Envelope.samples waveform times

let rotating_quadratures ~cos_phase ~sin_phase
    (coefficient : Ir.scalar) =
  let in_phase =
    (coefficient.re *. cos_phase) -. (coefficient.im *. sin_phase)
  in
  let quadrature =
    (coefficient.re *. sin_phase) +. (coefficient.im *. cos_phase)
  in
  (0.5 *. in_phase, -0.5 *. quadrature)

let lab_drive_value ~omega ~time ~phase (coefficient : Ir.scalar) =
  let theta = (omega *. time) +. phase in
  (coefficient.re *. Float.cos theta) -. (coefficient.im *. Float.sin theta)

let iter_measurement_outcomes ~qubits f =
  let width = List.length qubits in
  let count = 1 lsl width in
  for outcome = 0 to count - 1 do
    f (Ir_emit.bitstring_of_int ~width outcome)
  done

let emit_single_qubit_measurements builder ~state_index ~dim ~qubit_names =
  List.iter
    (fun qubit_name ->
      List.iter
        (fun level ->
          let operator = literal_matrix builder (projector_matrix ~dim ~level) in
          ignore
            (store_expectation builder ~state:state_index ~operator
               ~label:
                 (Ir_emit.measurement_label ~qubit:qubit_name ~bit:level)))
        [ 0; 1 ])
    qubit_names

let reject_reset_lowering (program : Qcis.program) =
  List.iter
    (function
      | Qcis.Lru { line; qubit } ->
          Frontend.input_error
            "QCIS line %d: LRU on qubit %S is only supported by the \
             single-qubit product-space Lindblad lowering, not multi-mode \
             lowering"
            line qubit
      | Qcis.Rst { line; qubit } ->
          Frontend.input_error
            "QCIS line %d: RST on qubit %S is only supported by the \
             single-qubit product-space Lindblad lowering, not multi-mode \
             lowering"
            line qubit
      | Qcis.Erst { line; qubit } ->
          Frontend.input_error
            "QCIS line %d: ERST on qubit %S is only supported by the \
             single-qubit product-space Lindblad lowering, not multi-mode \
             lowering"
            line qubit
      | _ -> ())
    program.Qcis.instructions

let start_program (model : Hamiltonian.t) =
  let base = Hamiltonian.build ~store_intermediates:false model in
  let builder = make_builder () in
  append_program builder base.program;
  (builder, base, count builder - 1)
