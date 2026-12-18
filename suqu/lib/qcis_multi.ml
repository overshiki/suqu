(** Multi-mode QCIS v1 lowering to IR v1.

    The coupled multi-mode Hamiltonian comes from [Hamiltonian.build].  The
    rotating frame is the tensor product of per-mode local eigenbases embedded
    with [KroneckerProduct]; per-mode number shifts and quadrature drives are
    the corresponding Kronecker-embedded transformed local operators.  A
    calibrated CZ flux pulse acts through the derivative of the Hamiltonian
    with respect to the Ej entries that belong to the coupler's target mode,
    including pair-Ej terms. *)

let two_pi = 2.0 *. Float.pi
let flux_to_model_units = two_pi
let rotating_default_dt = 0.05

type builder = { mutable ops_rev : Ir.op list; mutable count : int }

let make_builder () = { ops_rev = []; count = 0 }

let add_op builder operation =
  let index = builder.count in
  builder.ops_rev <- operation :: builder.ops_rev;
  builder.count <- index + 1;
  index

let append_program builder (program : Ir.program) =
  List.iter (fun operation -> ignore (add_op builder operation)) program.Ir.ops

let builder_program builder = { Ir.ops = List.rev builder.ops_rev }

let scale_op builder operand factor = add_op builder (Ir.Scale { operand; factor })

let real_scale builder operand factor = scale_op builder operand (Ir.real factor)

let matmul builder operands = add_op builder (Ir.Matmul { operands })

let add_many builder operands = add_op builder (Ir.Add { operands })

let input_error fmt = Printf.ksprintf (fun message -> raise (Frontend.Input_error message)) fmt

let measurement_label ~qubit bit = Printf.sprintf "measurement_%s_%d" qubit bit

let measurement_outcome_label ~qubits ~bits =
  match qubits with
  | [ qubit ] ->
      let bit = if bits = "1" then 1 else 0 in
      measurement_label ~qubit bit
  | _ -> Printf.sprintf "measurement_%s_%s" (String.concat "_" qubits) bits

let bitstring_of_int ~width value =
  String.init width (fun position ->
      let bit = (value lsr (width - 1 - position)) land 1 in
      if bit = 1 then '1' else '0')

let used_names (program : Qcis.program) =
  let qubit_seen = Hashtbl.create 16 in
  let coupler_seen = Hashtbl.create 16 in
  let qubits = ref [] and couplers = ref [] in
  let add_qubit name =
    if not (Hashtbl.mem qubit_seen name) then begin
      Hashtbl.add qubit_seen name ();
      qubits := name :: !qubits
    end
  in
  let add_coupler name =
    if not (Hashtbl.mem coupler_seen name) then begin
      Hashtbl.add coupler_seen name ();
      couplers := name :: !couplers
    end
  in
  List.iter
    (fun (instruction : Qcis.instruction) ->
      match instruction with
      | Qcis.Gate { qubit; _ } | Qcis.Idle { qubit; _ } -> add_qubit qubit
      | Qcis.Measure { qubits = measured; _ } -> List.iter add_qubit measured
      | Qcis.Cz { coupler; _ } -> add_coupler coupler
      | Qcis.Barrier _ -> ())
    program.Qcis.instructions;
  (List.rev !qubits, List.rev !couplers)

let gated_qubits (program : Qcis.program) =
  let seen = Hashtbl.create 8 in
  let names = ref [] in
  List.iter
    (function
      | Qcis.Gate { qubit; _ } when not (Hashtbl.mem seen qubit) ->
          Hashtbl.add seen qubit ();
          names := qubit :: !names
      | _ -> ())
    program.Qcis.instructions;
  List.rev !names

let cz_couplers (program : Qcis.program) =
  let seen = Hashtbl.create 8 in
  let names = ref [] in
  List.iter
    (function
      | Qcis.Cz { coupler; _ } when not (Hashtbl.mem seen coupler) ->
          Hashtbl.add seen coupler ();
          names := coupler :: !names
      | _ -> ())
    program.Qcis.instructions;
  List.rev !names

let validate_sample_dt = function
  | None -> ()
  | Some dt ->
      if not (Float.is_finite dt) || dt <= 0.0 then
        input_error "QCIS sample_dt must be a positive finite number (got %g)" dt

let envelope_for_gate (qubit : Calibration.qubit) = function
  | Qcis.X | Qcis.Y -> qubit.pi
  | Qcis.X2P | Qcis.X2M | Qcis.Y2P | Qcis.Y2M -> qubit.pi_half

let validate_multi_inputs ~(model : Hamiltonian.t) (calibration : Calibration.table)
    (program : Qcis.program) (schedule : Pulse_schedule.t) =
  let mode_count = List.length model.nlevel in
  let mode_dim mode =
    if mode < 0 || mode >= mode_count then
      input_error "calibration maps to mode %d but the circuit has %d modes" mode
        mode_count;
    List.nth model.nlevel mode
  in
  let used_qubits, used_couplers = used_names program in
  let qubit_modes = Hashtbl.create 16 in
  List.iter
    (fun name ->
      let qubit = Calibration.qubit calibration name in
      let dim = mode_dim qubit.mode in
      (match Hashtbl.find_opt qubit_modes qubit.mode with
      | Some other when other <> name ->
          input_error
            "calibration maps both %s and %s to mode %d; one qubit per mode \
             is required for multi-qubit QCIS"
            other name qubit.mode
      | _ -> Hashtbl.replace qubit_modes qubit.mode name);
      let has_gate =
        List.exists
          (function
            | Qcis.Gate { qubit = target; _ } -> target = name
            | _ -> false)
          program.Qcis.instructions
      in
      let is_measured = List.mem name schedule.Pulse_schedule.measurements in
      if (has_gate || is_measured) && dim < 2 then
        input_error
          "qubit %s is assigned to mode %d with only %d levels; at least two \
           levels are required for gates and measurement"
          name qubit.mode dim)
    used_qubits;
  List.iter
    (fun name ->
      let coupler = Calibration.coupler calibration name in
      ignore (mode_dim coupler.target_mode);
      let left, right = coupler.qubits in
      let left_qubit = Calibration.qubit calibration left in
      let right_qubit = Calibration.qubit calibration right in
      ignore (mode_dim left_qubit.mode);
      ignore (mode_dim right_qubit.mode);
      if left_qubit.mode = right_qubit.mode then
        input_error "coupler %s connects qubits %s and %s in the same mode %d"
          coupler.name left right left_qubit.mode)
    used_couplers;
  List.iter
    (fun name ->
      let qubit = Calibration.qubit calibration name in
      let dim = mode_dim qubit.mode in
      if dim < 2 then
        input_error
          "measured qubit %s is assigned to mode %d with only %d levels; at \
           least two levels are required for measurement"
          name qubit.mode dim)
    schedule.Pulse_schedule.measurements;
  (*(* Channel synchronization invariants: every event starts with its block,
     ends inside its block, and the block duration is the maximum event
    duration. *) *)
  List.iter
    (fun (block : Pulse_schedule.block) ->
      let expected_end = block.start_ns +. block.duration_ns in
      if
        abs_float (block.end_ns -. expected_end) > 1e-9
        || block.duration_ns < 0.0
      then
        input_error "schedule block %d has inconsistent start/end/duration"
          block.index;
      let max_end = ref block.start_ns in
      List.iter
        (fun (event : Pulse_schedule.event) ->
          if abs_float (event.start_ns -. block.start_ns) > 1e-9 then
            input_error
              "schedule block %d event on line %d is not synchronized with the \
               block start"
              block.index event.line;
          if abs_float (event.end_ns -. event.start_ns -. event.pulse_duration_ns) > 1e-9
          then
            input_error
              "schedule block %d event on line %d has inconsistent duration"
              block.index event.line;
          if event.end_ns > expected_end +. 1e-9 then
            input_error
              "schedule block %d event on line %d extends past the block end"
              block.index event.line;
          if event.end_ns > !max_end then max_end := event.end_ns)
        block.events;
      if
        block.duration_ns > 0.0
        && abs_float (!max_end -. expected_end) > 1e-8
      then
        input_error
          "schedule block %d duration %.12g does not match the longest event \
           end %.12g"
          block.index block.duration_ns (!max_end -. block.start_ns))
    schedule.Pulse_schedule.blocks

(* -------------------------------------------------------------------------- *)
(* Multi-mode IR construction                                                 *)
(* -------------------------------------------------------------------------- *)

type mode_basis = { dim : int; v : int; vdag : int }

let kron builder operands =
  match operands with
  | [] -> input_error "KroneckerProduct requires at least one operand"
  | [ single ] -> single
  | _ -> add_op builder (Ir.KroneckerProduct { operands })

let identity_factor builder dim = add_op builder (Ir.Identity { nlevel = [ dim ] })

let embed_local builder (bases : mode_basis list) target_index local_operator =
  let operands =
    List.mapi
      (fun index basis ->
        if index = target_index then local_operator
        else identity_factor builder basis.dim)
      bases
  in
  kron builder operands

let append_mode_basis builder (model : Hamiltonian.t) (phi_scale : float array)
    mode =
  let dim = List.nth model.nlevel mode in
  let local_ws = dim + 8 in
  let ec = model.ec.(mode).(mode) in
  let el = model.el.(mode).(mode) in
  let ej = model.ej.(mode).(mode) in
  let harmonic = sqrt (8.0 *. ec *. (el +. ej)) in
  if not (Float.is_finite harmonic) || harmonic <= 0.0 then
    input_error "mode %d does not define a valid harmonic coefficient" mode;
  let number =
    add_op builder
      (Ir.BuildOperator
         { kind = Ir.Number; nlevel = [ local_ws ]; qubit_index = 0 })
  in
  let phase =
    add_op builder
      (Ir.BuildOperator
         { kind = Ir.Phase; nlevel = [ local_ws ]; qubit_index = 0 })
  in
  let scaled = real_scale builder phase phi_scale.(mode) in
  let power2 = matmul builder [ scaled; scaled ] in
  let power4 = matmul builder [ power2; power2 ] in
  let power6 = matmul builder [ power4; power2 ] in
  let power8 = matmul builder [ power4; power4 ] in
  let terms =
    [
      real_scale builder number harmonic;
      real_scale builder power4 (-.ej /. 24.0);
      real_scale builder power6 (ej /. 720.0);
      real_scale builder power8 (-.ej /. 40320.0);
    ]
  in
  let local_hamiltonian = add_many builder terms in
  let truncated =
    add_op builder
      (Ir.Truncate
         {
           operand = local_hamiltonian;
           old_nlevel = [ local_ws ];
           new_nlevel = [ dim ];
         })
  in
  let spectrum = add_op builder (Ir.DiagonalizeOperand { matrix = truncated }) in
  let v = add_op builder (Ir.Eigenvectors { spectrum }) in
  let vdag = add_op builder (Ir.Adjoint { operand = v }) in
  { dim; v; vdag }

let append_flux_derivative builder (model : Hamiltonian.t)
    (workspace_nlevel : int list) (phi_scale : float array) target_mode =
  let mode_count = List.length model.nlevel in
  let ns_scale mode =
    let ec = model.ec.(mode).(mode)
    and el = model.el.(mode).(mode)
    and ej = model.ej.(mode).(mode) in
    ((el +. ej) /. (2.0 *. ec)) ** 0.25
  in
  let denominator mode =
    model.el.(mode).(mode) +. model.ej.(mode).(mode)
  in
  let phase_cache = Hashtbl.create 16 in
  let scaled_phase mode =
    match Hashtbl.find_opt phase_cache mode with
    | Some index -> index
    | None ->
        let raw =
          add_op builder
            (Ir.BuildOperator
               {
                 kind = Ir.Phase;
                 nlevel = workspace_nlevel;
                 qubit_index = mode;
               })
        in
        let scaled = real_scale builder raw phi_scale.(mode) in
        Hashtbl.add phase_cache mode scaled;
        scaled
  in
  let charge_cache = Hashtbl.create 16 in
  let charge_operator mode =
    match Hashtbl.find_opt charge_cache mode with
    | Some index -> index
    | None ->
        let raw =
          add_op builder
            (Ir.BuildOperator
               {
                 kind = Ir.Charge;
                 nlevel = workspace_nlevel;
                 qubit_index = mode;
               })
        in
        Hashtbl.add charge_cache mode raw;
        raw
  in
  let powers index =
    let power2 = matmul builder [ index; index ] in
    let power4 = matmul builder [ power2; power2 ] in
    let power6 = matmul builder [ power4; power2 ] in
    let power8 = matmul builder [ power4; power4 ] in
    (power2, power4, power6, power8)
  in
  let has_ej_term =
    model.ej.(target_mode).(target_mode) <> 0.0
    ||
    let found = ref false in
    for left = 0 to mode_count - 1 do
      for right = left + 1 to mode_count - 1 do
        if
          model.ej.(left).(right) <> 0.0
          && (left = target_mode || right = target_mode)
        then found := true
      done
    done;
    !found
  in
  if not has_ej_term then
    input_error
      "coupler target mode %d has no Ej-dependent Hamiltonian terms to drive \
       with a CZ flux pulse"
      target_mode;
  let terms = ref [] in
  let add_term operand coefficient =
    if coefficient <> 0.0 then
      terms := real_scale builder operand coefficient :: !terms
  in
  let on_site_terms operator =
    let _, p4, p6, p8 = powers operator in
    let target_ec = model.ec.(target_mode).(target_mode)
    and target_el = model.el.(target_mode).(target_mode)
    and target_ej = model.ej.(target_mode).(target_mode) in
    let denom = target_el +. target_ej in
    let harmonic_coefficient = sqrt (8.0 *. target_ec *. denom) in
    (* d(H)/dEj includes the scaling of the harmonic coefficient and of the
       phase scale phi_scale = sqrt(4 Ec / harmonic), not just the explicit
       linear Ej factors in the quartic/sextic/octic terms. *)
    if denom <> 0.0 then begin
      let number =
        add_op builder
          (Ir.BuildOperator
             {
               kind = Ir.Number;
               nlevel = workspace_nlevel;
               qubit_index = target_mode;
             })
      in
      add_term number (harmonic_coefficient /. (2.0 *. denom));
      let c4 = (-.1.0 /. 24.0) *. (1.0 -. target_ej /. denom) in
      let c6 = (1.0 /. 720.0) -. target_ej /. (480.0 *. denom) in
      let c8 = (-.1.0 /. 40320.0) +. target_ej /. (20160.0 *. denom) in
      add_term p4 c4;
      add_term p6 c6;
      add_term p8 c8
    end
  in
  let explicit_pair_terms left right =
    let left_phase = scaled_phase left in
    let right_phase = scaled_phase right in
    let delta =
      add_many builder [ left_phase; real_scale builder right_phase (-1.0) ]
    in
    let d2, d4, d6, d8 = powers delta in
    add_term d2 (1.0 /. 2.0);
    add_term d4 (-.1.0 /. 24.0);
    add_term d6 (1.0 /. 720.0);
    add_term d8 (-.1.0 /. 40320.0)
  in
  let scaling_pair_terms left right =
    let other = if left = target_mode then right else left in
    let target_denom = denominator target_mode in
    let pair_ec = model.ec.(left).(right) +. model.ec.(right).(left) in
    if pair_ec <> 0.0 && target_denom <> 0.0 then begin
      let ns_target = ns_scale target_mode and ns_other = ns_scale other in
      let coefficient =
        4.0 *. pair_ec *. ns_target *. ns_other /. (4.0 *. target_denom)
      in
      let pair_charge =
        matmul builder [ charge_operator left; charge_operator right ]
      in
      add_term pair_charge coefficient
    end;
    let pair_el = model.el.(left).(right) in
    if pair_el <> 0.0 && target_denom <> 0.0 then begin
      let coefficient =
        pair_el *. (-.phi_scale.(target_mode) /. (4.0 *. target_denom))
        *. phi_scale.(other)
      in
      let pair_phase = matmul builder [ scaled_phase left; scaled_phase right ] in
      add_term pair_phase coefficient
    end
  in
  if
    model.ej.(target_mode).(target_mode) <> 0.0
    || model.ec.(target_mode).(target_mode) <> 0.0
  then on_site_terms (scaled_phase target_mode);
  for left = 0 to mode_count - 1 do
    for right = left + 1 to mode_count - 1 do
      if left = target_mode || right = target_mode then begin
        if model.ej.(left).(right) <> 0.0 then explicit_pair_terms left right;
        scaling_pair_terms left right
      end
    done
  done;
  let ordered_terms = List.rev !terms in
  if ordered_terms = [] then
    input_error
      "coupler target mode %d has no Ej-dependent Hamiltonian terms to drive \
       with a CZ flux pulse"
      target_mode;
  let summed =
    match ordered_terms with
    | [ single ] -> single
    | many -> add_many builder many
  in
  add_op builder
    (Ir.Truncate
       {
         operand = summed;
         old_nlevel = workspace_nlevel;
         new_nlevel = model.nlevel;
       })

let transform_local builder (basis : mode_basis) operator =
  let right = matmul builder [ operator; basis.v ] in
  matmul builder [ basis.vdag; right ]

let transformed_local_ladder_quadratures builder basis =
  let annihilation =
    add_op builder
      (Ir.BuildOperator
         {
           kind = Ir.Annihilation;
           nlevel = [ basis.dim ];
           qubit_index = 0;
         })
  in
  let creation =
    add_op builder
      (Ir.BuildOperator
         { kind = Ir.Creation; nlevel = [ basis.dim ]; qubit_index = 0 })
  in
  let a = transform_local builder basis annihilation in
  let a_dag = transform_local builder basis creation in
  (* Q = -i/2 a + i/2 a^dag; the quadrature pair matches the single-mode
     P85/P94 lowering: X = Q, Y = -1/2(a + a^dag). *)
  let x_local =
    add_many builder
      [
        scale_op builder a (Ir.complex 0.0 (-0.5));
        scale_op builder a_dag (Ir.complex 0.0 0.5);
      ]
  in
  let y_local =
    add_many builder
      [
        scale_op builder a (Ir.real (-0.5));
        scale_op builder a_dag (Ir.real (-0.5));
      ]
  in
  (x_local, y_local)

let transformed_number_shift builder basis omega =
  (* In the local eigenbasis coordinates the rotating-frame shift is the
     diagonal dressed-level number [diag(0, 1, ..., dim-1)], matching the
     single-mode P85/P94 lowering ([diag(E) - omega * K]).  Conjugating the
     bare Fock number operator would reintroduce off-diagonal Fock-mixing
     couplings that belong to the static Hamiltonian, not the frame shift. *)
  let number =
    add_op builder
      (Ir.BuildOperator
         { kind = Ir.Number; nlevel = [ basis.dim ]; qubit_index = 0 })
  in
  (number, -.omega)

let e0_vector ~dim =
  Array.init dim (fun index ->
      Ir.real (if index = 0 then 1.0 else 0.0))

let vector_matrix_apply builder operator dim =
  add_op builder
    (Ir.ApplyMatrix { operator; vector = e0_vector ~dim })

(* -------------------------------------------------------------------------- *)
(* Multi-channel pulse timeline                                               *)
(* -------------------------------------------------------------------------- *)

type gate_event = {
  envelope : Calibration.envelope;
  phase : float;
  duration : float;
}

type flux_event = {
  flux_envelope : Calibration.envelope;
  flux_duration : float;
}

let event_local_grid ~base_dt ~duration =
  let intervals =
    if duration <= 0.0 then 0
    else
      let dt =
        match base_dt with
        | Some dt -> dt
        | None -> min rotating_default_dt (duration /. 20.0)
      in
      max 1 (int_of_float (ceil (duration /. dt -. 1e-12)))
  in
  Array.init (intervals + 1) (fun index ->
      if intervals = 0 then 0.0
      else duration *. float_of_int index /. float_of_int intervals)

let interpolate_complex times samples t =
  let n = Array.length times in
  if n = 0 then Ir.real 0.0
  else if t <= times.(0) then samples.(0)
  else if t >= times.(n - 1) then samples.(n - 1)
  else
    let rec search low high =
      if high - low <= 1 then low
      else
        let middle = (low + high) / 2 in
        if times.(middle) <= t then search middle high
        else search low middle
    in
    let index = search 0 (n - 1) in
    let t0 = times.(index) and t1 = times.(index + 1) in
    let weight =
      if t1 = t0 then 0.0 else (t -. t0) /. (t1 -. t0)
    in
    let left = samples.(index) and right = samples.(index + 1) in
    Ir.complex
      (left.re +. (weight *. (right.re -. left.re)))
      (left.im +. (weight *. (right.im -. left.im)))

let deduplicate_sorted times =
  let sorted = List.sort compare times in
  let rec loop current acc = function
    | [] -> List.rev acc
    | x :: rest -> (
        match current with
        | None -> loop (Some x) (x :: acc) rest
        | Some previous ->
            let tolerance = 1e-11 *. max 1.0 (max (abs_float x) (abs_float previous)) in
            if abs_float (x -. previous) <= tolerance then loop (Some previous) acc rest
            else loop (Some x) (x :: acc) rest)
  in
  Array.of_list (loop None [] sorted)

type drive_timeline = {
  times : float array;
  rows : (string, Ir.scalar array) Hashtbl.t;
}

let sample_event_waveform ~base_dt ~anharmonicity_ghz (envelope : Calibration.envelope) =
  let duration = envelope.Calibration.duration_ns in
  let times = event_local_grid ~base_dt ~duration in
  let waveform = Calibration.envelope_to_waveform ~anharmonicity_ghz envelope in
  let samples = Waveform.samples waveform times in
  (times, samples)

let build_multi_timeline ~(frame : Calibration.frame) ~sample_dt
    ~(calibration : Calibration.table) ~(gated : string list)
    ~(couplers : string list) (schedule : Pulse_schedule.t) =
  let active_qubits = gated in
  let active_couplers = couplers in
  let qubit_keys =
    if frame = Calibration.Rotating then
      List.concat_map
        (fun name -> [ name ^ "|x"; name ^ "|y" ])
        active_qubits
    else List.map (fun name -> name ^ "|lab") active_qubits
  in
  let coupler_keys = List.map (fun name -> name ^ "|flux") active_couplers in
  let all_keys = qubit_keys @ coupler_keys in
  let rows_rev = Hashtbl.create (List.length all_keys + 4) in
  List.iter (fun key -> Hashtbl.add rows_rev key []) all_keys;
  let times_rev = ref [] in
  let append_or_replace time values =
    match !times_rev with
    | last_time :: _ when abs_float (time -. last_time) <= 1e-9 *. max 1.0 (abs_float time) ->
        List.iter
          (fun key ->
            let value = List.assoc key values in
            let current = Hashtbl.find rows_rev key in
            Hashtbl.replace rows_rev key
              (match current with _ :: rest -> value :: rest | [] -> [ value ]))
          all_keys
    | _ ->
        times_rev := time :: !times_rev;
        List.iter
          (fun key ->
            let value = List.assoc key values in
            Hashtbl.replace rows_rev key (value :: Hashtbl.find rows_rev key))
          all_keys
  in
  let block_base_dt ~has_gate block_duration =
    match sample_dt with
    | Some dt -> dt
    | None -> (
        let base =
          match frame with
          | Calibration.Rotating -> rotating_default_dt
          | Calibration.Lab ->
              let limit =
                List.fold_left
                  (fun current name ->
                    let qubit = Calibration.qubit calibration name in
                    min current (1.0 /. (20.0 *. qubit.f01_ghz)))
                  0.05 active_qubits
              in
              limit
        in
        if has_gate then min base (block_duration /. 20.0) else base)
  in
  List.iter
    (fun (block : Pulse_schedule.block) ->
      if block.duration_ns > 0.0 then begin
        let gate_events : (string, gate_event) Hashtbl.t = Hashtbl.create 8 in
        let flux_events : (string, flux_event) Hashtbl.t = Hashtbl.create 8 in
        List.iter
          (fun (event : Pulse_schedule.event) ->
            match (event.kind, event.channel) with
            | Pulse_schedule.Gate gate, Pulse_schedule.Qubit name ->
                let qubit = Calibration.qubit calibration name in
                let envelope = envelope_for_gate qubit gate in
                let phase = Option.value event.drive_phase_rad ~default:0.0 in
                Hashtbl.replace gate_events name
                  { envelope; phase; duration = event.pulse_duration_ns }
            | Pulse_schedule.Flux, Pulse_schedule.Coupler name ->
                let coupler = Calibration.coupler calibration name in
                Hashtbl.replace flux_events name
                  {
                    flux_envelope = coupler.flux;
                    flux_duration = event.pulse_duration_ns;
                  }
            | _ -> ())
          block.events;
        let has_gate = Hashtbl.length gate_events > 0 in
        let event_dt = block_base_dt ~has_gate block.duration_ns in
        let time_candidates = ref [ 0.0; block.duration_ns ] in
        let add_grid grid = Array.iter (fun t -> time_candidates := t :: !time_candidates) grid in
        let max_driven_end = ref 0.0 in
        Hashtbl.iter
          (fun _ (event : gate_event) ->
            let grid = event_local_grid ~base_dt:(Some event_dt) ~duration:event.duration in
            add_grid grid;
            max_driven_end := max !max_driven_end event.duration)
          gate_events;
        Hashtbl.iter
          (fun _ (event : flux_event) ->
            let grid =
              event_local_grid ~base_dt:(Some event_dt) ~duration:event.flux_duration
            in
            add_grid grid;
            max_driven_end := max !max_driven_end event.flux_duration)
          flux_events;
        if !max_driven_end < block.duration_ns -. 1e-12 then begin
          let tail_start = !max_driven_end in
          let tail_duration = block.duration_ns -. tail_start in
          let base_dt = block_base_dt ~has_gate:false block.duration_ns in
          let intervals =
            max 1
              (int_of_float
                 (ceil (tail_duration /. base_dt -. 1e-12)))
          in
          for index = 0 to intervals do
            let t = tail_start +. tail_duration *. float_of_int index /. float_of_int intervals in
            time_candidates := t :: !time_candidates
          done
        end;
        let local_times = deduplicate_sorted !time_candidates in
        let n_local = Array.length local_times in
        let waveform_cache : (string, float array * Ir.scalar array) Hashtbl.t =
          Hashtbl.create 8
        in
        let cached_waveform key ~anharmonicity (envelope : Calibration.envelope) =
          match Hashtbl.find_opt waveform_cache key with
          | Some cached -> cached
          | None ->
              let sampled =
                sample_event_waveform ~base_dt:(Some event_dt) ~anharmonicity_ghz:anharmonicity
                  envelope
              in
              Hashtbl.add waveform_cache key sampled;
              sampled
        in
        let values = Hashtbl.create (List.length all_keys + 4) in
        List.iter (fun key -> Hashtbl.replace values key (Array.make n_local (Ir.real 0.0))) all_keys;
        let set_row key array = Hashtbl.replace values key array in
        (* qubit drive rows *)
        List.iter
          (fun name ->
            let qubit = Calibration.qubit calibration name in
            match Hashtbl.find_opt gate_events name with
            | None -> ()
            | Some gate_event ->
                let sample_times, waveform_samples =
                  cached_waveform name ~anharmonicity:qubit.anharmonicity_ghz
                    gate_event.envelope
                in
                let coefficient_at t =
                  if t <= gate_event.duration +. 1e-12 then
                    interpolate_complex sample_times waveform_samples (min t gate_event.duration)
                  else Ir.real 0.0
                in
                if frame = Calibration.Rotating then begin
                  let x_row = Array.make n_local (Ir.real 0.0) in
                  let y_row = Array.make n_local (Ir.real 0.0) in
                  let cos_phase = cos gate_event.phase in
                  let sin_phase = sin gate_event.phase in
                  Array.iteri
                    (fun index local_time ->
                      let coefficient = coefficient_at local_time in
                      let in_phase =
                        (coefficient.re *. cos_phase) -. (coefficient.im *. sin_phase)
                      in
                      let quadrature =
                        (coefficient.re *. sin_phase) +. (coefficient.im *. cos_phase)
                      in
                      x_row.(index) <- Ir.real (0.5 *. in_phase);
                      y_row.(index) <- Ir.real (-0.5 *. quadrature))
                    local_times;
                  set_row (name ^ "|x") x_row;
                  set_row (name ^ "|y") y_row
                end
                else begin
                  let row = Array.make n_local (Ir.real 0.0) in
                  let omega = two_pi *. qubit.f01_ghz in
                  Array.iteri
                    (fun index local_time ->
                      let coefficient = coefficient_at local_time in
                      let theta =
                        omega *. (block.start_ns +. local_time) +. gate_event.phase
                      in
                      let value =
                        (coefficient.re *. cos theta) -. (coefficient.im *. sin theta)
                      in
                      row.(index) <- Ir.real value)
                    local_times;
                  set_row (name ^ "|lab") row
                end)
          active_qubits;
        (* coupler flux rows *)
        List.iter
          (fun name ->
            match Hashtbl.find_opt flux_events name with
            | None -> ()
            | Some flux_event ->
                let sample_times, waveform_samples =
                  cached_waveform ("flux:" ^ name) ~anharmonicity:0.0
                    flux_event.flux_envelope
                in
                let row = Array.make n_local (Ir.real 0.0) in
                Array.iteri
                  (fun index local_time ->
                    if local_time <= flux_event.flux_duration +. 1e-12 then begin
                      let coefficient =
                        interpolate_complex sample_times waveform_samples
                          (min local_time flux_event.flux_duration)
                      in
                      row.(index) <-
                        Ir.real (flux_to_model_units *. coefficient.re)
                    end)
                  local_times;
                set_row (name ^ "|flux") row)
          active_couplers;
        let value_lists =
          List.map
            (fun key ->
              let array = Hashtbl.find values key in
              (key, Array.to_list array))
            all_keys
        in
        Array.iteri
          (fun index local_time ->
            let time = block.start_ns +. local_time in
            let values =
              List.map (fun (key, values) -> (key, List.nth values index)) value_lists
            in
            append_or_replace time values)
          local_times
      end)
    schedule.Pulse_schedule.blocks;
  let rev_times = List.rev !times_rev in
  let times = Array.of_list rev_times in
  let rows =
    List.fold_left
      (fun acc key ->
        let reversed = List.rev (Hashtbl.find rows_rev key) in
        Hashtbl.add acc key (Array.of_list reversed);
        acc)
      (Hashtbl.create 16) all_keys
  in
  { times; rows }

(* -------------------------------------------------------------------------- *)
(* Measurement projectors                                                     *)
(* -------------------------------------------------------------------------- *)

let local_basis_projector builder ~dim ~bit =
  add_op builder
    (Ir.LiteralMatrix
       {
         matrix =
           Array.init dim (fun row ->
               Array.init dim (fun column ->
                   if row = bit && column = bit then Ir.real 1.0
                   else Ir.real 0.0));
       })

let append_measurement_projectors builder ~(frame : Calibration.frame)
    ~(model : Hamiltonian.t) (calibration : Calibration.table)
    ~(bases : mode_basis list) ~(vdag : int option) ~(state_index : int)
    (schedule : Pulse_schedule.t) =
  let measurements = schedule.Pulse_schedule.measurements in
  match measurements with
  | [] -> ()
  | _ ->
      let measured_modes =
        List.map
          (fun name ->
            let qubit = Calibration.qubit calibration name in
            (name, qubit.mode))
          measurements
      in
      let measured_mode_to_qubit =
        List.fold_left
          (fun acc (name, mode) -> Hashtbl.replace acc mode name; acc)
          (Hashtbl.create 8) measured_modes
      in
      let outcome_count = 1 lsl List.length measurements in
      for outcome = 0 to outcome_count - 1 do
        let bits = bitstring_of_int ~width:(List.length measurements) outcome in
        let operands =
          List.mapi
            (fun mode dim ->
              match Hashtbl.find_opt measured_mode_to_qubit mode with
              | None -> identity_factor builder dim
              | Some _qubit ->
                  let position =
                    let rec find index = function
                      | [] -> assert false
                      | name :: rest ->
                          if
                            (Calibration.qubit calibration name).mode = mode
                          then index
                          else find (index + 1) rest
                    in
                    find 0 measurements
                  in
                  let bit = if bits.[position] = '1' then 1 else 0 in
                  local_basis_projector builder ~dim ~bit)
            model.nlevel
        in
        let bare_projector = kron builder operands in
        let measurement_operator =
          match (frame, vdag) with
          | Calibration.Rotating, Some vdag_index -> (
              match bases with
              | [] -> assert false
              | _ ->
                  let global_v =
                    kron builder (List.map (fun basis -> basis.v) bases)
                  in
                  let right = matmul builder [ bare_projector; global_v ] in
                  matmul builder [ vdag_index; right ])
          | Calibration.Lab, _ -> bare_projector
          | Calibration.Rotating, None -> bare_projector
        in
        let expectation =
          add_op builder
            (Ir.Expectation
               { state = state_index; operator = measurement_operator })
        in
        ignore
          (add_op builder
             (Ir.StoreResult
                {
                  label = measurement_outcome_label ~qubits:measurements ~bits;
                  operand = expectation;
                }))
      done

(* -------------------------------------------------------------------------- *)
(* Main multi-mode compile                                                   *)
(* -------------------------------------------------------------------------- *)

let compile ?frame ?sample_dt ?virtual_z_ops (model : Hamiltonian.t)
    (calibration : Calibration.table) (program : Qcis.program) =
  validate_sample_dt sample_dt;
  let frame = Option.value frame ~default:calibration.frame in
  let used_qubits, used_couplers = used_names program in
  if used_qubits = [] && used_couplers = [] then { Ir.ops = [] }
  else begin
    let gated = gated_qubits program in
    let couplers = cz_couplers program in
    let schedule =
      Pulse_schedule.schedule ?virtual_z_ops program calibration
    in
    validate_multi_inputs ~model calibration program schedule;
    (* Lab-frame sample density against the fastest driven carrier. *)
    (match sample_dt with
    | Some dt when frame = Calibration.Lab ->
        List.iter
          (fun name ->
            let qubit = Calibration.qubit calibration name in
            let limit = 1.0 /. (20.0 *. qubit.f01_ghz) in
            if dt > limit then
              input_error
                "QCIS lab-frame sample_dt %g needs at least 20 samples per \
                 carrier period for %s (got %.1f); use sample_dt <= %g or \
                 frame rotating"
                dt name (1.0 /. (dt *. qubit.f01_ghz)) limit)
          gated
    | _ -> ());
    let builder = make_builder () in
    let base = Hamiltonian.build ~store_intermediates:false model in
    append_program builder base.program;
    let bare_hamiltonian = builder.count - 1 in
    let mode_count = List.length model.nlevel in
    let (bases : mode_basis list), (static_index : int), (vdag : int option),
        (global_v : int option) =
      match frame with
      | Calibration.Lab -> ([], bare_hamiltonian, None, None)
      | Calibration.Rotating ->
          let basis_list =
            List.init mode_count (fun mode ->
                append_mode_basis builder model base.phi_scale mode)
          in
          let v = kron builder (List.map (fun basis -> basis.v) basis_list) in
          let vdag = add_op builder (Ir.Adjoint { operand = v }) in
          let right = matmul builder [ bare_hamiltonian; v ] in
          let h_rot = matmul builder [ vdag; right ] in
          let shift_terms = ref [] in
          let seen_modes = Hashtbl.create 8 in
          List.iter
            (fun (qubit : Calibration.qubit) ->
              if qubit.mode >= 0 && qubit.mode < mode_count then begin
                if Hashtbl.mem seen_modes qubit.mode then
                  input_error
                    "calibration maps more than one qubit to mode %d"
                    qubit.mode;
                Hashtbl.add seen_modes qubit.mode ();
                let basis = List.nth basis_list qubit.mode in
                let local_shift, factor =
                  transformed_number_shift builder basis (two_pi *. qubit.f01_ghz)
                in
                let embedded = embed_local builder basis_list qubit.mode local_shift in
                shift_terms := real_scale builder embedded factor :: !shift_terms
              end)
            calibration.qubits;
          let static_op =
            match List.rev !shift_terms with
            | [] -> h_rot
            | terms -> add_many builder (h_rot :: terms)
          in
          (basis_list, static_op, Some vdag, Some v)
    in
    let timeline =
      build_multi_timeline ~frame ~sample_dt ~calibration ~gated
        ~couplers schedule
    in
    let drive_operands = ref [] in
    let drive_samples = ref [] in
    let add_drive ~operator ~samples =
      drive_operands := operator :: !drive_operands;
      drive_samples := Array.to_list samples :: !drive_samples
    in
    let basis_of_mode mode = List.nth bases mode in
    List.iter
      (fun name ->
        let qubit = Calibration.qubit calibration name in
        match frame with
        | Calibration.Rotating ->
            let basis = basis_of_mode qubit.mode in
            let x_local, y_local = transformed_local_ladder_quadratures builder basis in
            let x_global = embed_local builder bases qubit.mode x_local in
            let y_global = embed_local builder bases qubit.mode y_local in
            let x_row = Hashtbl.find timeline.rows (name ^ "|x") in
            let y_row = Hashtbl.find timeline.rows (name ^ "|y") in
            add_drive ~operator:x_global ~samples:x_row;
            add_drive ~operator:y_global ~samples:y_row
        | Calibration.Lab ->
            let local_charge =
              add_op builder
                (Ir.BuildOperator
                   {
                     kind = Ir.Charge;
                     nlevel = [ (List.nth model.nlevel qubit.mode) ];
                     qubit_index = 0;
                   })
            in
            let global_charge =
              if mode_count = 1 then local_charge
              else
                kron builder
                  (List.mapi
                     (fun mode _dim ->
                       if mode = qubit.mode then local_charge
                       else identity_factor builder (List.nth model.nlevel mode))
                     model.nlevel)
            in
            let row = Hashtbl.find timeline.rows (name ^ "|lab") in
            add_drive ~operator:global_charge ~samples:row)
      gated;
    List.iter
      (fun name ->
        let coupler = Calibration.coupler calibration name in
        let derivative =
          append_flux_derivative builder model base.workspace_nlevel
            base.phi_scale coupler.target_mode
        in
        let drive_operator =
          match (frame, vdag, global_v) with
          | Calibration.Rotating, Some vdag_index, Some v_index ->
              let right = matmul builder [ derivative; v_index ] in
              matmul builder [ vdag_index; right ]
          | _ -> derivative
        in
        let row = Hashtbl.find timeline.rows (name ^ "|flux") in
        add_drive ~operator:drive_operator ~samples:row)
      couplers;
    let drive_operands = List.rev !drive_operands in
    let drive_samples = List.rev !drive_samples in
    let full_dim =
      List.fold_left (fun product dim -> product * dim) 1 model.nlevel
    in
    let evolution_label = "qcis_evolution" in
    let measurements = schedule.Pulse_schedule.measurements in
    let has_positive_duration = schedule.total_duration_ns > 0.0 in
    if has_positive_duration then begin
      let initial_state_operand =
        match (frame, vdag) with
        | Calibration.Rotating, Some vdag_index ->
            Some (vector_matrix_apply builder vdag_index full_dim)
        | _ -> None
      in
      let evolve =
        add_op builder
          (Ir.Evolve
             {
               static_hamiltonian = None;
               static_hamiltonian_operand = Some static_index;
               drive_operators = [];
               drive_operands;
               drive_samples;
               time_points = timeline.times;
               initial_state = None;
               initial_state_operand;
               collapse_operators = [];
               collapse_operands = [];
             })
      in
      ignore
        (add_op builder
           (Ir.StoreResult { label = evolution_label; operand = evolve }));
      append_measurement_projectors builder ~frame ~model calibration ~bases ~vdag
        ~state_index:evolve schedule
    end
    else if measurements <> [] then begin
      let identity =
        add_op builder (Ir.Identity { nlevel = model.nlevel })
      in
      let state_index =
        match (frame, vdag) with
        | Calibration.Rotating, Some vdag_index ->
            vector_matrix_apply builder vdag_index full_dim
        | _ -> vector_matrix_apply builder identity full_dim
      in
      ignore
        (add_op builder
           (Ir.StoreResult { label = evolution_label; operand = state_index }));
      append_measurement_projectors builder ~frame ~model calibration ~bases ~vdag
        ~state_index schedule
    end;
    Ir.validate_program (builder_program builder)
  end

(* -------------------------------------------------------------------------- *)
(* Calibration-only model synthesis for independent calibrated modes         *)
(* -------------------------------------------------------------------------- *)

let synthesize_model_multi (calibration : Calibration.table) (program : Qcis.program) =
  let used_qubits, used_couplers = used_names program in
  if used_couplers <> [] then
    input_error
      "multi-qubit QCIS with CZ requires a positional circuit JSON; the \
       calibration table does not define static inter-mode coupling";
  let modes =
    List.map
      (fun name ->
        let qubit : Calibration.qubit = Calibration.qubit calibration name in
        (qubit.mode, qubit))
      used_qubits
  in
  let max_mode = List.fold_left (fun current (mode, _) -> max current mode) 0 modes in
  let mode_count = max_mode + 1 in
  let assignment = Array.make mode_count None in
  List.iter
    (fun (mode, (qubit : Calibration.qubit)) ->
      if mode < 0 then
        input_error "calibration qubit %s has negative mode" qubit.name;
      match assignment.(mode) with
      | Some (other : Calibration.qubit) when other.name <> qubit.name ->
          input_error "calibration maps both %s and %s to mode %d" other.name
            qubit.name mode
      | _ -> assignment.(mode) <- Some qubit)
    modes;
  let nlevel = Array.make mode_count 3 in
  let ec = Array.make_matrix mode_count mode_count 0.0 in
  let el = Array.make_matrix mode_count mode_count 0.0 in
  let ej = Array.make_matrix mode_count mode_count 0.0 in
  Array.iteri
    (fun mode entry ->
      match entry with
      | None ->
          input_error
            "calibration leaves mode %d undefined; provide a circuit JSON for \
             multi-mode synthesis"
            mode
      | Some (qubit : Calibration.qubit) ->
          let anharmonicity = qubit.anharmonicity_ghz in
          if not (Float.is_finite anharmonicity) || anharmonicity >= 0.0 then
            input_error
              "qubit %s must have a negative finite anharmonicity_ghz for \
               calibration-only multi-mode synthesis"
              qubit.name;
          let ec_value = -.two_pi *. anharmonicity in
          let harmonic = two_pi *. qubit.f01_ghz in
          let ej_value =
            ((harmonic +. ec_value) *. (harmonic +. ec_value))
            /. (8.0 *. ec_value)
          in
          ec.(mode).(mode) <- ec_value;
          ej.(mode).(mode) <- ej_value)
    assignment;
  {
    Hamiltonian.nlevel = Array.to_list nlevel;
    charges = Array.make mode_count 0.0;
    ec;
    el;
    ej;
  }
