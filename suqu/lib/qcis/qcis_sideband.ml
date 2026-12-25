(** Effective RWA single-qubit sideband model for QCIS LRU/RST/ERST. *)

let input_error = Frontend.input_error
let two_pi = 2.0 *. Float.pi
let time_tolerance = 1.0e-9

type kind = F_lru | E_rst

let kind_name = function F_lru -> "f-LRU" | E_rst -> "e-RST"

type t = {
  qubit_name : string;
  levels : int;
  dim : int;
  qubit_f01_ghz : float;
  anharmonicity_ghz : float;
  resonator_frequency_ghz : float;
  kappa_per_ns : float;
  base_coupling_ghz : float;
  free_hamiltonian : Linalg.matrix;
  static_hamiltonian : Linalg.matrix;
  f_lru_exchange : Linalg.matrix;
  e_rst_exchange : Linalg.matrix;
  collapse_operator : Linalg.matrix;
  lru : Calibration.Sideband.t option;
  rst : Calibration.rst option;
}

type pulse = {
  kind : kind;
  sideband : Calibration.Sideband.t;
  start_ns : float;
  duration_ns : float;
  padding_ns : float;
  active_duration_ns : float;
  frequency_rad_per_ns : float;
  effective_coupling_rad_per_ns : float;
}

let default_sample_dt = 0.05

let is_finite = Float.is_finite

let require_finite ~what value =
  if not (is_finite value) then
    input_error "sideband %s must be finite (got %g)" what value

let require_positive ~what value =
  if not (is_finite value) || value <= 0.0 then
    input_error "sideband %s must be a positive finite number (got %g)" what
      value

let require_nonnegative ~what value =
  if not (is_finite value) || value < 0.0 then
    input_error "sideband %s must be a non-negative finite number (got %g)"
      what value

let validate_table_points ~active_duration_ns points =
  let count = Array.length points in
  if count < 2 then
    input_error
      "sideband table shape must contain at least two [time_ns, value] pairs (got %d)"
      count;
  Array.iter
    (fun (time_ns, value) ->
      if not (is_finite time_ns) || not (is_finite value) then
        input_error
          "sideband table shape must contain finite [time_ns, value] pairs")
    points;
  for index = 1 to count - 1 do
    let time_ns = fst points.(index) in
    let previous_ns = fst points.(index - 1) in
    if not (time_ns > previous_ns) then
      input_error
        "sideband table shape times must be strictly increasing (%g ns at index %d follows %g ns)"
        time_ns index previous_ns
  done;
  let tolerance = time_tolerance *. Float.max 1.0 active_duration_ns in
  let first_ns = fst points.(0) in
  if Float.abs first_ns > tolerance then
    input_error
      "sideband table shape must start at 0 ns over the active window (got %g ns)"
      first_ns;
  let last_ns = fst points.(count - 1) in
  if Float.abs (last_ns -. active_duration_ns) > tolerance then
    input_error
      "sideband table shape must end at active_duration_ns %g ns (got %g ns)"
      active_duration_ns last_ns

let validate_sideband (sideband : Calibration.Sideband.t) =
  require_positive ~what:"frequency_ghz" sideband.frequency_ghz;
  require_positive ~what:"effective_coupling_ghz"
    sideband.effective_coupling_ghz;
  require_positive ~what:"duration_ns" sideband.duration_ns;
  require_nonnegative ~what:"padding_ns" sideband.padding_ns;
  let active_duration_ns =
    sideband.duration_ns -. (2.0 *. sideband.padding_ns)
  in
  if not (is_finite active_duration_ns) || active_duration_ns <= 0.0 then
    input_error
      "sideband active window duration_ns - 2*padding_ns must be positive (got %g ns with duration_ns %g ns and padding_ns %g ns)"
      active_duration_ns sideband.duration_ns sideband.padding_ns;
  match sideband.shape with
  | Calibration.Sideband.Erf_flat_top { rise_ns } ->
      require_positive ~what:"erf_flat_top rise_ns" rise_ns;
      if not (2.0 *. rise_ns < active_duration_ns) then
        input_error
          "sideband erf_flat_top requires 2*rise_ns < active_duration_ns %g ns (got rise_ns %g ns)"
          active_duration_ns rise_ns
  | Calibration.Sideband.Table points ->
      validate_table_points ~active_duration_ns points

let require_resonator (qubit : Calibration.qubit) =
  match qubit.resonator with
  | Some resonator -> resonator
  | None ->
      input_error
        "qubit %S is missing calibration field \"resonator\" required by the sideband model"
        qubit.name

let validate_qubit (qubit : Calibration.qubit) =
  if not (is_finite qubit.f01_ghz) || qubit.f01_ghz <= 0.0 then
    input_error
      "qubit %S f01_ghz must be a positive finite number (got %g)" qubit.name
      qubit.f01_ghz;
  require_finite ~what:"anharmonicity_ghz" qubit.anharmonicity_ghz;
  let resonator = require_resonator qubit in
  if resonator.levels < 2 then
    input_error
      "qubit %S resonator levels must be at least 2 (got %d)" qubit.name
      resonator.levels;
  if resonator.levels > Sys.max_array_length / 3 then
    input_error
      "qubit %S resonator levels %d exceeds the allocatable product dimension"
      qubit.name resonator.levels;
  if
    not (is_finite resonator.frequency_ghz) || resonator.frequency_ghz <= 0.0
  then
    input_error
      "qubit %S resonator frequency_ghz must be a positive finite number (got %g)"
      qubit.name resonator.frequency_ghz;
  if
    not (is_finite resonator.kappa_per_ns) || resonator.kappa_per_ns <= 0.0
  then
    input_error
      "qubit %S resonator kappa_per_ns must be a positive finite number (got %g)"
      qubit.name resonator.kappa_per_ns;
  if
    not (is_finite resonator.coupling_ghz) || resonator.coupling_ghz <= 0.0
  then
    input_error
      "qubit %S resonator coupling_ghz must be a positive finite number (got %g)"
      qubit.name resonator.coupling_ghz;
  Option.iter validate_sideband qubit.lru;
  (match qubit.rst with
  | Some rst ->
      validate_sideband rst.f_lru;
      validate_sideband rst.e_rst
  | None -> ());
  resonator

let product_index ~levels qubit_level resonator_level =
  (qubit_level * levels) + resonator_level

let qutrit_energies ~f01_ghz ~anharmonicity_ghz =
  let omega01 = two_pi *. f01_ghz in
  let omega_anh = two_pi *. anharmonicity_ghz in
  [| 0.0; omega01; (2.0 *. omega01) +. omega_anh |]

let free_hamiltonian ~levels ~f01_ghz ~anharmonicity_ghz ~resonator_frequency_ghz =
  let dim = 3 * levels in
  let qubit_energies = qutrit_energies ~f01_ghz ~anharmonicity_ghz in
  let omega_r = two_pi *. resonator_frequency_ghz in
  Array.init dim (fun row ->
      Array.init dim (fun column ->
          if row <> column then Linalg.complex_zero
          else
            let qubit_level = row / levels in
            let resonator_level = row mod levels in
            Linalg.complex
              (qubit_energies.(qubit_level)
              +. (float_of_int resonator_level *. omega_r))
              0.0))

let exchange_matrix ~levels ~kind =
  let dim = 3 * levels in
  let first, second =
    match kind with
    | F_lru -> (product_index ~levels 2 0, product_index ~levels 1 1)
    | E_rst -> (product_index ~levels 1 0, product_index ~levels 0 1)
  in
  Array.init dim (fun row ->
      Array.init dim (fun column ->
          if (row = first && column = second) || (row = second && column = first)
          then Linalg.complex_one
          else Linalg.complex_zero))

let collapse_matrix ~levels ~kappa_per_ns =
  let dim = 3 * levels in
  let scale = Float.sqrt kappa_per_ns in
  Array.init dim (fun row ->
      Array.init dim (fun column ->
          if row = column then Linalg.complex_zero
          else
            let row_qubit = row / levels in
            let row_resonator = row mod levels in
            let column_qubit = column / levels in
            let column_resonator = column mod levels in
            if
              row_resonator + 1 = column_resonator
              && row_qubit = column_qubit
            then
              Linalg.complex
                (scale *. Float.sqrt (float_of_int column_resonator))
                0.0
            else Linalg.complex_zero))

let create (qubit : Calibration.qubit) =
  let resonator = validate_qubit qubit in
  let levels = resonator.levels in
  let dim = 3 * levels in
  let f_lru_exchange = exchange_matrix ~levels ~kind:F_lru in
  let e_rst_exchange = exchange_matrix ~levels ~kind:E_rst in
  {
    qubit_name = qubit.name;
    levels;
    dim;
    qubit_f01_ghz = qubit.f01_ghz;
    anharmonicity_ghz = qubit.anharmonicity_ghz;
    resonator_frequency_ghz = resonator.frequency_ghz;
    kappa_per_ns = resonator.kappa_per_ns;
    base_coupling_ghz = resonator.coupling_ghz;
    free_hamiltonian =
      free_hamiltonian ~levels ~f01_ghz:qubit.f01_ghz
        ~anharmonicity_ghz:qubit.anharmonicity_ghz
        ~resonator_frequency_ghz:resonator.frequency_ghz;
    static_hamiltonian = Linalg.matrix_zero dim dim;
    f_lru_exchange;
    e_rst_exchange;
    collapse_operator =
      collapse_matrix ~levels ~kappa_per_ns:resonator.kappa_per_ns;
    lru = qubit.lru;
    rst = qubit.rst;
  }

let exchange_operator (model : t) = function
  | F_lru -> model.f_lru_exchange
  | E_rst -> model.e_rst_exchange

let coupling_operator (model : t) ~kind sideband =
  validate_sideband sideband;
  let g_tilde = two_pi *. sideband.effective_coupling_ghz in
  Linalg.matrix_scale (Linalg.complex g_tilde 0.0)
    (exchange_operator model kind)

let pulse_of_sideband ~kind ~start_ns sideband =
  validate_sideband sideband;
  require_nonnegative ~what:"pulse start_ns" start_ns;
  let duration_ns = sideband.duration_ns in
  let padding_ns = sideband.padding_ns in
  let active_duration_ns = Calibration.Sideband.active_duration_ns sideband in
  {
    kind;
    sideband;
    start_ns;
    duration_ns;
    padding_ns;
    active_duration_ns;
    frequency_rad_per_ns = two_pi *. sideband.frequency_ghz;
    effective_coupling_rad_per_ns =
      two_pi *. sideband.effective_coupling_ghz;
  }

let lru_pulse (model : t) =
  match model.lru with
  | Some sideband ->
      pulse_of_sideband ~kind:F_lru ~start_ns:0.0 sideband
  | None ->
      input_error
        "qubit %S is missing calibration field \"lru\" required by LRU sideband model"
        model.qubit_name

let erst_pulse (model : t) =
  match model.rst with
  | None ->
      input_error
        "qubit %S is missing calibration field \"rst\" required by ERST \
         sideband model"
        model.qubit_name
  | Some rst -> pulse_of_sideband ~kind:E_rst ~start_ns:0.0 rst.e_rst

let rst_pulses (model : t) =
  match model.rst with
  | None ->
      input_error
        "qubit %S is missing calibration field \"rst\" required by RST sideband model"
        model.qubit_name
  | Some rst ->
      let first = pulse_of_sideband ~kind:F_lru ~start_ns:0.0 rst.f_lru in
      let second =
        pulse_of_sideband ~kind:E_rst ~start_ns:first.duration_ns rst.e_rst
      in
      [ first; second ]

let validate_pulse (pulse : pulse) =
  validate_sideband pulse.sideband;
  require_nonnegative ~what:"pulse start_ns" pulse.start_ns;
  if not (is_finite pulse.duration_ns) || pulse.duration_ns <= 0.0 then
    input_error "sideband pulse duration_ns must be positive and finite";
  if not (is_finite pulse.active_duration_ns) || pulse.active_duration_ns <= 0.0
  then
    input_error "sideband pulse active_duration_ns must be positive and finite";
  if not (is_finite pulse.frequency_rad_per_ns) then
    input_error "sideband pulse frequency must be finite";
  if
    not (is_finite pulse.effective_coupling_rad_per_ns)
    || pulse.effective_coupling_rad_per_ns <= 0.0
  then
    input_error
      "sideband pulse effective coupling must be positive and finite"

let validate_sample_dt sample_dt =
  match sample_dt with
  | None -> ()
  | Some dt ->
      if not (is_finite dt) || dt <= 0.0 then
        input_error
          "sideband sample_dt must be a positive finite number of nanoseconds (got %g)"
          dt

let envelope_at (pulse : pulse) local_time_ns =
  let active_time = local_time_ns -. pulse.padding_ns in
  let tolerance = time_tolerance *. Float.max 1.0 pulse.duration_ns in
  if
    active_time < -.tolerance
    || active_time > pulse.active_duration_ns +. tolerance
  then 0.0
  else
    let active_time =
      Float.max 0.0 (Float.min pulse.active_duration_ns active_time)
    in
    let waveform = Calibration.Sideband.to_waveform pulse.sideband in
    let sample = Waveform.Envelope.sample waveform [| active_time |] in
    let value = (snd sample.(0)).re in
    let imaginary = (snd sample.(0)).im in
    if not (is_finite value) || abs_float imaginary > 1.0e-12 then
      input_error
        "sideband envelope produced a non-finite or complex sample at %g ns"
        active_time;
    value

let sample_pulse (pulse : pulse) times =
  validate_pulse pulse;
  let tolerance = time_tolerance *. Float.max 1.0 pulse.duration_ns in
  Array.map
    (fun time_ns ->
      if not (is_finite time_ns) then
        input_error "sideband sample time must be finite (got %g)" time_ns;
      if
        time_ns < -.tolerance || time_ns > pulse.duration_ns +. tolerance
      then
        input_error
          "sideband sample time %g is outside pulse window [0, %g] ns" time_ns
          pulse.duration_ns;
      envelope_at pulse time_ns)
    times

let pulse_grid_times ~sample_dt (pulse : pulse) =
  let target_dt =
    match sample_dt with
    | Some dt -> dt
    | None -> min default_sample_dt (pulse.duration_ns /. 20.0)
  in
  let intervals =
    max 1
      (int_of_float
         (Float.ceil ((pulse.duration_ns /. target_dt) -. 1.0e-12)))
  in
  let step = pulse.duration_ns /. float_of_int intervals in
  Array.init (intervals + 1) (fun index ->
      if index = intervals then pulse.duration_ns
      else float_of_int index *. step)

let validate_pulse_sequence pulses =
  match pulses with
  | [] -> input_error "sideband pulse sequence must contain at least one pulse"
  | first :: rest ->
      List.iter validate_pulse pulses;
      if Float.abs first.start_ns > time_tolerance then
        input_error
          "sideband pulse sequence must start at 0 ns (got %g ns)"
          first.start_ns;
      let rec check_previous previous = function
        | [] -> ()
        | current :: tail ->
            let previous_end = previous.start_ns +. previous.duration_ns in
            let tolerance =
              time_tolerance
              *. Float.max 1.0 (Float.max previous_end current.duration_ns)
            in
            if current.start_ns < previous_end -. tolerance then
              input_error
                "sideband pulses overlap (%s ends at %g ns, %s starts at %g ns)"
                (kind_name previous.kind) previous_end (kind_name current.kind)
                current.start_ns;
            if current.start_ns > previous_end +. tolerance then
              input_error
                "sideband pulse sequence must be sequential without gaps (%s ends at %g ns, %s starts at %g ns)"
                (kind_name previous.kind) previous_end (kind_name current.kind)
                current.start_ns;
            check_previous current tail
      in
      check_previous first rest

let sample_pulses ?sample_dt pulses =
  validate_sample_dt sample_dt;
  validate_pulse_sequence pulses;
  let times_rev = ref [] in
  let push_time time_ns =
    match !times_rev with
    | [] -> times_rev := [ time_ns ]
    | previous :: _ ->
        let tolerance = 1.0e-12 *. Float.max 1.0 time_ns in
        if time_ns < previous -. tolerance then
          input_error
            "sideband pulse grid is not strictly increasing at %g ns after %g ns"
            time_ns previous;
        if time_ns > previous +. tolerance then
          times_rev := time_ns :: !times_rev
  in
  List.iter
    (fun pulse ->
      let local_times = pulse_grid_times ~sample_dt pulse in
      Array.iter
        (fun local_time ->
          let global_time = pulse.start_ns +. local_time in
          push_time global_time)
        local_times)
    pulses;
  let time_points = Array.of_list (List.rev !times_rev) in
  let samples =
    Array.of_list
      (List.map
         (fun pulse ->
           let pulse_start = pulse.start_ns in
           let pulse_end = pulse_start +. pulse.duration_ns in
           let tolerance = time_tolerance *. Float.max 1.0 pulse.duration_ns in
           Array.map
             (fun global_time ->
               if
                 global_time < pulse_start -. tolerance
                 || global_time > pulse_end +. tolerance
               then 0.0
               else envelope_at pulse (global_time -. pulse_start))
             time_points)
         pulses)
  in
  (time_points, samples)

let max_product_qubits = 4
let max_product_dim = 256

type product_qubit = {
  pq_name : string;
  pq_mode : int;
  pq_model : t;
  pq_flux : Qcis_flux.t option;
}

type product = {
  p_qubits : product_qubit list;
  p_subsystem_levels : int list;
  p_dim : int;
  p_free_hamiltonian : Linalg.matrix;
  p_static_hamiltonian : Linalg.matrix;
  p_collapse_operators : Linalg.matrix list;
}

let decode_index dims index =
  let values = Array.make (Array.length dims) 0 in
  let rest = ref index in
  for position = Array.length dims - 1 downto 0 do
    let dim = dims.(position) in
    values.(position) <- !rest mod dim;
    rest := !rest / dim
  done;
  values

let encode_index dims values =
  let index = ref 0 in
  for position = 0 to Array.length dims - 1 do
    index := (!index * dims.(position)) + values.(position)
  done;
  !index

let decode_all dims dim = Array.init dim (fun index -> decode_index dims index)

let create_product ?mode_count (calibration : Calibration.Table.t) names =
  if names = [] then
    input_error
      "LRU/RST product-space model requires at least one calibrated qubit";
  let rec check_unique seen = function
    | [] -> ()
    | name :: rest ->
        if List.exists (String.equal name) seen then
          input_error
            "LRU/RST product-space model lists qubit %S more than once" name;
        check_unique (name :: seen) rest
  in
  check_unique [] names;
  let entries =
    List.map
      (fun name ->
        if String.trim name = "" then
          input_error
            "LRU/RST product-space model qubit name must not be empty";
        let qubit = Calibration.Table.qubit calibration name in
        let model = create qubit in
        let flux =
          match qubit.flux_modulation with
          | None -> None
          | Some _ -> Some (Qcis_flux.create qubit)
        in
        (qubit.mode, qubit.name, model, flux))
      names
  in
  let sorted =
    List.sort
      (fun (mode_a, _, _, _) (mode_b, _, _, _) -> compare mode_a mode_b)
      entries
  in
  (match mode_count with
  | None -> ()
  | Some count ->
      List.iter
        (fun (mode, name, _, _) ->
          if mode < 0 || mode >= count then
            input_error
              "LRU/RST product-space model qubit %S uses calibrated mode %d \
               outside circuit mode range 0..%d"
              name mode (count - 1))
        sorted);
  let count = List.length sorted in
  if count > max_product_qubits then
    input_error
      "LRU/RST product-space model supports at most %d qubits (got %d)"
      max_product_qubits count;
  List.iter
    (fun (mode_a, name_a, _, _) ->
      List.iter
        (fun (mode_b, name_b, _, _) ->
          if mode_a = mode_b && not (String.equal name_a name_b) then
            input_error
              "LRU/RST product-space model assigns calibrated mode %d to both %S and %S"
              mode_a name_a name_b)
        sorted)
    sorted;
  let dim =
    List.fold_left
      (fun dim (_, name, model, _) ->
        if model.dim > max_product_dim || dim > max_product_dim / model.dim then
          input_error
            "LRU/RST product-space dimension exceeds supported limit %d \
             (qubits %s; each qubit contributes 3 * resonator levels, got \
             %S with 3 * %d = %d levels)"
            max_product_dim
            (String.concat "," (List.map (fun (_, n, _, _) -> n) sorted))
            name model.levels model.dim;
        dim * model.dim)
      1 sorted
  in
  let dims =
    Array.of_list
      (List.concat_map
         (fun (_, _, model, _) -> [ 3; model.levels ])
         sorted)
  in
  let subsystem_levels = Array.to_list dims in
  let decoded = decode_all dims dim in
  let entries = Array.of_list sorted in
  let embed_local slot (model : t) (local : Linalg.matrix) =
    let local_levels = model.levels in
    let local_dim = Array.length local in
    let qubit_position = 2 * slot in
    let resonator_position = qubit_position + 1 in
    let matrix = Linalg.matrix_zero dim dim in
    for column = 0 to dim - 1 do
      let values = decoded.(column) in
      let local_column =
        (values.(qubit_position) * local_levels) + values.(resonator_position)
      in
      for local_row = 0 to local_dim - 1 do
        let value = local.(local_row).(local_column) in
        if value.Linalg.re <> 0.0 || value.Linalg.im <> 0.0 then begin
          let row_values = Array.copy values in
          row_values.(qubit_position) <- local_row / local_levels;
          row_values.(resonator_position) <- local_row mod local_levels;
          let row = encode_index dims row_values in
          matrix.(row).(column) <- value
        end
      done
    done;
    matrix
  in
  let add_into target source =
    for row = 0 to dim - 1 do
      for column = 0 to dim - 1 do
        target.(row).(column) <-
          Linalg.complex_add target.(row).(column) source.(row).(column)
      done
    done
  in
  let free_hamiltonian = Linalg.matrix_zero dim dim in
  let static_hamiltonian = Linalg.matrix_zero dim dim in
  Array.iteri
    (fun slot (_, _, model, flux) ->
      match flux with
      | Some (flux : Qcis_flux.t) ->
          add_into free_hamiltonian
            (embed_local slot model flux.free_local_hamiltonian);
          add_into static_hamiltonian
            (embed_local slot model flux.static_local_hamiltonian)
      | None ->
          let qubit_energies =
            qutrit_energies ~f01_ghz:model.qubit_f01_ghz
              ~anharmonicity_ghz:model.anharmonicity_ghz
          in
          for row = 0 to dim - 1 do
            let qubit_level = decoded.(row).(2 * slot) in
            let resonator_level = decoded.(row).((2 * slot) + 1) in
            let energy =
              qubit_energies.(qubit_level)
              +. (float_of_int resonator_level
                 *. two_pi *. model.resonator_frequency_ghz)
            in
            free_hamiltonian.(row).(row) <-
              Linalg.complex_add free_hamiltonian.(row).(row)
                (Linalg.complex energy 0.0)
          done)
    entries;

  let embed_collapse slot model =
    let resonator_position = (2 * slot) + 1 in
    let scale = Float.sqrt model.kappa_per_ns in
    let matrix = Linalg.matrix_zero dim dim in
    for column = 0 to dim - 1 do
      let values = decoded.(column) in
      let resonator_level = values.(resonator_position) in
      if resonator_level > 0 then begin
        let row_values = Array.copy values in
        row_values.(resonator_position) <- resonator_level - 1;
        let row = encode_index dims row_values in
        matrix.(row).(column) <-
          Linalg.complex
            (scale *. Float.sqrt (float_of_int resonator_level))
            0.0
      end
    done;
    matrix
  in
  let product_qubits =
    List.map
      (fun (mode, name, model, flux) ->
        { pq_name = name; pq_mode = mode; pq_model = model; pq_flux = flux })
      sorted
  in
  let collapse_operators =
    List.mapi (fun slot (_, _, model, _) -> embed_collapse slot model) sorted
  in
  {
    p_qubits = product_qubits;
    p_subsystem_levels = subsystem_levels;
    p_dim = dim;
    p_free_hamiltonian = free_hamiltonian;
    p_static_hamiltonian = static_hamiltonian;
    p_collapse_operators = collapse_operators;
  }

let product_slot (product : product) name =
  let rec find index = function
    | [] ->
        input_error
          "LRU/RST product-space model does not contain qubit %S" name
    | (qubit : product_qubit) :: rest ->
        if String.equal qubit.pq_name name then index
        else find (index + 1) rest
  in
  find 0 product.p_qubits

let product_qubit product name =
  let slot = product_slot product name in
  List.nth product.p_qubits slot

let product_dims (product : product) =
  Array.of_list product.p_subsystem_levels

let embed_local_operator (product : product) slot (local : Linalg.matrix) =
  if slot < 0 || slot >= List.length product.p_qubits then
    input_error "LRU/RST product-space slot %d is out of range" slot;
  let model = (List.nth product.p_qubits slot).pq_model in
  let dims = product_dims product in
  let dim = product.p_dim in
  let decoded = decode_all dims dim in
  let local_levels = model.levels in
  let local_dim = Array.length local in
  if local_dim <> 3 * local_levels then
    input_error
      "LRU/RST local operator dimension %d does not match 3 * %d for qubit %S"
      local_dim local_levels model.qubit_name;
  let qubit_position = 2 * slot in
  let resonator_position = qubit_position + 1 in
  let matrix = Linalg.matrix_zero dim dim in
  for column = 0 to dim - 1 do
    let values = decoded.(column) in
    let local_column =
      (values.(qubit_position) * local_levels) + values.(resonator_position)
    in
    for local_row = 0 to local_dim - 1 do
      let value = local.(local_row).(local_column) in
      if value.Linalg.re <> 0.0 || value.Linalg.im <> 0.0 then begin
        let row_values = Array.copy values in
        row_values.(qubit_position) <- local_row / local_levels;
        row_values.(resonator_position) <- local_row mod local_levels;
        let row = encode_index dims row_values in
        matrix.(row).(column) <- value
      end
    done
  done;
  matrix

let product_exchange_operator (product : product) ~qubit ~kind =
  let slot = product_slot product qubit in
  let dims = product_dims product in
  let dim = product.p_dim in
  let decoded = decode_all dims dim in
  let qubit_position = 2 * slot in
  let resonator_position = qubit_position + 1 in
  let qubit_a, resonator_a, qubit_b, resonator_b =
    match kind with
    | F_lru -> (2, 0, 1, 1)
    | E_rst -> (1, 0, 0, 1)
  in
  let matrix = Linalg.matrix_zero dim dim in
  for column = 0 to dim - 1 do
    let values = decoded.(column) in
    if
      values.(qubit_position) = qubit_b
      && values.(resonator_position) = resonator_b
    then begin
      let row_values = Array.copy values in
      row_values.(qubit_position) <- qubit_a;
      row_values.(resonator_position) <- resonator_a;
      let row = encode_index dims row_values in
      matrix.(row).(column) <- Linalg.complex_one;
      matrix.(column).(row) <- Linalg.complex_one
    end
  done;
  matrix

let product_coupling_operator (product : product) ~qubit ~kind sideband =
  validate_sideband sideband;
  let g_tilde = two_pi *. sideband.effective_coupling_ghz in
  Linalg.matrix_scale (Linalg.complex g_tilde 0.0)
    (product_exchange_operator product ~qubit ~kind)
