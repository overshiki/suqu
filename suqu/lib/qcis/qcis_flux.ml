open Linalg
open Frontend

type t = {
  qubit_name : string;
  resonator_levels : int;
  ec_ghz : float;
  ej0_ghz : float;
  flux_bias_phi0 : float;
  modulation_amplitude_phi0 : float;
  resonator_frequency_ghz : float;
  kappa_per_ns : float;
  coupling_ghz : float;
  transmon_workspace_dim : int;
  transmon_energies_rad : float array;
  projected_operators : Linalg.matrix array;
  base_coefficients : float array;
  static_transmon : Linalg.matrix;
  charge_operator : Linalg.matrix;
  static_local_hamiltonian : Linalg.matrix;
  free_local_hamiltonian : Linalg.matrix;
  flux_operators : Linalg.matrix list;
}

let two_pi = 2.0 *. Float.pi
let transmon_workspace_dim = 11
let min_ej_ghz = 1.0e-10

let real_zero n = Array.make_matrix n n 0.0

let real_identity n =
  let m = real_zero n in
  for i = 0 to n - 1 do
    m.(i).(i) <- 1.0
  done;
  m

let real_transpose (m : real_matrix) =
  let rows = Array.length m in
  let cols = Array.length m.(0) in
  Array.init cols (fun i -> Array.init rows (fun j -> m.(j).(i)))

let real_scale factor m =
  Array.map (Array.map (fun value -> factor *. value)) m

let real_mul (a : real_matrix) (b : real_matrix) =
  let n = Array.length a in
  Array.init n (fun i ->
      Array.init n (fun j ->
          let sum = ref 0.0 in
          for k = 0 to n - 1 do
            sum := !sum +. (a.(i).(k) *. b.(k).(j))
          done;
          !sum))

let real_power m exponent =
  let n = Array.length m in
  let result = ref (real_identity n) in
  for _ = 1 to exponent do
    result := real_mul !result m
  done;
  !result

let fock_annihilation n =
  Array.init n (fun row ->
      Array.init n (fun col ->
          if col = row + 1 then sqrt (float_of_int col) else 0.0))

let complex_of_real_real (m : real_matrix) : Linalg.matrix =
  Linalg.complex_of_real_matrix m

let complex_zero n = Linalg.matrix_zero n n

let complex_of_antisymmetric (m : real_matrix) : Linalg.matrix =
  Array.map (Array.map (fun value -> Linalg.complex 0.0 (-.value))) m

let complex_scale scalar (m : Linalg.matrix) = Linalg.matrix_scale scalar m
let complex_add = Linalg.matrix_add
let complex_transpose = Linalg.matrix_transpose
let identity_complex n = Linalg.matrix_identity n

let resonator_operators levels =
  let b = complex_zero levels in
  for level = 1 to levels - 1 do
    b.(level - 1).(level) <- Linalg.complex (sqrt (float_of_int level)) 0.0
  done;
  let b_dag = complex_transpose b in
  (b, b_dag)

let resonator_phase levels =
  let b, b_dag = resonator_operators levels in
  complex_add b b_dag

let resonator_number levels =
  let m = complex_zero levels in
  for level = 0 to levels - 1 do
    m.(level).(level) <- Linalg.complex (float_of_int level) 0.0
  done;
  m

let complex_kron (a : Linalg.matrix) (b : Linalg.matrix) =
  matrix_kron a b

let sorted_eigenvectors (real_symmetric : real_matrix) =
  let eigenvalues, vectors = jacobi_symmetric real_symmetric in
  let n = Array.length eigenvalues in
  let order =
    Array.init n (fun i -> i)
    |> Array.to_list
    |> List.sort (fun left right ->
           compare eigenvalues.(left) eigenvalues.(right))
    |> Array.of_list
  in
  let sorted_values = Array.init n (fun i -> eigenvalues.(order.(i))) in
  let sorted_vectors =
    Array.init n (fun row ->
        Array.init n (fun col -> vectors.(row).(order.(col))))
  in
  (* Fix a deterministic eigenvector gauge: the largest-magnitude component
     (smallest index on ties) is positive. *)
  for col = 0 to n - 1 do
    let pivot = ref 0 in
    for row = 1 to n - 1 do
      if Float.abs sorted_vectors.(row).(col)
         > Float.abs sorted_vectors.(!pivot).(col)
      then pivot := row
    done;
    if sorted_vectors.(!pivot).(col) < 0.0 then
      for row = 0 to n - 1 do
        sorted_vectors.(row).(col) <- -. sorted_vectors.(row).(col)
      done
  done;
  (sorted_values, sorted_vectors)

let project_operator (vectors : real_matrix) (op : real_matrix)
    ~input_dim ~output_dim =
  Array.init output_dim (fun i ->
      Array.init output_dim (fun j ->
          let sum = ref 0.0 in
          for p = 0 to input_dim - 1 do
            for q = 0 to input_dim - 1 do
              sum :=
                !sum
                +. (vectors.(p).(i) *. op.(p).(q) *. vectors.(q).(j))
            done
          done;
          !sum))

let coefficient_values ~ec_ghz ~ej_ghz =
  let ec_rad = two_pi *. ec_ghz in
  let ej_rad = two_pi *. ej_ghz in
  let harmonic = sqrt (8.0 *. ec_rad *. ej_rad) in
  let phi_scale = sqrt (4.0 *. ec_rad /. harmonic) in
  let phi2 = phi_scale *. phi_scale in
  let phi4 = phi2 *. phi2 in
  let phi6 = phi4 *. phi2 in
  let phi8 = phi4 *. phi4 in
  [|
    harmonic;
    (-. ej_rad) *. phi4 /. 24.0;
    ej_rad *. phi6 /. 720.0;
    (-. ej_rad) *. phi8 /. 40320.0;
  |]

let ej_from_phi ~ej0_ghz ~phi_phi0 =
  ej0_ghz *. abs_float (cos (Float.pi *. phi_phi0))

let require_positive_finite path value =
  if not (Float.is_finite value) || not (value > 0.0) then
    input_error "flux model field %S must be positive and finite (got %g)" path
      value

let ej_ghz (t : t) ~phi_phi0 = ej_from_phi ~ej0_ghz:t.ej0_ghz ~phi_phi0

let checked_ej (t : t) ~phi_phi0 =
  let ej = ej_ghz t ~phi_phi0 in
  if not (Float.is_finite ej) || ej <= min_ej_ghz then
    input_error
      "flux modulation for qubit %S reaches a Josephson node (Ej=%g GHz at \
       phi=%g Phi_0); reduce modulation_amplitude_phi0 or change the bias"
      t.qubit_name ej phi_phi0;
  ej

let coefficient_deltas_from_ej_ghz (t : t) ~ej_ghz =
  require_positive_finite (t.qubit_name ^ ".flux_modulation.transmon_ej") ej_ghz;
  let values = coefficient_values ~ec_ghz:t.ec_ghz ~ej_ghz in
  Array.init 4 (fun index -> values.(index) -. t.base_coefficients.(index))

let coefficient_deltas (t : t) ~phi_phi0 =
  let ej = checked_ej t ~phi_phi0 in
  coefficient_deltas_from_ej_ghz t ~ej_ghz:ej

let create (qubit : Calibration.qubit) : t =
  let flux =
    match qubit.flux_modulation with
    | Some flux -> flux
    | None ->
        input_error "qubit %S has no flux_modulation calibration"
          qubit.name
  in
  let resonator =
    match qubit.resonator with
    | Some resonator -> resonator
    | None ->
        input_error
          "qubit %S requires resonator calibration for the flux-modulated model"
          qubit.name
  in
  require_positive_finite (qubit.name ^ ".flux_modulation.ec_ghz") flux.ec_ghz;
  require_positive_finite (qubit.name ^ ".flux_modulation.ej0_ghz") flux.ej0_ghz;
  require_positive_finite
    (qubit.name ^ ".flux_modulation.modulation_amplitude_phi0")
    flux.modulation_amplitude_phi0;
  if not (Float.is_finite flux.flux_bias_phi0) then
    input_error
      "flux model field %S must be finite (got %g)"
      (qubit.name ^ ".flux_modulation.flux_bias_phi0")
      flux.flux_bias_phi0;
  let ej_bias =
    ej_from_phi ~ej0_ghz:flux.ej0_ghz ~phi_phi0:flux.flux_bias_phi0
  in
  if not (Float.is_finite ej_bias) || ej_bias <= min_ej_ghz then
    input_error
      "flux model field %S selects a Josephson node for qubit %S"
      (qubit.name ^ ".flux_modulation.flux_bias_phi0")
      qubit.name;
  let workspace = transmon_workspace_dim in
  let annihilation = fock_annihilation workspace in
  let creation = real_transpose annihilation in
  let phase =
    Array.init workspace (fun i ->
        Array.init workspace (fun j -> annihilation.(i).(j) +. creation.(i).(j)))
  in
  let number = real_zero workspace in
  for i = 0 to workspace - 1 do
    number.(i).(i) <- float_of_int i
  done;
  let phase4 = real_power phase 4 in
  let phase6 = real_power phase 6 in
  let phase8 = real_power phase 8 in
  let raw_operators = [| number; phase4; phase6; phase8 |] in
  let base_coefficients =
    coefficient_values ~ec_ghz:flux.ec_ghz ~ej_ghz:ej_bias
  in
  let static_workspace = real_zero workspace in
  Array.iteri
    (fun index coefficient ->
      let operator = real_scale coefficient raw_operators.(index) in
      for row = 0 to workspace - 1 do
        for col = 0 to workspace - 1 do
          static_workspace.(row).(col) <-
            static_workspace.(row).(col) +. operator.(row).(col)
        done
      done)
    base_coefficients;
  let eigenvalues, vectors = sorted_eigenvectors static_workspace in
  let projected_real =
    Array.map
      (fun op ->
        project_operator vectors op ~input_dim:workspace ~output_dim:3)
      raw_operators
  in
  let projected_operators =
    Array.map complex_of_real_real projected_real
  in
  let transmon_static_real =
    Array.init 3 (fun i ->
        Array.init 3 (fun j ->
            let sum = ref 0.0 in
            for k = 0 to 3 do
              sum :=
                !sum
                +. (base_coefficients.(k) *. projected_real.(k).(i).(j))
            done;
            !sum))
  in
  let transmon_static = complex_of_real_real transmon_static_real in
  let charge_real =
    project_operator vectors
      (Array.map (Array.map (fun value -> value *. 0.5))
         (Array.init workspace (fun i ->
              Array.init workspace (fun j ->
                  annihilation.(i).(j) -. creation.(i).(j)))))
      ~input_dim:workspace ~output_dim:3
  in
  let charge_operator = complex_of_antisymmetric charge_real in
  let resonator_levels = resonator.levels in
  let identity_q = identity_complex 3 in
  let identity_r = identity_complex resonator_levels in
  let lift_qutrit op = complex_kron op identity_r in
  let lift_resonator op = complex_kron identity_q op in
  let flux_operators =
    List.init 4 (fun index ->
        lift_qutrit projected_operators.(index))
  in
  let transmon_local = lift_qutrit transmon_static in
  let resonator_diag =
    lift_resonator (resonator_number resonator_levels)
  in
  let resonator_h =
    complex_scale (Linalg.complex (two_pi *. resonator.frequency_ghz) 0.0)
      resonator_diag
  in
  let free_local = complex_add transmon_local resonator_h in
  let phase_r = resonator_phase resonator_levels in
  let charge_coupled =
    complex_scale (Linalg.complex 2.0 0.0) charge_operator
  in
  let coupling =
    complex_scale
      (Linalg.complex (two_pi *. resonator.coupling_ghz) 0.0)
      (complex_kron charge_coupled phase_r)
  in
  let static_local = complex_add free_local coupling in
  let transmon_energies_rad = eigenvalues in
  {
    qubit_name = qubit.name;
    resonator_levels;
    ec_ghz = flux.ec_ghz;
    ej0_ghz = flux.ej0_ghz;
    flux_bias_phi0 = flux.flux_bias_phi0;
    modulation_amplitude_phi0 = flux.modulation_amplitude_phi0;
    resonator_frequency_ghz = resonator.frequency_ghz;
    kappa_per_ns = resonator.kappa_per_ns;
    coupling_ghz = resonator.coupling_ghz;
    transmon_workspace_dim = workspace;
    transmon_energies_rad;
    projected_operators;
    base_coefficients;
    static_transmon = transmon_static;
    charge_operator;
    static_local_hamiltonian = static_local;
    free_local_hamiltonian = free_local;
    flux_operators;
  }

let local_dim (t : t) = 3 * t.resonator_levels

let pulse_flux_phi0 (t : t) (pulse : Calibration.Sideband.t) ~envelope
    ~local_time_ns =
  t.flux_bias_phi0
  +. (t.modulation_amplitude_phi0 *. envelope local_time_ns
     *. cos (two_pi *. pulse.frequency_ghz *. local_time_ns))

let transmon_energy_differences_ghz (t : t) =
  Array.init 3 (fun index ->
      (t.transmon_energies_rad.(index) -. t.transmon_energies_rad.(0))
      /. two_pi)
