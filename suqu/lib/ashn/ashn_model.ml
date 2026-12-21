open Compilation

(* AshN effective model (P106).  See ashn_model.mli for the pinned
   conventions: angular 2*pi*GHz units, q0 left (x) q1 right tensor order,
   physical exp(-i H t) evolution, and the P104 Weyl chamber. *)

type controls = {
  detuning : float;
  exchange : float;
  omega1 : float;
  omega2 : float;
  duration_ns : float;
}

(* Paper constants and validation tolerances. *)
let b_omega_over_exchange = 2.238
let b_weyl_target = (Float.pi /. 4.0, Float.pi /. 8.0, 0.0)
let b_weyl_tolerance = 3.0e-4
let b_control_ratio_tolerance = 1.0e-3
let b_angle_tolerance = 1.0e-6
let b_zero_tolerance = 1.0e-9
let paper_exchange_over_2pi_ghz = 6.25e-3
let paper_b_duration_ns = 40.0
let supported_levels = (2, 2)

let angular_from_cyclic_ghz frequency = 2.0 *. Float.pi *. frequency
let angular_from_cyclic_mhz frequency = angular_from_cyclic_ghz (frequency *. 1.0e-3)

let finite_or_invalid name value =
  if not (Float.is_finite value) then
    invalid_arg (Printf.sprintf "Ashn_model: %s must be finite" name)

let validate_controls (controls : controls) =
  finite_or_invalid "detuning" controls.detuning;
  finite_or_invalid "exchange" controls.exchange;
  finite_or_invalid "omega1" controls.omega1;
  finite_or_invalid "omega2" controls.omega2;
  finite_or_invalid "duration_ns" controls.duration_ns;
  if controls.exchange <= 0.0 then
    invalid_arg "Ashn_model: exchange must be positive";
  if controls.duration_ns <= 0.0 then
    invalid_arg "Ashn_model: duration_ns must be positive"

let validate_levels ~q0 ~q1 =
  if q0 <> fst supported_levels || q1 <> snd supported_levels then
    invalid_arg
      (Printf.sprintf
         "Ashn_model: unsupported truncation (%d,%d); the effective model is \
          exactly 2 levels per qubit (no leakage subspace)"
         q0 q1)

let angle_of_controls controls = controls.exchange *. controls.duration_ns

let validate_b_point (controls : controls) =
  validate_controls controls;
  let angle = angle_of_controls controls in
  if Float.abs (angle -. (Float.pi /. 2.0)) > b_angle_tolerance then
    invalid_arg "Ashn_model: B point requires exchange * duration_ns = pi/2";
  let ratio = controls.omega1 /. controls.exchange in
  if Float.abs (ratio -. b_omega_over_exchange) > b_control_ratio_tolerance then
    invalid_arg "Ashn_model: B point requires omega1 / exchange = 2.238";
  if Float.abs controls.omega2 > b_zero_tolerance then
    invalid_arg "Ashn_model: B point requires omega2 = 0";
  if Float.abs controls.detuning > b_zero_tolerance then
    invalid_arg "Ashn_model: B point requires detuning = 0"

let controls ?(detuning = 0.0) ?(omega2 = 0.0) ~exchange ~omega1 ~duration_ns () =
  { detuning; exchange; omega1; omega2; duration_ns }

let b_controls ?(detuning = 0.0) ?(omega2 = 0.0) ~exchange ~duration_ns () =
  let record =
    {
      detuning;
      exchange;
      omega1 = b_omega_over_exchange *. exchange;
      omega2;
      duration_ns;
    }
  in
  validate_controls record;
  record

(* Two-qubit operator construction. *)
let sum_terms terms =
  match terms with
  | [] -> invalid_arg "Ashn_model: empty Hamiltonian term list"
  | first :: rest -> List.fold_left matrix_add first rest

let weighted_term coefficient operator =
  matrix_scale (complex coefficient 0.0) operator

let z_i = matrix_kron pauli_z pauli_i
let i_z = matrix_kron pauli_i pauli_z
let x_x = matrix_kron pauli_x pauli_x
let y_y = matrix_kron pauli_y pauli_y
let x_i = matrix_kron pauli_x pauli_i
let i_x = matrix_kron pauli_i pauli_x
let y_i = matrix_kron pauli_y pauli_i
let i_y = matrix_kron pauli_i pauli_y
let z_i_plus_i_z = matrix_add z_i i_z

let effective_hamiltonian (controls : controls) =
  validate_controls controls;
  sum_terms
    [
      weighted_term (controls.detuning /. 2.0) z_i_plus_i_z;
      weighted_term (controls.exchange /. 2.0) (matrix_add x_x y_y);
      weighted_term (controls.omega1 /. 2.0) x_i;
      weighted_term (controls.omega2 /. 2.0) i_x;
    ]

let propagator controls =
  let hamiltonian = effective_hamiltonian controls in
  let generator =
    matrix_scale (complex 0.0 (-.controls.duration_ns)) hamiltonian
  in
  matrix_exp generator

let check_carrier ~carrier_angular ~duration_ns =
  finite_or_invalid "carrier_angular" carrier_angular;
  finite_or_invalid "duration_ns" duration_ns;
  if duration_ns <= 0.0 then
    invalid_arg "Ashn_model: duration_ns must be positive"

let rotating_transform ~carrier_angular ~duration_ns =
  check_carrier ~carrier_angular ~duration_ns;
  let exponent =
    complex 0.0 (-.(carrier_angular *. duration_ns /. 2.0))
  in
  matrix_exp (matrix_scale exponent z_i_plus_i_z)

let lab_hamiltonian (controls : controls) ~carrier_angular ~time_ns =
  validate_controls controls;
  finite_or_invalid "carrier_angular" carrier_angular;
  finite_or_invalid "time_ns" time_ns;
  let theta = carrier_angular *. time_ns in
  let cosine = Float.cos theta in
  let sine = Float.sin theta in
  let drive_x =
    matrix_add
      (weighted_term cosine x_i)
      (weighted_term sine y_i)
  in
  let drive_i =
    matrix_add
      (weighted_term cosine i_x)
      (weighted_term sine i_y)
  in
  sum_terms
    [
      weighted_term ((carrier_angular +. controls.detuning) /. 2.0) z_i_plus_i_z;
      weighted_term (controls.exchange /. 2.0) (matrix_add x_x y_y);
      weighted_term (controls.omega1 /. 2.0) drive_x;
      weighted_term (controls.omega2 /. 2.0) drive_i;
    ]

let lab_propagator controls ~carrier_angular =
  let transform =
    rotating_transform ~carrier_angular ~duration_ns:controls.duration_ns
  in
  matrix_mul transform (propagator controls)
