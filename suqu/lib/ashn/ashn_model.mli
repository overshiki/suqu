(** AshN effective two-qubit physical model and conventions.

    This module pins the model used by every AshN compilation and validation
    fixture before any instruction-set lowering exists:

    {[
      H/(hbar) = Delta (ZI + IZ)/2
               + g (XX + YY)/2
               + Omega1(t) XI/2
               + Omega2(t) IX/2
    ]}

    Conventions:
    - All Hamiltonian/control values in [controls] are angular frequencies in
      [2*pi*GHz] (numerically rad/ns); durations are in ns.  Use
      [angular_from_cyclic_ghz] or [angular_from_cyclic_mhz] when converting
      the cyclic MHz formulas printed in the AshN paper.
    - Tensor order is qubit 0 leftmost and qubit 1 rightmost, matching the
      rest of Suqu: [ZI = Z (x) I], [XI = X (x) I], etc.  The computational
      basis order is |00>, |01>, |10>, |11>.
    - Time evolution uses the physical Schrodinger sign
      [U(tau) = exp(-i H tau)] for constant controls.  Weyl coordinates follow
      the P104 KAK convention [U_W(a,b,c) = exp(i (a XX + b YY + c ZZ))] with
      the canonical chamber [a >= b >= |c|].
    - The effective model is exactly two levels per qubit (4x4 total), with
      no leakage subspace.  Transmon leakage requires a later physical model;
      [validate_levels] rejects any other truncation instead of silently
      projecting.
    - The paper's B point is [g*tau = pi/2], [Delta = Omega2 = 0] and
      [Omega1/g = 2.238].  With that rounded ratio the exact propagator has
      KAK coordinates [(pi/4, 0.392609, 0)]; its B target
      [(pi/4, pi/8, 0)] deviation is ~9.01e-5, covered by
      [b_weyl_tolerance]. *)

type controls = {
  detuning : float;  (** Delta, angular frequency (2*pi*GHz). *)
  exchange : float;  (** g, angular exchange coupling (2*pi*GHz). *)
  omega1 : float;  (** Omega1, drive amplitude on qubit 0, XI term. *)
  omega2 : float;  (** Omega2, drive amplitude on qubit 1, IX term. *)
  duration_ns : float;  (** Pulse duration tau in ns. *)
}

(** {2 Units and paper constants} *)

val angular_from_cyclic_ghz : float -> float
(** Multiply a cyclic GHz frequency by [2*pi] to obtain the angular value
    used by [controls] and the Hamiltonian matrices. *)

val angular_from_cyclic_mhz : float -> float
(** Same conversion for cyclic MHz inputs (the unit used in Table 1). *)

val b_omega_over_exchange : float
(** Paper B-point drive ratio [Omega1/g = 2.238]. *)

val b_weyl_target : float * float * float
(** Ideal B-gate Weyl coordinates [(pi/4, pi/8, 0)]. *)

val b_weyl_tolerance : float
(** Maximum coordinate deviation of the [Omega1/g = 2.238] B propagator
    from [b_weyl_target] (~9.01e-5). *)

val b_control_ratio_tolerance : float
(** Tolerance on [Omega1/g] for [validate_b_point]; accepts the rounded
    paper table ratio 13.99/6.25 = 2.2384 as well as the model constant. *)

val b_angle_tolerance : float
(** Tolerance on [exchange * duration_ns] against [pi/2] for B point. *)

val b_zero_tolerance : float
(** Tolerance for the B-point zero conditions on [detuning] and [omega2]. *)

val paper_exchange_over_2pi_ghz : float
(** Paper Table 1 reference [g/2pi = 6.25 MHz] in GHz. *)

val paper_b_duration_ns : float
(** Paper Table 1 reference B duration, 40 ns. *)

val supported_levels : int * int
(** The only supported truncation, [(2, 2)]. *)

(** {2 Validation} *)

val validate_levels : q0:int -> q1:int -> unit
(** Accept only [(2, 2)]; reject any other truncation with [Invalid_argument]
    naming the unsupported truncation (the effective model has no leakage
    subspace). *)

val validate_controls : controls -> unit
(** Check that all fields are finite, [exchange > 0.0] and
    [duration_ns > 0.0].  Raise [Invalid_argument] otherwise. *)

val validate_b_point : controls -> unit
(** Validate controls against the paper B point: [g*tau = pi/2],
    [Omega1/g = 2.238], [Omega2 = 0], [Delta = 0], within the documented
    tolerances.  Raise [Invalid_argument] otherwise. *)

val angle_of_controls : controls -> float
(** Dimensionless exchange angle [g * duration_ns] in radians. *)

(** {2 Model matrices and propagators} *)

val controls :
  ?detuning:float ->
  ?omega2:float ->
  exchange:float ->
  omega1:float ->
  duration_ns:float ->
  unit ->
  controls
(** Build a control record; omitted detuning/omega2 default to zero. *)

val b_controls :
  ?detuning:float ->
  ?omega2:float ->
  exchange:float ->
  duration_ns:float ->
  unit ->
  controls
(** Build a B-ratio control record with [omega1 = 2.238 * exchange].  The
    duration is not forced; use [validate_b_point] when the [g*tau = pi/2]
    relation is required. *)

val effective_hamiltonian : controls -> Compilation.matrix
(** 4x4 rotating-frame Hamiltonian in angular units (2*pi*GHz). *)

val propagator : controls -> Compilation.matrix
(** Constant-control propagator [exp(-i H tau)]. *)

val rotating_transform : carrier_angular:float -> duration_ns:float -> Compilation.matrix
(** Local frame transformation [R(tau) = exp(-i omega_d tau (ZI+IZ)/2)]
    between the lab and rotating frames. *)

val lab_hamiltonian :
  controls -> carrier_angular:float -> time_ns:float -> Compilation.matrix
(** Lab-frame Hamiltonian at [time_ns], including the drive carrier
    [omega_d], for convention/fixture validation:
    [H_lab(t) = (omega_d + Delta)/2 (ZI+IZ) + g/2 (XX+YY)
      + Omega1/2 (cos(omega_d t) XI + sin(omega_d t) YI)
      + Omega2/2 (cos(omega_d t) IX + sin(omega_d t) IY)]. *)

val lab_propagator : controls -> carrier_angular:float -> Compilation.matrix
(** Lab-frame propagator [R(tau) * U_rot(tau)].  It agrees with direct
    time-ordered integration of [lab_hamiltonian] up to numerical
    integration tolerance; this pins the sign/phase convention of the
    rotating-frame drive terms. *)
