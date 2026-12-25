(** Full flux-modulated transmon-resonator sideband model.

    This is an alternative calibrated model selected by the optional
    per-qubit [flux_modulation] calibration object.  When that object is
    absent, reset instructions keep the default effective RWA model in
    {!Qcis_sideband}.  The full model builds a three-level transmon
    eigenbasis at the static flux bias in a fixed 11-dimensional harmonic
    oscillator workspace (the same workspace size used by the Hamiltonian
    builder), keeps the resonator levels from the calibration, and represents
    the time-dependent Josephson energy [Ej(Phi(t))] in that fixed basis.
    All Hamiltonian matrices are in rad/ns. *)

type t = private {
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
(** Validated per-qubit full flux model.  [projected_operators] and
    [projected_operators] hold the four projected transmon operators (number,
    phase^4, phase^6, phase^8) in the three-level eigenbasis at the bias;
    [flux_operators] lift the same four operators with the resonator
    identity; [base_coefficients] are their static
    coefficients in rad/ns; [static_local_hamiltonian] also includes the
    resonator frequency and the fixed base charge coupling; [free_local_hamiltonian]
    excludes the charge coupling. *)

val transmon_workspace_dim : int
(** Fixed transmon harmonic-oscillator workspace dimension (11). *)

val create : Calibration.qubit -> t
(** Build the full flux model for one calibrated qubit.  Requires
    [qubit.flux_modulation] and [qubit.resonator].  Rejects non-positive or
    non-finite inputs, a static Josephson node, and a coupling that is not
    positive. *)

val local_dim : t -> int
(** [3 * resonator_levels], with basis index [q * L + r]. *)

val ej_ghz : t -> phi_phi0:float -> float
(** [ej0_ghz * |cos(pi * phi_phi0)|] in cycles GHz. *)

val coefficient_deltas : t -> phi_phi0:float -> float array
(** Difference in the four transmon coefficient functions from their static
    bias values, in rad/ns, for the instantaneous reduced flux [phi_phi0].
    Rejects a Josephson node at zero Josephson energy. *)

val coefficient_deltas_from_ej_ghz : t -> ej_ghz:float -> float array
(** Same as {!coefficient_deltas} but from an already-computed positive
    [ej_ghz]. *)

val pulse_flux_phi0 :
  t ->
  Calibration.Sideband.t ->
  envelope:(float -> float) ->
  local_time_ns:float ->
  float
(** Reduced-flux trajectory contribution for one pulse:
    [flux_bias_phi0 + modulation_amplitude_phi0 * envelope local_time *
    cos(2*pi*frequency_ghz*local_time_ns)].  The envelope is supplied by the
    caller so it can be sampled on the same global grid as the evolution. *)

val transmon_energy_differences_ghz : t -> float array
(** Static transmon qutrit transition energies [0, E1-E0, E2-E0] in cycles
    GHz, for diagnostics and independent fixtures. *)
