(** Effective rotating-wave single-qubit sideband model for QCIS reset
    instructions ([LRU], [RST], and [ERST]).

    The paper's [f-LRU] and [e-RST] pulses are modelled as effective
    parametric sideband exchanges between the qubit qutrit
    {![g, e, f]} and the readout resonator.  The product basis is ordered
    qubit-major:
    [|q, r> = q * levels + r] with [q = 0 (g), 1 (e), 2 (f)] and
    [r = 0 .. levels - 1], so [dim = 3 * levels].  All matrix entries are
    in rad/ns (except the collapse operator, which carries
    [sqrt(kappa_per_ns)]), while frequencies in the calibration table are
    cycles GHz and are converted with [2*pi].

    For each subpulse (frequency [frequency_ghz], calibrated effective
    coupling [g_tilde = effective_coupling_ghz] in cycles GHz, total window
    [duration_ns] with per-side [padding_ns], active window
    [tau = duration_ns - 2*padding_ns], active time [t' = t - padding_ns]):

    - [F_lru] couples [|f,0>] and [|e,1>];
    - [E_rst] couples [|e,0>] and [|g,1>];
    - the effective RWA interaction Hamiltonian is
      [H(t) = g_tilde * Omega(t) * E_kind] in rad/ns where
      [E_kind = |a,0><b,1| + |b,1><a,0|] and [Omega(t)] is the unit-peak
      erf flat-top or table envelope sampled only inside the active
      window and zero in the padding.
      The calibrated Rabi angular frequency is [2 * g_tilde] and a
      constant [Omega = 1] pulse reaches its first population minimum at
      [g_tilde * tau = pi/2].
    - the calibrated sideband frequency selects the interaction frame at
      resonance; the free product-space Hamiltonian [free_hamiltonian] is
      exposed for inspecting basis conventions, while
      [static_hamiltonian] is the zero interaction-frame Hamiltonian
      used by evolution emission.

    Resonator relaxation is the Lindblad collapse
    [L = sqrt(kappa_per_ns) * (I_qubit (x) b)] where [b] is the resonator
    annihilation operator with [b |r> = sqrt(r) |r-1>].  No qubit decay
    or dephasing is included unless calibrations/specifications add one
    later.  All reset values are calibration inputs; no chip constants
    are assumed. *)

(** Which sideband transition a pulse drives. *)
type kind =
  | F_lru
  | E_rst

val kind_name : kind -> string

(** Validated single-qubit product-space model. *)
type t = private {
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

val create : Calibration.qubit -> t
(** Build the qutrit (x) resonator model from a calibration qubit.  Requires
    [resonator] metadata, [levels >= 2], and finite positive physical
    parameters; validates any present [lru]/[rst] sideband descriptors with
    [validate_sideband]. *)

val validate_sideband : Calibration.Sideband.t -> unit
(** Re-check all sideband descriptor invariants on a directly-built value:
    positive finite [frequency_ghz], [effective_coupling_ghz], [duration_ns],
    non-negative finite [padding_ns] with positive active window, and a valid
    erf flat-top or table shape over the active window. *)

(** Operator accessors. *)
val exchange_operator : t -> kind -> Linalg.matrix
(** Bare Hermitian exchange [|a,0><b,1| + |b,1><a,0|] with unit entries. *)

val coupling_operator : t -> kind:kind -> Calibration.Sideband.t -> Linalg.matrix
(** [g_tilde * exchange_operator t kind] with
    [g_tilde = 2*pi*effective_coupling_ghz] in rad/ns. *)

(** Calibrated reset pulse descriptor. *)
type pulse = private {
  kind : kind;
  sideband : Calibration.Sideband.t;
  start_ns : float;
  duration_ns : float;
  padding_ns : float;
  active_duration_ns : float;
  frequency_rad_per_ns : float;
  effective_coupling_rad_per_ns : float;
}

val pulse_of_sideband :
  kind:kind -> start_ns:float -> Calibration.Sideband.t -> pulse
(** Strictly validate and wrap one subpulse; [start_ns] is the offset of its
    total window in the reset sequence. *)

val lru_pulse : t -> pulse
(** One [F_lru] pulse starting at 0; raises [Input_error] when the qubit has
    no [lru] descriptor. *)

val rst_pulses : t -> pulse list
(** The sequential [F_lru] then [E_rst] pulses, with the second starting at
    the end of the first total window (no hidden idle); raises [Input_error]
    when the qubit has no [rst] descriptor. *)

val erst_pulse : t -> pulse
(** One standalone [E_rst] pulse starting at 0 using the calibration's
    [rst.e_rst] descriptor; raises [Input_error] when the qubit has no [rst]
    descriptor. *)

val default_sample_dt : float
(** Default upper bound on the sample spacing in ns (0.05 ns); each pulse
    also gets at least 20 intervals. *)

val sample_pulse : pulse -> float array -> float array
(** Sample the dimensionless [Omega(t)] envelope at times relative to the
    pulse window start.  Times must be finite and inside
    [0, duration_ns] (within 1e-9 ns).  Samples in the padding are exactly
    zero; active samples use the calibrated erf flat-top or table shape. *)

val sample_pulses :
  ?sample_dt:float -> pulse list -> float array * float array array
(** Sample a sequential pulse sequence on one strictly increasing global time
    grid from 0 to the total duration.  Returns
    [(time_points, samples)] where [samples.(i).(k)] is the dimensionless
    [Omega_i(time_points.(k))] of pulse [i], zero outside that pulse's
    window.  Pulses must be non-empty, validated, start at 0, and be
    contiguous without overlaps or gaps.  [sample_dt] must be positive and
    finite when given. *)

(** {1 Small multi-qubit / multi-resonator product spaces} *)

val max_product_qubits : int
(** Maximum number of calibrated qubits in one reset product space (4). *)

val max_product_dim : int
(** Maximum Hilbert-space dimension of a reset product space (256).  The
    truncation dimension is therefore explicit: each qubit contributes its
    fixed three qutrit levels {![g,e,f]} and its resonator contributes
    [resonator.levels] from the calibration JSON, so
    [dim = product_i (3 * resonator_levels_i)]. *)

type product_qubit = private {
  pq_name : string;
  pq_mode : int;
  pq_model : t;
  pq_flux : Qcis_flux.t option;
}

type product = private {
  p_qubits : product_qubit list;
  p_subsystem_levels : int list;
  p_dim : int;
  p_free_hamiltonian : Linalg.matrix;
  p_static_hamiltonian : Linalg.matrix;
  p_collapse_operators : Linalg.matrix list;
}
(** Validated product model with explicit subsystem ordering.  Qubits are
    ordered by ascending calibrated [mode].  For each qubit its qutrit
    subsystem precedes its resonator subsystem, so the flattened subsystem
    order is [qutrit_0, resonator_0, qutrit_1, resonator_1, ...] with
    subsystem 0 leftmost/slowest as in IR v1.  The basis index is
    [(((q0 * L0 + r0) * 3 + q1) * L1 + r1) ...]; for one qubit this is
    exactly [q * levels + r] from {!t}. *)

val create_product :
  ?mode_count:int -> Calibration.Table.t -> string list -> product
(** Build a product model from calibrated qubit names.  Names are sorted by
    ascending calibrated mode; duplicate names or modes are rejected.  Each
    qubit contributes a three-level qutrit and its resonator with
    [resonator.levels] levels (explicit truncation), and all participating
    resonators contribute one collapse operator
    [sqrt(kappa_i) * (I (x) b_i)].  [mode_count] optionally bounds calibrated
    mode indices against the circuit's mode count.  The number of qubits
    (<= {!max_product_qubits}) and total dimension (<= {!max_product_dim})
    are validated. *)

val product_qubit : product -> string -> product_qubit
(** Look up one participating qubit by name; rejects names outside the model. *)

val product_slot : product -> string -> int
(** Zero-based qubit slot in ascending-mode order. *)

val embed_local_operator :
  product -> int -> Linalg.matrix -> Linalg.matrix
(** Embed a local qutrit (x) resonator operator [local = 3 * resonator_levels
    square] on one product slot into the full product basis, with identities
    on all other subsystems. *)

val product_exchange_operator :
  product -> qubit:string -> kind:kind -> Linalg.matrix
(** Embed the addressed qubit-resonator exchange
    [E_kind = |a,0><b,1| + |b,1><a,0|] into the full product basis with
    identities on every other qubit and resonator subsystem. *)

val product_coupling_operator :
  product ->
  qubit:string ->
  kind:kind ->
  Calibration.Sideband.t ->
  Linalg.matrix
(** [g_tilde * product_exchange_operator product ~qubit kind] with
    [g_tilde = 2*pi*effective_coupling_ghz] in rad/ns.  The bare exchange is
    Hermitian and the drive acts only on the addressed qubit-resonator pair. *)
