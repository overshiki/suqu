(** Noise-model decoherence rate calculations.

    Ports the *core physics* of pysuqu's three noise-decoherence facades:
      - [ZNoiseDecoherence]: Z-line white-noise dephasing (Tphi1),
      - [XYNoiseDecoherence]: XY-line relaxation (T1) via inductive/capacitive
        coupling, combined with the drive-line loss estimate,
      - [RNoiseDecoherence]: readout-cavity photon shot-noise dephasing (Tphi).

    The full facades additionally compute bias currents, PSD fits, plotting and
    reporting; this module reproduces only the numerical rate formulas, which
    are the independently verifiable core. Rate arguments follow pysuqu units:
    frequencies/rates in Hz unless noted, inductances in H, capacitances in F,
    sensitivities in rad/s/Wb, temperatures in K. *)

let pi = 4.0 *. atan 1.0

let h = 6.62607015e-34
let hbar = 1.0545718176461565e-34
let kb = 1.380649e-23
let e_charge = 1.602176634e-19
let phi0 = hbar *. pi /. e_charge

(** Average thermal photon number nbar = 1/(exp(hbar*2*pi*f/(kb*T)) - 1). *)
let temp_to_nbar ~temperature ~freq =
  if temperature <= 0.0 then 0.0
  else 1.0 /. (exp ((hbar *. 2.0 *. pi *. freq) /. (temperature *. kb)) -. 1.0)

(** Double-sided current-noise PSD from the fluctuation-dissipation theorem:
    S_II = (h f / R) * (coth(h f / 2 k t) + 1) / 4. *)
let t2sii_double ~temperature ~freq ~resistance =
  if temperature = 0.0 then 0.0
  else begin
    let x = h *. freq /. (2.0 *. kb *. temperature) in
    h *. freq /. resistance *. (1.0 /. tanh x +. 1.0) /. 4.0
  end

(** Convert double-sided to single-sided current PSD:
    S_single = 2 S_double - h f / (2 R). *)
let sii_d2s ~double_sided ~freq ~resistance =
  2.0 *. double_sided -. (h *. freq /. (2.0 *. resistance))

(** Z-line white-noise dephasing (Tphi1). For a given white-noise PSD [sii] at
    the reference frequency and the qubit Z sensitivity (rad/s/Wb) and mutual
    inductance [couple_term], the dephasing rate sw = Sii_single *
    (2 * sensitivity * couple_term)^2 and Tphi1 = 4 / sw. *)
let z_tphi1 ~white_noise ~white_ref_freq ~sensitivity ~couple_term =
  let sw = sii_d2s ~double_sided:white_noise ~freq:white_ref_freq ~resistance:50.0
           *. (2.0 *. sensitivity *. couple_term) ** 2.0 in
  if sw > 0.0 then 4.0 /. sw else Float.infinity

(** XY inductive relaxation rate: gamma = S * coupling^2 with
    coupling = 2e9*pi*L*Ej*(2Ec/Ej)^0.25 / Phi0. *)
let xy_inductive_gamma ~spectral_density ~couple_inductance ~ej ~ec =
  let coupling =
    2e9 *. pi *. couple_inductance *. ej *. ((2.0 *. ec /. ej) ** 0.25) /. phi0
  in
  spectral_density *. coupling ** 2.0

(** XY capacitive relaxation rate: gamma = (S*Z^2) * coupling^2 with
    coupling = 2e9*pi*C*(8*Ej*Ec^3)^0.25 / e. *)
let xy_capacitive_gamma ~spectral_density ~couple_capacitance ~ej ~ec ~line_impedance =
  let voltage_psd = spectral_density *. line_impedance ** 2.0 in
  let coupling =
    2e9 *. pi *. couple_capacitance *. ((8.0 *. ej *. ec ** 3.0) ** 0.25) /. e_charge
  in
  voltage_psd *. coupling ** 2.0

(** Drive-line T1 (ns) for an inductive/capacitive line loss. Reimplements the
    pysuqu [estimate_drive_line_t1_ns] formula against photon-loss rates. *)
let estimate_drive_line_t1_ns ~qubit_frequency_ghz ~couple_term ~couple_type ~ec
    ~line_impedance =
  let omega = 2.0 *. pi *. qubit_frequency_ghz *. 1e9 in
  let transmon_capacitance =
    e_charge ** 2.0 /. (2.0 *. ec *. 1e9 *. hbar)
  in
  let inductive, capacitive = Circuit._normalize_drive_couplings couple_term couple_type in
  let rates = ref [] in
  if inductive > 0.0 then
    rates := (omega ** 4.0 *. inductive ** 2.0 *. transmon_capacitance /. line_impedance) :: !rates;
  if capacitive > 0.0 then begin
    let correction = 1.0 +. (omega *. capacitive *. line_impedance) ** 2.0 in
    rates :=
      (omega ** 2.0 *. capacitive ** 2.0 *. line_impedance
       /. (transmon_capacitance *. correction))
      :: !rates
  end;
  match !rates with
  | [] -> Float.infinity
  | rs -> 1e9 /. List.fold_left ( +. ) 0.0 rs

(** XY-line relaxation (T1) in Hz (rate dict folded to total gamma_up/down and
    T1). Returns (gamma_up, gamma_down_noise, t1_noise, gamma_drive, t1_drive,
    total_t1). *)
let xy_t1 ~white_noise_temperature ~qubit_freq ~ej ~ec ~couple_term ~couple_type
    ~line_impedance =
  let sxy_positive = t2sii_double ~temperature:white_noise_temperature ~freq:qubit_freq ~resistance:50.0 in
  let sxy_negative = t2sii_double ~temperature:white_noise_temperature ~freq:(-.qubit_freq) ~resistance:50.0 in
  let gamma_up = xy_inductive_gamma ~spectral_density:sxy_negative ~couple_inductance:0.0 ~ej ~ec in
  ignore gamma_up;
  let inductive, capacitive = Circuit._normalize_drive_couplings couple_term couple_type in
  let gamma_of spectral =
    let g = ref 0.0 in
    if inductive > 0.0 then
      g := !g +. xy_inductive_gamma ~spectral_density:spectral ~couple_inductance:inductive ~ej ~ec;
    if capacitive > 0.0 then
      g := !g +. xy_capacitive_gamma ~spectral_density:spectral ~couple_capacitance:capacitive ~ej ~ec
             ~line_impedance;
    !g
  in
  let gamma_up = gamma_of sxy_negative in
  let gamma_down_noise = gamma_of sxy_positive in
  let noise_gamma = gamma_up +. gamma_down_noise in
  let t1_noise = if noise_gamma > 0.0 then 1.0 /. noise_gamma else Float.infinity in
  let t1_drive_ns =
    estimate_drive_line_t1_ns ~qubit_frequency_ghz:(qubit_freq /. 1e9) ~couple_term
      ~couple_type ~ec ~line_impedance
  in
  let t1_drive = t1_drive_ns *. 1e-9 in
  let gamma_drive = if Float.is_infinite t1_drive then 0.0 else 1.0 /. t1_drive in
  let total_gamma = gamma_up +. gamma_down_noise +. gamma_drive in
  (gamma_up, gamma_down_noise, t1_noise, gamma_drive, t1_drive,
   (if total_gamma > 0.0 then 1.0 /. total_gamma else Float.infinity))

(** Readout-cavity photon shot-noise dephasing (Tphi) analytical form:
    eta = kappa^2/(kappa^2+4 chi^2); nbar_th = nbar*eta;
    gamma_phi = nbar_th(nbar_th+1)4chi^2/kappa; Tphi = 1/gamma_phi. *)
let r_tphi ~nbar ~kappa ~chi =
  let eta = kappa ** 2.0 /. (kappa ** 2.0 +. 4.0 *. chi ** 2.0) in
  let nbar_th = nbar *. eta in
  let gamma_phi = nbar_th *. (nbar_th +. 1.0) *. 4.0 *. chi ** 2.0 /. kappa in
  if gamma_phi > 1e-15 then 1.0 /. gamma_phi else Float.infinity

(** Readout line impedance (ohm), matching pysuqu RLINE. *)
let rline = 50.0

(** Transmon total capacitance Cq = e^2 / (2 Ec_2piGHz * 1e9 * hbar) in F. *)
let transmon_capacitance ~ec_2pi_ghz = e_charge ** 2.0 /. (2.0 *. ec_2pi_ghz *. 1e9 *. hbar)

(** Readout resonator capacitance Cr = 1 / (8 readout_freq RLINE) in F. *)
let resonator_capacitance ~readout_freq = 1.0 /. (8.0 *. readout_freq *. rline)

(** Capacitive qubit-resonator coupling strength g (rad/s) for a single qubit:
    C_eff = |Cqr1*Cq1 - Cqr2*Cq2| / (Cq1+Cq2),
    g = C_eff * sqrt(omega_res * omega_qubit / (Cr * Cq)) / 2.

    [qubit_freq] is in GHz (converted internally), [readout_freq] in Hz.
    [maxwell_capac_i]/[maxwell_capac_j] are Maxwell capacitance-matrix diagonal
    entries, [c_ij]/[c_ji] the pair capacitances, [qrcouple] the two coupling
    capacitances. *)
let readout_coupling ~qubit_freq ~readout_freq ~ec_2pi_ghz ~maxwell_capac_i
    ~maxwell_capac_j ~c_ij ~c_ji ~qrcouple =
  let omega_qubit = qubit_freq *. 1e9 *. 2.0 *. pi in
  let omega_res = readout_freq *. 2.0 *. pi in
  let cq = transmon_capacitance ~ec_2pi_ghz in
  let cr = resonator_capacitance ~readout_freq in
  let cqr1, cqr2 = qrcouple in
  let cq1 = maxwell_capac_i -. c_ij -. cqr1 in
  let cq2 = maxwell_capac_j -. c_ji -. cqr2 in
  let c_eff = Float.abs ((cqr1 *. cq1) -. (cqr2 *. cq2)) /. (cq1 +. cq2) in
  c_eff *. Float.sqrt (omega_res *. omega_qubit /. (cr *. cq)) /. 2.0

(** Coupling expressed in MHz (g / 1e6 / 2pi), matching pysuqu's printed value. *)
let readout_coupling_mhz ~qubit_freq ~readout_freq ~ec_2pi_ghz ~maxwell_capac_i
    ~maxwell_capac_j ~c_ij ~c_ji ~qrcouple =
  readout_coupling ~qubit_freq ~readout_freq ~ec_2pi_ghz ~maxwell_capac_i
    ~maxwell_capac_j ~c_ij ~c_ji ~qrcouple
  /. 1e6 /. 2.0 /. pi

(** Grounded-transmon readout coupling: C_eff = Cqr1 directly (pysuqu
    [GroundedTransmon._calculate_readout_couple]). [qubit_freq] in GHz. *)
let grounded_readout_coupling ~qubit_freq ~readout_freq ~ec_2pi_ghz ~couple_capacitance =
  let omega_qubit = qubit_freq *. 1e9 *. 2.0 *. pi in
  let omega_res = readout_freq *. 2.0 *. pi in
  let cq = transmon_capacitance ~ec_2pi_ghz in
  let cr = resonator_capacitance ~readout_freq in
  couple_capacitance *. Float.sqrt (omega_res *. omega_qubit /. (cr *. cq)) /. 2.0


