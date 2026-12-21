(** Dephasing noise models and experiment decay integration.

    Ports the core of pysuqu's [ZNoiseDecoherence]/[Decoherence.cal_dephase]
    dephasing calculation:
      - power spectral densities: 1/f + white ([inverse_func]) and white;
      - experiment filter functions: Ramsey, SpinEcho, CPMG transfer functions;
      - the decay P(tau) = exp(-(2*sens)^2/2 * integral S(f) |F(f)|^2 df).

    All frequencies are in Hz, times in seconds. The integral is performed with
    a log-spaced Simpson rule, matching pysuqu's discrete integration. *)

let pi = 4.0 *. atan 1.0

(** numpy.sinc(x) = sin(pi x)/(pi x), with sinc(0)=1. *)
let sinc x =
  if Float.abs x < 1e-12 then 1.0 else let px = pi *. x in sin px /. px

(** 1/f + white noise PSD: S(f) = a/f + b. *)
let psd_one_over_f ~a ~b freq = if freq = 0.0 then Float.infinity else a /. freq +. b

(** White noise PSD: S(f) = b. *)
let psd_white ~b _freq = b

(* Filter-function magnitudes |F(f)| for the three standard dephasing
   sequences; [tau] is total interrogation time in seconds, [freq] in Hz. *)
let ramsey_transfer ~tau freq = tau *. sinc (freq *. tau)

let echo_transfer ~tau freq = tau *. sin (pi *. freq *. tau /. 2.0) *. sinc (freq *. tau /. 2.0)

(** Complex absolute value of the CPMG transfer function, matching pysuqu. *)
let cpmg_transfer ~tau ~n ~len_pi freq =
  if freq = 0.0 then 0.0
  else begin
    let delta_place k = float_of_int (2 * k - 1) /. float_of_int n in
    let sum =
      List.fold_left
        (fun acc k ->
          let sign = if k mod 2 = 0 then 1.0 else -1.0 in
          let phase = 2.0 *. pi *. delta_place k *. freq *. tau in
          acc +. (sign *. cos phase *. cos (pi *. freq *. len_pi)))
        0.0
      (List.init n (fun i -> i + 1))
    in
    let sign_n = if n mod 2 = 0 then 1.0 else -1.0 in
    let real = 1.0 +. (sign_n *. cos (2.0 *. pi *. freq *. tau)) +. (2.0 *. sum) in
    Float.abs real /. (4.0 *. pi *. freq *. tau)
  end

type experiment = Ramsey | Spin_echo | Cpmg of int

(* Dispatch to the filter function for the selected pulse sequence. *)
let transfer ~experiment ~tau ~len_pi freq =
  match experiment with
  | Ramsey -> ramsey_transfer ~tau freq
  | Spin_echo -> echo_transfer ~tau freq
  | Cpmg n -> cpmg_transfer ~tau ~n ~len_pi freq

(** Composite Simpson rule for an equally spaced grid with n (odd) points. *)
let simpson_uniform ~y ~h =
  let n = Array.length y in
  if n < 3 || n mod 2 = 0 then begin
    (* fall back to trapezoid for even/too-short arrays *)
    let total = ref 0.0 in
    for i = 1 to n - 1 do
      total := !total +. 0.5 *. h *. (y.(i) +. y.(i - 1))
    done;
    !total
  end
  else begin
    let total = ref (y.(0) +. y.(n - 1)) in
    for i = 1 to n - 2 do
      total := !total +. (if i mod 2 = 1 then 4.0 else 2.0) *. y.(i)
    done;
    !total *. h /. 3.0
  end

(* General non-uniform trapezoid rule, used when the frequency grid is not
   log-uniform. *)
let trapezoid ~x ~y =
  let n = Array.length x in
  let total = ref 0.0 in
  for i = 1 to n - 1 do
    total := !total +. 0.5 *. (x.(i) -. x.(i - 1)) *. (y.(i) +. y.(i - 1))
  done;
  !total

(** Dephasing integral for one delay:
    [integral S(f) |F(tau,f)|^2 df] over the positive frequency grid.

    When the grid is strictly log-spaced we integrate in log space with Simpson
    (matching pysuqu's 'log' method: int g(f) df = int g(f) f d(log f));
    otherwise we use the trapezoid rule on the given grid. *)
let dephase_integral ~psd ~experiment ~tau ~len_pi freqs =
  let n = Array.length freqs in
  if n = 0 then 0.0
  else begin
    let index = Array.mapi (fun i f -> (f, i)) freqs in
    let sorted = Array.copy index in
    Array.sort (fun (a, _) (b, _) -> Float.compare a b) sorted;
    let freq_sorted = Array.map fst sorted in
    let g f = let filter = transfer ~experiment ~tau ~len_pi f in psd f *. filter *. filter in
    let gvals = Array.map g freq_sorted in
    let positive = Array.for_all (fun f -> f > 0.0) freq_sorted in
    let log_uniform =
      if n >= 3 && positive then begin
        let a = log freq_sorted.(0) and b = log freq_sorted.(n - 1) in
        let h = (b -. a) /. float_of_int (n - 1) in
        Array.for_all
          (fun i -> Float.abs (log freq_sorted.(i) -. (a +. h *. float_of_int i)) < 1e-9 *. (Float.abs b +. 1.0))
          (Array.init n (fun i -> i))
      end
      else false
    in
    if log_uniform then begin
      (* int g(f) df = int g(f) f d(ln f); the ln f grid is uniform. *)
      let a = log freq_sorted.(0) and b = log freq_sorted.(n - 1) in
      let h = (b -. a) /. float_of_int (n - 1) in
      let integrand = Array.mapi (fun i f -> gvals.(i) *. f) freq_sorted in
      simpson_uniform ~y:integrand ~h
    end
    else trapezoid ~x:freq_sorted ~y:gvals
  end

(** Dephasing decay for each delay time:
    P(tau) = exp(-integral S(f) |F(tau,f)|^2 df * (2*sens)^2 / 2). *)
let dephase_decay ~psd ~sensitivity ~experiment ~len_pi ~freqs delays =
  Array.map
    (fun tau ->
      let integral = dephase_integral ~psd ~experiment ~tau ~len_pi freqs in
      let exponent = -.integral *. (sensitivity *. 2.0) ** 2.0 /. 2.0 in
      exp exponent)
    delays

(** Estimate Tphi from a decay curve P(tau): the tau where P drops to 1/e. *)
let tphi_from_decay ~delays ~decay =
  let n = Array.length delays in
  let rec find i =
    if i >= n then Float.infinity
    else if decay.(i) <= exp (-1.0) then
      (* linear interpolation between i-1 and i *)
      if i = 0 then delays.(0)
      else
        let p0 = decay.(i - 1) and p1 = decay.(i) in
        let target = exp (-1.0) in
        if p0 = p1 then delays.(i)
        else delays.(i - 1) +. (delays.(i) -. delays.(i - 1)) *. (p0 -. target) /. (p0 -. p1)
    else find (i + 1)
  in
  find 0
