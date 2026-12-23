(** Waveform envelope sampling for drive generation.

    Ports the baseband envelope shapes from pysuqu's
    [WaveformGenerator._generate_baseband]: gaussian, cosine, square, triangle,
    and DRAG-corrected variants, plus the paper's erf flat-top sideband shape.
    Each envelope is sampled at a set of time
    points (nanoseconds) to produce the complex drive coefficient series that
    feeds the [Ir.Evolve] operation's [drive_samples]. Drives are sampled
    values only — no arbitrary code evaluation. *)

module Shape = struct
  type t =
    | Gaussian
    | Cosine
    | Square
    | Triangle
    | Table of (float * float) array
        (** Piecewise-linear sampled envelope as [(time_ns, amplitude)] pairs.
            Times are strictly increasing and span [0, duration]. *)
    | Slepian of { terms : int; time_bandwidth : float }
        (** First discrete prolate spheroidal sequence of length [terms] with
            time-bandwidth product [time_bandwidth], peak-normalized and
            linearly sampled across [0, duration]. *)
    | Erf_flat_top of { rise_ns : float }
        (** Paper erf flat-top pulse, plateau-normalized to 1 over
            [0, duration], with symmetric erf rise/fall width [rise_ns] (ns).
            Requires [rise_ns > 0] and [2 * rise_ns < duration]. *)

  let name = function
    | Gaussian -> "gaussian"
    | Cosine -> "cosine"
    | Square -> "square"
    | Triangle -> "triangle"
    | Table _ -> "table"
    | Slepian _ -> "slepian"
    | Erf_flat_top _ -> "erf_flat_top"

  (* Parse the JSON-facing envelope shape name; invalid names are a front-end
     input error, never a silently ignored shape. *)
  let of_string = function
    | "gaussian" -> Gaussian
    | "cosine" -> Cosine
    | "square" -> Square
    | "triangle" -> Triangle
    | "erf_flat_top" ->
        invalid_arg "waveform: shape erf_flat_top requires rise_ns"
    | other -> invalid_arg ("waveform: unknown shape " ^ other)
end

module Envelope = struct
  type t = {
    shape : Shape.t;
    duration : float;      (** pulse length in nanoseconds *)
    peak_amp : float;
    sigma : float option;  (** gaussian width in nanoseconds; default duration/4 *)
    drag_coeff : float;    (** DRAG correction coefficient; 0 disables *)
    anharmonicity : float; (** DRAG denominator, in 2*pi*GHz (default -0.25) *)
  }

  let default = {
    shape = Shape.Cosine;
    duration = 20.0;
    peak_amp = 1.0;
    sigma = None;
    drag_coeff = 0.0;
    anharmonicity = -0.25;
  }

  let pi = 4.0 *. atan 1.0

  (* Evaluate a piecewise-linear table at [t], clamping outside the table's
     time range.  The table must be sorted by strictly increasing time. *)
  let table_value points t =
    let n = Array.length points in
    if n = 0 then 0.0
    else if n = 1 || t <= fst points.(0) then snd points.(0)
    else if t >= fst points.(n - 1) then snd points.(n - 1)
    else begin
      let lo = ref 0 in
      let hi = ref (n - 1) in
      while !hi - !lo > 1 do
        let mid = (!lo + !hi) / 2 in
        if fst points.(mid) <= t then lo := mid else hi := mid
      done;
      let t0, v0 = points.(!lo) in
      let t1, v1 = points.(!hi) in
      if t1 = t0 then v1
      else v0 +. ((v1 -. v0) *. ((t -. t0) /. (t1 -. t0)))
    end

  (* First discrete prolate spheroidal sequence (DPSS), computed as the leading
     eigenvector of the standard symmetric tridiagonal commuting matrix and
     normalized to unit peak.  Times are evenly spaced across [0, duration]. *)
  let slepian_points ~duration ~terms ~time_bandwidth =
    if duration <= 0.0 then invalid_arg "waveform: duration must be positive";
    if terms < 2 || terms > 64 then
      invalid_arg "waveform: Slepian terms must be between 2 and 64";
    let w = time_bandwidth /. float_of_int terms in
    if not (Float.is_finite w) || w <= 0.0 || w >= 0.5 then
      invalid_arg
        "waveform: Slepian time_bandwidth must satisfy 0 < time_bandwidth < terms/2";
    let matrix =
      Array.init terms (fun i ->
          Array.init terms (fun j ->
              if i = j then
                let x = float_of_int (terms - 1 - (2 * i)) /. 2.0 in
                x *. x *. Float.cos (2.0 *. pi *. w)
              else if j = i + 1 || i = j + 1 then
                let k = max i j in
                float_of_int k *. float_of_int (terms - k) /. 2.0
              else 0.0))
    in
    let eigenvalues, eigenvectors = Linalg.jacobi_symmetric matrix in
    let best = ref 0 in
    for i = 1 to terms - 1 do
      if eigenvalues.(i) > eigenvalues.(!best) then best := i
    done;
    let vector =
      Array.init terms (fun i ->
          0.5 *. (eigenvectors.(i).(!best) +. eigenvectors.(terms - 1 - i).(!best)))
    in
    let peak_index = ref 0 in
    for i = 1 to terms - 1 do
      if Float.abs vector.(i) > Float.abs vector.(!peak_index) then peak_index := i
    done;
    let peak = vector.(!peak_index) in
    if Float.abs peak <= 0.0 then invalid_arg "waveform: degenerate Slepian sequence";
    let scale = 1.0 /. peak in
    Array.init terms (fun i ->
        ( float_of_int i *. duration /. float_of_int (terms - 1),
          vector.(i) *. scale ))

  (* Baseband envelope value at time [t], before peak scaling and DRAG.  Shapes
     are sampled rather than evaluated symbolically so the emitted IR only ever
     carries literal sample arrays, matching the engine's linear interpolation. *)
  let baseband_shape env t =
    match env.shape with
    | Shape.Gaussian ->
        let sigma = Option.value env.sigma ~default:(env.duration /. 4.0) in
        let mu = env.duration /. 2.0 in
        Float.exp (-0.5 *. ((t -. mu) /. sigma) ** 2.0)
    | Shape.Cosine -> 0.5 *. (1.0 -. Float.cos (2.0 *. pi *. t /. env.duration))
    | Shape.Square -> 1.0
    | Shape.Triangle ->
        let v = 1.0 -. 2.0 *. Float.abs (t -. env.duration /. 2.0) /. env.duration in
        Float.max v 0.0
    | Shape.Table points -> table_value points t
    | Shape.Slepian { terms; time_bandwidth } ->
        table_value
          (slepian_points ~duration:env.duration ~terms ~time_bandwidth)
          t
    | Shape.Erf_flat_top { rise_ns } ->
        (* Supplementary Eq. (5): s(t; tr, tau) = erf((t-tr/2)/(0.2123*sqrt(2)*tr))
           - erf((t-tau+tr/2)/(0.2123*sqrt(2)*tr)), plateau-normalized by 1/2. *)
        let width = 0.2123 *. Float.sqrt 2.0 *. rise_ns in
        let rise = (t -. (rise_ns /. 2.0)) /. width in
        let fall = (t -. env.duration +. (rise_ns /. 2.0)) /. width in
        0.5 *. (Float.erf rise -. Float.erf fall)

  (* Central difference on an open time grid, with one-sided differences at the
     endpoints.  Used for the DRAG quadrature, which is proportional to dI/dt. *)
  let derivative ~dt values =
    let n = Array.length values in
    if n < 2 then Array.make n 0.0
    else
      Array.init n (fun i ->
          if i = 0 then (values.(1) -. values.(0)) /. dt
          else if i = n - 1 then (values.(n - 1) -. values.(n - 2)) /. dt
          else (values.(i + 1) -. values.(i - 1)) /. (2.0 *. dt))

  (** Sample the complex baseband envelope at the given time points.

      Returns [(t_i, I_i + i*DRAG_i)] pairs. DRAG applies the derivative
      correction in quadrature when [drag_coeff != 0] (square pulses are
      excluded, matching pysuqu). *)
  let sample env time_points =
    let n = Array.length time_points in
    if n = 0 then [||]
    else begin
      if env.duration <= 0.0 then invalid_arg "waveform: duration must be positive";
      (match env.shape with
      | Shape.Erf_flat_top { rise_ns } ->
          if not (Float.is_finite rise_ns) || rise_ns <= 0.0 then
            invalid_arg
              "waveform: erf_flat_top rise_ns must be positive and finite";
          if not (2.0 *. rise_ns < env.duration) then
            invalid_arg
              "waveform: erf_flat_top requires 2*rise_ns < duration"
      | _ -> ());
      let base = Array.map (baseband_shape env) time_points in
      let base = Array.map (fun s -> s *. env.peak_amp) base in
      let i_values = Array.copy base in
      let q_values =
        if env.drag_coeff <> 0.0 && env.shape <> Shape.Square then begin
          let dt =
            if n > 1 then
              let total = time_points.(n - 1) -. time_points.(0) in
              if total > 0.0 then total /. float_of_int (n - 1) else 1.0
            else 1.0
          in
          let deriv = derivative ~dt base in
          Array.map (fun d -> env.drag_coeff *. d /. env.anharmonicity) deriv
        end
        else Array.make n 0.0
      in
      Array.init n (fun i ->
          let t = time_points.(i) in
          let re = i_values.(i) and im = q_values.(i) in
          (t, Ir.complex re im))
    end

  (** Extract just the complex samples (dropping the time axis) for [drive_samples]. *)
  let samples env time_points =
    Array.map snd (sample env time_points)
end
