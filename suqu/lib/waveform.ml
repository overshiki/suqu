(** Waveform envelope sampling for drive generation.

    Ports the baseband envelope shapes from pysuqu's
    [WaveformGenerator._generate_baseband]: gaussian, cosine, square, triangle,
    and DRAG-corrected variants. Each envelope is sampled at a set of time
    points (nanoseconds) to produce the complex drive coefficient series that
    feeds the [Ir.Evolve] operation's [drive_samples]. Drives are sampled
    values only — no arbitrary code evaluation. *)

type shape =
  | Gaussian
  | Cosine
  | Square
  | Triangle

type envelope = {
  shape : shape;
  duration : float;      (** pulse length in nanoseconds *)
  peak_amp : float;
  sigma : float option;  (** gaussian width in nanoseconds; default duration/4 *)
  drag_coeff : float;    (** DRAG correction coefficient; 0 disables *)
  anharmonicity : float; (** DRAG denominator, in 2*pi*GHz (default -0.25) *)
}

let default_envelope = {
  shape = Cosine;
  duration = 20.0;
  peak_amp = 1.0;
  sigma = None;
  drag_coeff = 0.0;
  anharmonicity = -0.25;
}

let pi = 4.0 *. atan 1.0

(* Baseband envelope value at time [t], before peak scaling and DRAG.  Shapes
   are sampled rather than evaluated symbolically so the emitted IR only ever
   carries literal sample arrays, matching the engine's linear interpolation. *)
let baseband_shape env t =
  match env.shape with
  | Gaussian ->
      let sigma = Option.value env.sigma ~default:(env.duration /. 4.0) in
      let mu = env.duration /. 2.0 in
      Float.exp (-0.5 *. ((t -. mu) /. sigma) ** 2.0)
  | Cosine -> 0.5 *. (1.0 -. Float.cos (2.0 *. pi *. t /. env.duration))
  | Square -> 1.0
  | Triangle ->
      let v = 1.0 -. 2.0 *. Float.abs (t -. env.duration /. 2.0) /. env.duration in
      Float.max v 0.0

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
    let base = Array.map (baseband_shape env) time_points in
    let base = Array.map (fun s -> s *. env.peak_amp) base in
    let i_values = Array.copy base in
    let q_values =
      if env.drag_coeff <> 0.0 && env.shape <> Square then begin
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

(* Parse the JSON-facing envelope shape name; invalid names are a front-end
   input error, never a silently ignored shape. *)
let shape_of_string = function
  | "gaussian" -> Gaussian
  | "cosine" -> Cosine
  | "square" -> Square
  | "triangle" -> Triangle
  | other -> invalid_arg ("waveform: unknown shape " ^ other)
