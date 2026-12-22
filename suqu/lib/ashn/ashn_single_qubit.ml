(** AshN physical single-qubit pass and PMW-4 implementation. *)

open Linalg

let pi = Float.pi

type pulse = {
  gate : Ashn.single_qubit_gate;
  phase_rad : float;
}

(* Physical AshN single-qubit pulse convention:
   exp(-i theta/2 (cos phi X + sin phi Y)). *)
let pulse_matrix (gate : Ashn.single_qubit_gate) phase =
  let theta =
    match gate with
    | Ashn.PiHalf -> pi /. 2.0
    | Ashn.Pi -> pi
  in
  let c = cos (theta /. 2.0) in
  let s = sin (theta /. 2.0) in
  let e_minus = Linalg.complex (cos phase) (-.sin phase) in
  let e_plus = Linalg.complex (cos phase) (sin phase) in
  [|
    [| Linalg.complex c 0.0;
       complex_mul (Linalg.complex 0.0 (-.s)) e_minus |];
    [| complex_mul (Linalg.complex 0.0 (-.s)) e_plus;
       Linalg.complex c 0.0 |];
  |]

let phase_error (candidate : Linalg.matrix) (target : Linalg.matrix) =
  (* Minimize ||candidate - phase * target|| over a global phase. *)
  let overlap = ref Linalg.complex_zero in
  for row = 0 to 1 do
    for col = 0 to 1 do
      let term =
        complex_mul (complex_conj target.(row).(col)) candidate.(row).(col)
      in
      overlap := complex_add !overlap term
    done
  done;
  let magnitude = complex_abs !overlap in
  if magnitude < 1e-15 then
    2.0
  else
    let phase = complex_scale (1.0 /. magnitude) !overlap in
    let worst = ref 0.0 in
    for row = 0 to 1 do
      for col = 0 to 1 do
        let diff =
          complex_sub candidate.(row).(col)
            (complex_mul phase target.(row).(col))
        in
        let value = complex_abs diff in
        if value > !worst then worst := value
      done
    done;
    !worst

(* Quaternion extraction for U = w I - i(vx X + vy Y + vz Z). *)
let quaternion_of_su2 (gate : su2) =
  let m00 = gate.m00 and m01 = gate.m01 in
  let m10 = gate.m10 and m11 = gate.m11 in
  let w = 0.5 *. (m00.re +. m11.re) in
  let vx = 0.5 *. (-.m01.im -. m10.im) in
  let vy = 0.5 *. (m10.re -. m01.re) in
  let vz = 0.5 *. (m11.im -. m00.im) in
  (w, vx, vy, vz)

(* For fixed sign branch (w,v) of the target quaternion, the symmetric PMW-4
   ansatz uses phases
     phi1 = m1 - d, phi2 = m1 + d, phi3 = m2 - d, phi4 = m2 + d.
   For d = 0..pi/2, the product quaternion scalar and z component satisfy
     w  = p^2 - r^2 - c^2 cos x
     vz = 2 p r - c^2 sin x
   where s=sin d, c=cos d, p=s^2, r=-s c, x=m2-m1.  Eliminating x gives a
   one-dimensional equation F(d)=C^2+S^2-1=0; brackets are found by a
   deterministic scan and refined by bisection. *)
let candidate_from_dx (d : float) (x : float) (vx : float) (vy : float) =
  let s = sin d and c = cos d in
  let p = s *. s and r = -. (s *. c) in
  let amplitude =
    2.0 *. c *. ((p *. cos (x /. 2.0)) +. (r *. sin (x /. 2.0)))
  in
  let u =
    if Float.abs amplitude < 1e-12 then 0.0
    else if amplitude > 0.0 then Float.atan2 vy vx
    else Float.atan2 (-.vy) (-.vx)
  in
  let m1 = u -. (x /. 2.0) in
  let m2 = u +. (x /. 2.0) in
  [| wrap_phase (m1 -. d); wrap_phase (m1 +. d);
     wrap_phase (m2 -. d); wrap_phase (m2 +. d) |]

let solve_sign (w : float) (vx : float) (vy : float) (vz : float) =
  let roots = ref [] in
  let add_root d x = roots := (d, x) :: !roots in
  let residual_at d =
    let s = sin d and c = cos d in
    if Float.abs c < 1e-12 then (Float.infinity, 0.0, 0.0)
    else
      let p = s *. s and r = -. (s *. c) in
      let denominator = c *. c in
      let cos_x = ((p *. p) -. (r *. r) -. w) /. denominator in
      let sin_x = ((2.0 *. p *. r) -. vz) /. denominator in
      ((cos_x *. cos_x) +. (sin_x *. sin_x) -. 1.0, cos_x, sin_x)
  in
  (* d=0 is a valid boundary solution when |v_xy| is negligible. *)
  let radial_squared = max 0.0 (1.0 -. (w *. w) -. (vz *. vz)) in
  if radial_squared < 1e-12 then
    add_root 0.0 (Float.atan2 (-.vz) (-.w));
  let samples = 384 in
  let step = pi /. (2.0 *. float_of_int samples) in
  let geometric =
    [ 1e-10; 1e-9; 1e-8; 1e-7; 1e-6; 1e-5; 1e-4; 1e-3; 1e-2 ]
  in
  let points =
    List.sort_uniq Float.compare
      (geometric
      @ List.init (samples - 1) (fun index ->
            float_of_int (index + 1) *. step))
  in
  let previous_d = ref 0.0 in
  let initial_f, _, _ = residual_at 0.0 in
  let previous_f = ref initial_f in
  List.iter
    (fun d ->
      let f_value, _, _ = residual_at d in
      if
        Float.is_finite !previous_f && Float.is_finite f_value
        && (!previous_f = 0.0 || !previous_f *. f_value <= 0.0)
      then begin
        let lo = ref !previous_d and hi = ref d in
        let flo = ref !previous_f in
        for _ = 0 to 59 do
          let middle = 0.5 *. (!lo +. !hi) in
          let fm, _, _ = residual_at middle in
          if !flo *. fm <= 0.0 then hi := middle
          else begin
            lo := middle;
            flo := fm
          end
        done;
        let d_star = 0.5 *. (!lo +. !hi) in
        let _, c_star, s_star = residual_at d_star in
        add_root d_star (Float.atan2 s_star c_star)
      end;
      previous_d := d;
      previous_f := f_value)
    points;
  List.map
    (fun (d, x) -> candidate_from_dx d x vx vy)
    !roots

let pmw4_phases (matrix : Linalg.matrix) =
  let normalized = su2_of_unitary ~tolerance:1e-8 matrix in
  let w, vx, vy, vz = quaternion_of_su2 normalized in
  let candidates = ref [] in
  let consider phases =
    let m = ref (Linalg.matrix_identity 2) in
    Array.iter
      (fun phase ->
        m := Linalg.matrix_mul (pulse_matrix Ashn.PiHalf phase) !m)
      phases;
    let error = phase_error !m matrix in
    candidates := (error, phases) :: !candidates
  in
  (* Four PiHalf pulses have determinant one and may differ from the target
     SU2 by a global -1; try both quaternion signs. *)
  List.iter
    (fun sign ->
      let phases_list =
        solve_sign (sign *. w) (sign *. vx) (sign *. vy) (sign *. vz)
      in
      List.iter consider phases_list)
    [ 1.0; -1.0 ];
  match
    List.sort
      (fun (e1, _) (e2, _) -> Float.compare e1 e2)
      !candidates
  with
  | [] ->
      raise
        (Linalg.Invalid_unitary
           "AshN PMW-4 synthesis: no four-pulse solution found")
  | (best_error, phases) :: _ ->
      if best_error > 1e-8 then
        raise
          (Linalg.Invalid_unitary
             (Printf.sprintf
                "AshN PMW-4 synthesis: best reconstruction error %.3e exceeds tolerance"
                best_error));
      phases

let synthesize_single_qubit (gate : Linalg.single_qubit) =
  let matrix = Linalg.single_qubit_matrix gate in
  let phases = pmw4_phases matrix in
  Array.to_list
    (Array.map (fun phase -> { gate = Ashn.PiHalf; phase_rad = phase }) phases)

(* ---------- Pass implementation ---------- *)

let physical_single ?location ~gate ~qubit ~phase_rad () =
  Compilation.located_physical ?location
    (Compilation.Physical_op.make ~isa:"ashn"
       ~name:(Ashn.single_gate_name gate) ~targets:[ qubit ]
       ~parameters:[ ("phase_rad", Compilation.Physical_op.Parameter.Float phase_rad) ]
       ())

let physical_measure ?location qubits =
  Compilation.located_physical ?location
    (Compilation.Physical_op.make ~isa:"ashn" ~name:"M" ~targets:qubits ())

let physical_barrier ?location targets =
  Compilation.located_physical ?location
    (Compilation.Physical_op.make ~isa:"ashn" ~name:"Barrier"
       ~targets ())

let physical_idle ?location qubit duration_ns =
  Compilation.located_physical ?location
    (Compilation.Physical_op.make ~isa:"ashn" ~name:"I"
       ~targets:[ qubit ]
       ~parameters:[ ("duration_ns", Compilation.Physical_op.Parameter.Float duration_ns) ]
       ())

type pending = {
  matrix : Linalg.matrix; (** accumulated chronological product *)
  location : Compilation.location option;
}

let compose_pending old pending_gate =
  (* old = earlier accumulated product, pending_gate = newly appended gate. *)
  { matrix = Linalg.matrix_mul pending_gate.matrix old.matrix;
    location =
      (match old.location with Some _ as loc -> loc | None -> pending_gate.location) }

let synthesize_program (program : Compilation.program) =
  let pending : (string * pending) list ref = ref [] in
  let output_rev : Compilation.located_operation list ref = ref [] in
  let rewritten = ref 0 in
  let emit operation = output_rev := operation :: !output_rev in
  let emit_barrier ?location targets =
    if targets <> [] then emit (physical_barrier ?location targets)
  in
  let flush_qubit qubit =
    match List.assoc_opt qubit !pending with
    | None -> ()
    | Some entry ->
        pending := List.filter (fun (name, _) -> name <> qubit) !pending;
        let phases = pmw4_phases entry.matrix in
        Array.iter
          (fun phase ->
            emit
              (physical_single ?location:entry.location ~gate:Ashn.PiHalf
                 ~qubit ~phase_rad:phase ());
            emit_barrier ?location:entry.location [ qubit ])
          phases
  in
  let flush_all () =
    let entries = !pending in
    pending := [];
    List.iter
      (fun (qubit, entry) ->
        let phases = pmw4_phases entry.matrix in
        Array.iter
          (fun phase ->
            emit
              (physical_single ?location:entry.location ~gate:Ashn.PiHalf
                 ~qubit ~phase_rad:phase ());
            emit_barrier ?location:entry.location [ qubit ])
          phases)
      entries
  in
  let flush_targets targets =
    if targets = [] then flush_all ()
    else List.iter flush_qubit targets
  in
  List.iter
    (fun (located : Compilation.located_operation) ->
      match located.operation with
      | Compilation.Abstract (Compilation.Abstract_op.Single_qubit { qubit; gate }) ->
          let matrix = Linalg.single_qubit_matrix gate in
          let next = { matrix; location = located.location } in
          let updated =
            match List.assoc_opt qubit !pending with
            | None -> (qubit, next) :: !pending
            | Some old ->
                List.map
                  (fun (name, entry) ->
                    if name = qubit then (name, compose_pending old next)
                    else (name, entry))
                  !pending
          in
          pending := updated;
          incr rewritten
      | Compilation.Abstract (Compilation.Abstract_op.Two_qubit { qubits; _ }) ->
          let target =
            Printf.sprintf "%s,%s" (fst qubits) (snd qubits)
          in
          raise
            (Compilation.Invalid_operation
               (Printf.sprintf
                  "AshN single-qubit pass: abstract two-qubit gate on %s remains; run the AshN B-gate pass first"
                  target))
      | Compilation.Abstract (Compilation.Abstract_op.Measure { qubits }) ->
          flush_all ();
          emit (physical_measure ?location:located.location qubits);
          incr rewritten
      | Compilation.Abstract (Compilation.Abstract_op.Barrier { qubits }) ->
          flush_all ();
          emit (physical_barrier ?location:located.location qubits);
          incr rewritten
      | Compilation.Abstract (Compilation.Abstract_op.Idle { qubit; duration_ns }) ->
          flush_qubit qubit;
          emit
            (physical_idle ?location:located.location qubit duration_ns);
          emit_barrier ?location:located.location [ qubit ];
          incr rewritten
      | Compilation.Physical operation ->
          (* A physical AshN B gate (or any other physical operation touching
             a qubit) ends the adjacent single-qubit run on that qubit.  This
             is what prevents phase/virtual-Z information from being moved
             across a B gate. *)
          if
            operation.Compilation.Physical_op.name = "M"
            || operation.Compilation.Physical_op.name = "Barrier"
          then flush_all ()
          else flush_targets operation.Compilation.Physical_op.targets;
          emit located)
    program.operations;
  flush_all ();
  let rewritten_program = Compilation.make_program (List.rev !output_rev) in
  (* Enforce the pass contract: no abstract or foreign operation may remain. *)
  ignore (Compilation.require_complete ~target:"ashn" ~passes:[ "ashn-single-qubit" ] rewritten_program);
  Compilation.make_pass_result ~rewritten:!rewritten rewritten_program

let pass =
  {
    Compilation.name = "ashn-single-qubit";
    target = Some (Compilation.isa_id_of_string "ashn");
    run = synthesize_program;
  }
