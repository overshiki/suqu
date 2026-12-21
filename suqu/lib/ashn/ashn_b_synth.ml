(* AshN B-gate synthesis pass.
   See ashn_b_synth.mli for the decomposition contract. *)

open Compilation

let pi = Float.pi

(* ---------- Characteristic polynomial residual ---------- *)

(* For a 4x4 matrix S with traces p_k = tr(S^k), the three coefficients
   e1,e2,e3 of its monic characteristic polynomial are
     e1 = p1
     e2 = (p1^2 - p2) / 2
     e3 = (p1^3 - 3 p1 p2 + 2 p3) / 6. *)
let charpoly_coefficients s =
  let s2 = matrix_mul s s in
  let s3 = matrix_mul s2 s in
  let p1 = matrix_trace s in
  let p2 = matrix_trace s2 in
  let p3 = matrix_trace s3 in
  let p1_2 = complex_mul p1 p1 in
  let p1_3 = complex_mul p1_2 p1 in
  let e2 = complex_scale 0.5 (complex_sub p1_2 p2) in
  let e3_num =
    complex_add (complex_add p1_3 (complex_scale (-3.0) (complex_mul p1 p2)))
      (complex_scale 2.0 p3)
  in
  let e3 = complex_scale (1.0 /. 6.0) e3_num in
  [| p1; e2; e3 |]

let magic_basis = Kak.magic_basis
let magic_dag = matrix_conj_transpose magic_basis

let b_matrix =
  Compilation.weyl_matrix (Compilation.make_weyl (pi /. 4.0) (pi /. 8.0) 0.0)

let coefficients_of_propagator propagator =
  let o = matrix_mul magic_dag (matrix_mul propagator magic_basis) in
  let s = matrix_mul (matrix_transpose o) o in
  charpoly_coefficients s

let coefficients_of_weyl weyl =
  coefficients_of_propagator (Compilation.weyl_matrix weyl)

(* A local middle rotation V = (Rz Ry Rz) (x) (Rz Ry Rz) has 6 real
   parameters.  The residual compares the characteristic polynomial of the
   local invariants of [B V B] with the target Weyl core; this is smooth
   across chamber degeneracies because it never selects canonical signs. *)
let residual_of_angles target_coeffs angles =
  let u1 = su2_euler angles.(0) angles.(1) angles.(2) in
  let u2 = su2_euler angles.(3) angles.(4) angles.(5) in
  let v = matrix_kron (su2_to_matrix u1) (su2_to_matrix u2) in
  let p = matrix_mul (matrix_mul b_matrix v) b_matrix in
  let coeffs = coefficients_of_propagator p in
  Array.init 6 (fun idx ->
      let target = target_coeffs.(idx / 2) in
      let current = coeffs.(idx / 2) in
      if idx mod 2 = 0 then current.re -. target.re
      else current.im -. target.im)

let norm_squared vector =
  Array.fold_left (fun acc value -> acc +. (value *. value)) 0.0 vector

(* Solve a small dense linear system by Gaussian elimination with partial
   pivoting.  Returns None for a singular matrix. *)
let solve_linear_system (a : float array array) (b : float array) =
  let n = Array.length a in
  let aug =
    Array.init n (fun row -> Array.init (n + 1) (fun col ->
      if col < n then a.(row).(col) else b.(row)))
  in
  let singular = ref false in
  for col = 0 to n - 1 do
    let pivot = ref col in
    for row = col + 1 to n - 1 do
      if Float.abs aug.(row).(col) > Float.abs aug.(!pivot).(col) then
        pivot := row
    done;
    if Float.abs aug.(!pivot).(col) < 1e-16 then singular := true
    else begin
      if !pivot <> col then begin
        let tmp = aug.(col) in
        aug.(col) <- aug.(!pivot);
        aug.(!pivot) <- tmp
      end;
      let pivot_value = aug.(col).(col) in
      for j = col to n do
        aug.(col).(j) <- aug.(col).(j) /. pivot_value
      done;
      for row = 0 to n - 1 do
        if row <> col then begin
          let factor = aug.(row).(col) in
          if factor <> 0.0 then
            for j = col to n do
              aug.(row).(j) <- aug.(row).(j) -. (factor *. aug.(col).(j))
            done
        end
      done
    end
  done;
  if !singular then None
  else Some (Array.init n (fun row -> aug.(row).(n)))

let jacobian residual params =
  let n = Array.length params in
  let base = residual params in
  let jac = Array.make_matrix n n 0.0 in
  let h = 1e-6 in
  for col = 0 to n - 1 do
    let shifted = Array.copy params in
    shifted.(col) <- shifted.(col) +. h;
    let r = residual shifted in
    for row = 0 to n - 1 do
      jac.(row).(col) <- (r.(row) -. base.(row)) /. h
    done
  done;
  (base, jac)

let mat_vec a v =
  Array.init (Array.length a) (fun row ->
      let sum = ref 0.0 in
      for col = 0 to Array.length a.(row) - 1 do
        sum := !sum +. (a.(row).(col) *. v.(col))
      done;
      !sum)

let add_vec a b = Array.init (Array.length a) (fun i -> a.(i) +. b.(i))
let scale_vec factor v = Array.map (fun x -> factor *. x) v

(* Levenberg-Marquardt for the 6 residual equations. *)
let refine_angles residual initial =
  let n = 6 in
  let params = ref initial in
  let lambda = ref 1e-3 in
  let r = ref (residual !params) in
  let cost = ref (norm_squared !r) in
  let iterations = ref 0 in
  let converged = ref (!cost < 1e-26) in
  while not !converged && !iterations < 200 do
    incr iterations;
    let base, jac = jacobian residual !params in
    let jt = real_transpose jac in
    let jtj = real_mul jt jac in
    let jtr = mat_vec jt base in
    let damped =
      Array.init n (fun row ->
          Array.init n (fun col ->
              if row = col then jtj.(row).(col) +. !lambda
              else jtj.(row).(col)))
    in
    let rhs = scale_vec (-1.0) jtr in
    match solve_linear_system damped rhs with
    | None -> lambda := !lambda *. 10.0
    | Some delta ->
        let candidate = add_vec !params (Array.to_list delta |> Array.of_list) in
        let new_r = residual candidate in
        let new_cost = norm_squared new_r in
        if new_cost < !cost then begin
          params := candidate;
          r := new_r;
          cost := new_cost;
          lambda := max 1e-12 (!lambda /. 3.0);
          if !cost < 1e-26 then converged := true
        end else begin
          lambda := !lambda *. 10.0
        end
  done;
  (!params, !cost, !converged)

let solver_seeds =
  [
    [| 0.0; 0.0; 0.0; 0.0; 0.0; 0.0 |];
    [| 0.7; -0.4; 0.3; 1.1; 0.2; -0.5 |];
    [| -1.2; 0.8; 1.7; 0.4; -0.9; 0.6 |];
    [| 2.1; 0.3; -1.4; -0.7; 1.5; 0.9 |];
    [| 0.4; 1.9; -0.8; 2.3; -1.1; 0.2 |];
    [| -2.0; -0.6; 1.1; 0.9; 0.7; -1.8 |];
  ]

let propagate_of_angles angles =
  let u1 = su2_euler angles.(0) angles.(1) angles.(2) in
  let u2 = su2_euler angles.(3) angles.(4) angles.(5) in
  let v = matrix_kron (Compilation.su2_to_matrix u1)
      (Compilation.su2_to_matrix u2) in
  matrix_mul (matrix_mul b_matrix v) b_matrix

let solve_middle_angles weyl =
  let target = coefficients_of_weyl weyl in
  let residual angles = residual_of_angles target angles in
  let rec try_seeds = function
    | [] ->
        Frontend.input_error
          "AshN B synthesis failed to solve the two-B local rotation"
    | seed :: rest ->
        let angles, cost, _converged = refine_angles residual seed in
        if cost < 1e-20 then angles
        else try_seeds rest
  in
  try_seeds solver_seeds

(* ---------- Direct unitary polishing ---------- *)

let flatten_matrix matrix =
  Array.init 32 (fun idx ->
      let row = idx / 8 and col = (idx / 2) mod 4 in
      if idx mod 2 = 0 then matrix.(row).(col).re else matrix.(row).(col).im)

let sequence_matrix_of_params params =
  let l0 = su2_euler params.(0) params.(1) params.(2) in
  let l1 = su2_euler params.(3) params.(4) params.(5) in
  let r0 = su2_euler params.(6) params.(7) params.(8) in
  let r1 = su2_euler params.(9) params.(10) params.(11) in
  let v0 = su2_euler params.(12) params.(13) params.(14) in
  let v1 = su2_euler params.(15) params.(16) params.(17) in
  let l = matrix_kron (Compilation.su2_to_matrix l0) (Compilation.su2_to_matrix l1) in
  let v = matrix_kron (Compilation.su2_to_matrix v0) (Compilation.su2_to_matrix v1) in
  let r = matrix_kron (Compilation.su2_to_matrix r0) (Compilation.su2_to_matrix r1) in
  matrix_mul (matrix_mul (matrix_mul (matrix_mul l b_matrix) v) b_matrix) r

let sequence_residual target_flat params =
  let final = flatten_matrix (sequence_matrix_of_params params) in
  let phase = params.(18) in
  let pr = cos phase and pi_ = sin phase in
  Array.init 32 (fun idx ->
      let target_idx = idx / 2 in
      let re = target_flat.(2 * target_idx) and im = target_flat.(2 * target_idx + 1) in
      let scaled_re = (pr *. re) -. (pi_ *. im) in
      let scaled_im = (pr *. im) +. (pi_ *. re) in
      if idx mod 2 = 0 then final.(idx) -. scaled_re
      else final.(idx) -. scaled_im)

let polish_sequence target_flat initial =
  let nparams = Array.length initial in
  let params = ref (Array.copy initial) in
  let residual p = sequence_residual target_flat p in
  let r = ref (residual !params) in
  let cost = ref (norm_squared !r) in
  let lambda = ref 1e-6 in
  let iter = ref 0 in
  let h = 1e-6 in
  while !cost > 1e-24 && !iter < 60 do
    incr iter;
    let base = !r in
    let base_cost = !cost in
    let nrows = Array.length base in
    let jac = Array.make_matrix nrows nparams 0.0 in
    for col = 0 to nparams - 1 do
      let shifted = Array.copy !params in
      shifted.(col) <- shifted.(col) +. h;
      let rr = residual shifted in
      for row = 0 to nrows - 1 do
        jac.(row).(col) <- (rr.(row) -. base.(row)) /. h
      done
    done;
    let jt = real_transpose jac in
    let jtj = real_mul jt jac in
    let jtr = mat_vec jt base in
    let damped =
      Array.init nparams (fun row ->
          Array.init nparams (fun col ->
              if row = col then jtj.(row).(col) +. !lambda
              else jtj.(row).(col)))
    in
    let rhs = scale_vec (-1.0) jtr in
    let accepted = ref false in
    (match solve_linear_system damped rhs with
     | None -> ()
     | Some delta ->
         let candidate = add_vec !params delta in
         let rr = residual candidate in
         let candidate_cost = norm_squared rr in
         if Float.is_finite candidate_cost && candidate_cost < base_cost then begin
           params := candidate;
           r := rr;
           cost := candidate_cost;
           lambda := max 1e-14 (!lambda /. 3.0);
           accepted := true
         end);
    if not !accepted then lambda := !lambda *. 10.0;
    if !lambda > 1e12 then iter := 60
  done;
  (!params, !cost)

(* ---------- Final decomposition and emission ---------- *)

let su2_conj_transpose (gate : su2) = Compilation.su2_conj_transpose gate

let abstract_local gate =
  Compilation.single_qubit_of_su2 gate

let abstract_su2 ?location qubit gate =
  Compilation.located_abstract ?location
    (Compilation.abstract_single_qubit qubit (abstract_local gate))

let physical_b ?location left right =
  Compilation.located_physical ?location
    (Compilation.make_physical_op ~isa:"ashn" ~name:"B"
       ~targets:[ left; right ] ())

let physical_barrier ?location left right =
  Compilation.located_physical ?location
    (Compilation.make_physical_op ~isa:"ashn" ~name:"Barrier"
       ~targets:[ left; right ] ())

let ratio_phase a b =
  { re = (a.re *. b.re) +. (a.im *. b.im);
    im = (a.im *. b.re) -. (a.re *. b.im) }

let all_permutations =
  let rec insert x list =
    match list with
    | [] -> [ [ x ] ]
    | head :: tail ->
        (x :: list) :: List.map (fun rest -> head :: rest) (insert x tail)
  in
  let rec perms = function
    | [] -> [ [] ]
    | head :: tail ->
        List.concat_map (fun rest -> insert head rest) (perms tail)
  in
  perms [ 0; 1; 2; 3 ]

let permutation_parity perm =
  let inversions = ref 0 in
  for i = 0 to Array.length perm - 1 do
    for j = i + 1 to Array.length perm - 1 do
      if perm.(i) > perm.(j) then incr inversions
    done
  done;
  if !inversions mod 2 = 0 then 1.0 else -1.0

let magic_diagonal (weyl : weyl) =
  let m = Kak.magic_basis in
  let md = matrix_conj_transpose m in
  let o = matrix_mul (matrix_mul md (Compilation.weyl_matrix weyl)) m in
  Array.init 4 (fun i -> o.(i).(i))

let local_relation target_weyl p_weyl =
  let dt = magic_diagonal target_weyl in
  let dp = magic_diagonal p_weyl in
  let best_cost = ref infinity and best_perm = ref [| 0; 1; 2; 3 |] in
  List.iter
    (fun perm_list ->
      let perm = Array.of_list perm_list in
      let r0 = ratio_phase dt.(0) dp.(perm.(0)) in
      let cost = ref 0.0 in
      for i = 0 to 3 do
        let ratio = ratio_phase dt.(i) dp.(perm.(i)) in
        let dr = ratio.re -. r0.re and di = ratio.im -. r0.im in
        cost := !cost +. (dr *. dr) +. (di *. di)
      done;
      if !cost < !best_cost then begin
        best_cost := !cost;
        best_perm := perm
      end)
    all_permutations;
  let perm = !best_perm in
  let parity = permutation_parity perm in
  let signs = [| if parity < 0.0 then -1.0 else 1.0; 1.0; 1.0; 1.0 |] in
  let czero = { re = 0.0; im = 0.0 } in
  let o_left =
    Array.init 4 (fun i ->
        Array.init 4 (fun j ->
            if j = perm.(i) then { re = signs.(i); im = 0.0 } else czero))
  in
  let o_right =
    Array.init 4 (fun i ->
        Array.init 4 (fun j ->
            if i = perm.(j) then { re = signs.(j); im = 0.0 } else czero))
  in
  let lrel1, lrel2 = Kak.local_factors_of_magic o_left in
  let rrel1, rrel2 = Kak.local_factors_of_magic o_right in
  (lrel1, lrel2, rrel1, rrel2)

let synthesize_two_qubit ?location ~left ~right gate =
  let matrix = Compilation.two_qubit_matrix gate in
  let target_kak = Kak.decompose matrix in
  let weyl = target_kak.weyl in
  let angles = solve_middle_angles weyl in
  let p = propagate_of_angles angles in
  let p_kak = Kak.decompose p in
  (* P = Lp W Rp, target = Lt W Rt.  Therefore target = (Lt Lp^dag) P (Rp^dag Rt)
     up to global phase. *)
  let lrel1, lrel2, rrel1, rrel2 = local_relation weyl p_kak.weyl in
  let smul a b =
    Compilation.su2_of_matrix
      (matrix_mul (Compilation.su2_to_matrix a) (Compilation.su2_to_matrix b))
  in
  let left0 =
    smul (smul target_kak.k1 lrel1) (su2_conj_transpose p_kak.k1)
  in
  let left1 =
    smul (smul target_kak.k2 lrel2) (su2_conj_transpose p_kak.k2)
  in
  let right0 =
    smul (smul (su2_conj_transpose p_kak.k3) rrel1) target_kak.k3
  in
  let right1 =
    smul (smul (su2_conj_transpose p_kak.k4) rrel2) target_kak.k4
  in
  let euler_of_su2 gate = su2_to_euler gate in
  let a0 = euler_of_su2 left0 and a1 = euler_of_su2 left1 in
  let b0 = euler_of_su2 right0 and b1 = euler_of_su2 right1 in
  let v0 = (angles.(0), angles.(1), angles.(2)) in
  let v1 = (angles.(3), angles.(4), angles.(5)) in
  let (x0, y0, z0) = a0 and (x1, y1, z1) = a1 in
  let (rx0, ry0, rz0) = b0 and (rx1, ry1, rz1) = b1 in
  let (vx0, vy0, vz0) = v0 and (vx1, vy1, vz1) = v1 in
  let initial_params =
    [| x0; y0; z0; x1; y1; z1; rx0; ry0; rz0; rx1; ry1; rz1;
       vx0; vy0; vz0; vx1; vy1; vz1; 0.0 |]
  in
  let target_flat = flatten_matrix matrix in
  let base_params = Array.copy initial_params in
  let base_matrix = sequence_matrix_of_params base_params in
  let dot_re = ref 0.0 and dot_im = ref 0.0 in
  for row = 0 to 3 do
    for col = 0 to 3 do
      let f = base_matrix.(row).(col) and u = matrix.(row).(col) in
      dot_re := !dot_re +. (f.re *. u.re +. f.im *. u.im);
      dot_im := !dot_im +. (f.im *. u.re -. f.re *. u.im)
    done
  done;
  base_params.(18) <- atan2 !dot_im !dot_re;
  let params, cost = polish_sequence target_flat base_params in
  if cost > 1e-18 then
    Frontend.input_error
      "AshN B synthesis failed to polish the two-B decomposition";
  let final_matrix = sequence_matrix_of_params params in
  if not (Compilation.matrix_equal_up_to_global_phase ~tolerance:1e-8
            final_matrix matrix) then
    Frontend.input_error
      "AshN B synthesis verification failed for the two-qubit unitary";
  let l0' = su2_euler params.(0) params.(1) params.(2) in
  let l1' = su2_euler params.(3) params.(4) params.(5) in
  let r0' = su2_euler params.(6) params.(7) params.(8) in
  let r1' = su2_euler params.(9) params.(10) params.(11) in
  let v0' = su2_euler params.(12) params.(13) params.(14) in
  let v1' = su2_euler params.(15) params.(16) params.(17) in
  [
    abstract_su2 ?location left r0';
    abstract_su2 ?location right r1';
    physical_barrier ?location left right;
    physical_b ?location left right;
    physical_barrier ?location left right;
    abstract_su2 ?location left v0';
    abstract_su2 ?location right v1';
    physical_barrier ?location left right;
    physical_b ?location left right;
    physical_barrier ?location left right;
    abstract_su2 ?location left l0';
    abstract_su2 ?location right l1';
    physical_barrier ?location left right;
  ]

(* ---------- Paper Table 1 named gates ---------- *)

type named_gate = {
  name : string;
  aliases : string list;
  weyl : weyl;
  matrix : matrix;
  two_qubit : two_qubit;
}

let normalized_name name =
  let buffer = Buffer.create (String.length name) in
  String.iter
    (fun ch ->
      match ch with
      | 'A' .. 'Z' ->
          Buffer.add_char buffer (Char.lowercase_ascii ch)
      | 'a' .. 'z' | '0' .. '9' -> Buffer.add_char buffer ch
      | _ -> ())
    name;
  Buffer.contents buffer

let named_entry name aliases weyl matrix : named_gate =
  {
    name;
    aliases;
    weyl;
    matrix;
    two_qubit = Compilation.Matrix4 matrix;
  }

let paper_named_gates =
  let mk name aliases a b cc =
    let weyl = Compilation.make_weyl a b cc in
    let matrix =
      match Kak.named_gate_matrix name with
      | Some matrix -> matrix
      | None -> Compilation.weyl_matrix weyl
    in
    named_entry name aliases weyl matrix
  in
  [
    mk "sqrt_iSWAP" [ "sqrtiswap"; "sqrt_iswap" ]
      (pi /. 8.0) (pi /. 8.0) 0.0;
    mk "iSWAP" [ "iswap" ]
      (pi /. 4.0) (pi /. 4.0) 0.0;
    mk "SWAP1/4" [ "swap14"; "swap_1_4" ]
      (pi /. 16.0) (pi /. 16.0) (pi /. 16.0);
    mk "sqrtSWAP" [ "sqrtswap"; "sqrt_swap" ]
      (pi /. 8.0) (pi /. 8.0) (pi /. 8.0);
    mk "SWAP" [ "swap" ]
      (pi /. 4.0) (pi /. 4.0) (pi /. 4.0);
    mk "CV" [ "cv"; "controlledv" ]
      (pi /. 8.0) 0.0 0.0;
    mk "CNOT" [ "cnot"; "cx" ]
      (pi /. 4.0) 0.0 0.0;
    mk "B" [ "b" ]
      (pi /. 4.0) (pi /. 8.0) 0.0;
    mk "ECP†" [ "ecp"; "ecp_dag"; "ecpdag" ]
      (pi /. 4.0) (pi /. 8.0) (-.pi /. 8.0);
    mk "QFT" [ "qft" ]
      (pi /. 4.0) (pi /. 4.0) (pi /. 8.0);
  ]

let paper_named_gate_names =
  List.map (fun (entry : named_gate) -> entry.name) paper_named_gates

let named_gates = paper_named_gates

let find_named_gate name =
  let wanted = normalized_name name in
  List.find_opt
    (fun (entry : named_gate) ->
      normalized_name entry.name = wanted
      || List.exists (fun alias -> normalized_name alias = wanted) entry.aliases)
    named_gates

let named_gate_matrix name =
  Option.map (fun (entry : named_gate) -> entry.matrix) (find_named_gate name)

let named_weyl name =
  Option.map (fun (entry : named_gate) -> entry.weyl) (find_named_gate name)

let named_two_qubit name =
  Option.map (fun (entry : named_gate) -> entry.two_qubit) (find_named_gate name)

let synthesize_named ~left ~right name =
  match find_named_gate name with
  | Some entry -> synthesize_two_qubit ~left ~right entry.two_qubit
  | None ->
      Frontend.input_error "unknown AshN named two-qubit gate %S" name

(* ---------- Pass ---------- *)

let pass =
  {
    Compilation.name = "ashn-b-synthesis";
    target = Some "ashn";
    run =
      (fun (program : Compilation.program) ->
        let rewritten = ref 0 in
        let output = ref [] in
        let emit op = output := op :: !output in
        List.iter
          (fun (located : Compilation.located_operation) ->
            match located.operation with
            | Compilation.Abstract
                (Compilation.Two_qubit { qubits = (left, right); gate }) ->
                incr rewritten;
                List.iter emit
                  (synthesize_two_qubit ?location:located.location ~left ~right
                     gate)
            | Compilation.Abstract _ | Compilation.Physical _ ->
                emit located)
          program.operations;
        let result = List.rev !output in
        let program' = Compilation.make_program result in
        Compilation.make_pass_result ~rewritten:!rewritten program')
  }
