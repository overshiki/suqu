(* Pure-OCaml two-qubit KAK/Weyl canonical decomposition.
   Given any SU(4) unitary, find local SU(2) factors K1..K4, Weyl coefficients
   (a,b,c) in the canonical chamber and an overall phase {1,i} such that
   U = phase * (K1 kron K2) * exp(i(a XX + b YY + c ZZ)) * (K3 kron K4).
   The implementation transforms to the magic basis, diagonalizes the
   symmetric unitary with a real 4x4 Jacobi eigensolver, picks a chamber
   representative over permutations/signs/global phase, and extracts the
   local factors.  Exact synthesis of named gates is covered by fixtures in
   tests/fixtures/p104_kak.json. *)

open Compilation

type named_gate = {
  name : string;
  matrix : Compilation.matrix;
  weyl : Compilation.weyl;
}

let cadd = Compilation.complex_add
let csub = Compilation.complex_sub
let cmul = Compilation.complex_mul
let cscale = Compilation.complex_scale
let cconj = Compilation.complex_conj
let cabs = Compilation.complex_abs
let c = Compilation.complex
let czero = Compilation.complex_zero
let cone = Compilation.complex_one
let ci = Compilation.complex_i
let cdiv = complex_div
let csqrt = complex_sqrt
let cexp_i = complex_exp_i
let cabs2 = complex_abs2

let pi = Float.pi
let pi4 = pi /. 4.0

(* Magic basis M = 1/sqrt(2) * [[I, iY]] in the usual Bell basis; it maps
   local SU(2) x SU(2) factors to real orthogonal matrices and symmetric
   two-qubit unitaries to a convenient diagonal form. *)
let magic_basis_matrix () =
  let s = 1.0 /. sqrt 2.0 in
  let entry re im = c (s *. re) (s *. im) in
  [|
    [| entry 1.0 0.0; entry 0.0 1.0; entry 0.0 0.0; entry 0.0 0.0 |];
    [| entry 0.0 0.0; entry 0.0 0.0; entry 0.0 1.0; entry 1.0 0.0 |];
    [| entry 0.0 0.0; entry 0.0 0.0; entry 0.0 1.0; entry (-1.0) 0.0 |];
    [| entry 1.0 0.0; entry 0.0 (-1.0); entry 0.0 0.0; entry 0.0 0.0 |];
  |]

let magic_basis = magic_basis_matrix ()

let validate_unit_size matrix =
  if Array.length matrix <> 4 then
    raise
      (Compilation.Invalid_unitary
         (Printf.sprintf "Kak: expected a 4x4 matrix, got %d row(s)"
            (Array.length matrix)));
  Array.iteri
    (fun row values ->
      if Array.length values <> 4 then
        raise
          (Compilation.Invalid_unitary
             (Printf.sprintf "Kak: row %d has %d column(s), expected 4" row
                (Array.length values))))
    matrix

(* Validate a 4x4 unitary and remove its determinant phase, returning an
   SU(4) representative. *)
let cancel_global_phase matrix =
  validate_unit_size matrix;
  let validated = Compilation.su4_of_matrix matrix in
  require_finite_matrix "Kak.cancel_global_phase" validated;
  let determinant = matrix_determinant validated in
  let modulus = cabs determinant in
  if modulus < 1e-12 then
    raise (Compilation.Invalid_unitary "Kak: matrix determinant is zero");
  let phase = atan2 determinant.im determinant.re in
  let scale = cexp_i (-.phase /. 4.0) in
  Compilation.matrix_scale scale validated

let in_weyl_chamber ?(tolerance = 1e-9) (weyl : Compilation.weyl) =
  let a = weyl.a and b = weyl.b and c = weyl.c in
  let tol = tolerance in
  Float.is_finite a && Float.is_finite b && Float.is_finite c
  && a >= -.tol && a <= pi4 +. tol && b >= -.tol && b <= a +. tol
  && abs_float c <= b +. tol

let weyl_chamber weyl = in_weyl_chamber weyl

let clamp_value x =
  if abs_float x < 1e-11 then 0.0
  else if abs_float (x -. pi4) < 1e-11 then pi4
  else if abs_float (x +. pi4) < 1e-11 then -.pi4
  else x

let clamp_weyl a b c =
  let a = clamp_value a in
  let b = clamp_value b in
  let c = clamp_value c in
  let a = if a < 0.0 && a > -1e-9 then 0.0 else a in
  let b = if b < 0.0 && b > -1e-9 then 0.0 else b in
  (a, b, c)

let theta_of_abc a b c =
  [| a -. b +. c; -.a +. b +. c; a +. b -. c; -.a -. b -. c |]

let abc_of_theta t0 t1 t2 =
  (((t0 +. t2) /. 2.0), ((t1 +. t2) /. 2.0), ((t0 +. t1) /. 2.0))

let phase_matches_theta_tolerance = 1e-6

let permutations_of_four =
  let rec insert x = function
    | [] -> [ [ x ] ]
    | head :: tail ->
        (x :: head :: tail) :: List.map (fun rest -> head :: rest) (insert x tail)
  in
  let rec perms = function
    | [] -> [ [] ]
    | head :: tail ->
        List.concat_map (fun rest -> insert head rest) (perms tail)
  in
  List.map Array.of_list (perms [ 0; 1; 2; 3 ])

(* Search permutations, even sign flips and global phase {1,i} for a Weyl
   coordinate triple in the canonical chamber; prefer the largest c then a
   then b so the representative is deterministic on chamber faces. *)
let select_candidate_record ~tolerance ~d =
  let best = ref None in
  let better (a, b, cval) (best_a, best_b, best_c) =
    let eps = 1e-8 in
    if cval > best_c +. eps then true
    else if cval < best_c -. eps then false
    else if a > best_a +. eps then true
    else if a < best_a -. eps then false
    else b > best_b +. eps
  in
  let check permutation global_phase sign_mask =
    let bits =
      let count = ref 0 in
      for j = 0 to 3 do
        if (sign_mask land (1 lsl j)) <> 0 then incr count
      done;
      !count
    in
    if bits mod 2 = 0 then
      let dc =
        Array.init 4 (fun j ->
            let sign =
              if (sign_mask land (1 lsl j)) <> 0 then -1.0 else 1.0
            in
            cscale sign (cmul global_phase d.(permutation.(j))))
      in
      let theta = Array.map (fun z -> atan2 z.im z.re) dc in
      let a, b, cc = abc_of_theta theta.(0) theta.(1) theta.(2) in
      let chamber_tol = Float.max tolerance 1e-8 in
      let in_chamber =
        Float.is_finite a && Float.is_finite b && Float.is_finite cc
        && a >= -.chamber_tol && a <= pi4 +. chamber_tol
        && b >= -.chamber_tol && b <= a +. chamber_tol
        && abs_float cc <= b +. chamber_tol
      in
      if in_chamber then begin
        let canonical_theta = theta_of_abc a b cc in
        let phase_ok =
          Array.for_all
            (fun j ->
              let expected = cexp_i canonical_theta.(j) in
              cabs (csub expected dc.(j)) <= phase_matches_theta_tolerance)
            [| 0; 1; 2; 3 |]
        in
        if phase_ok then
          match !best with
          | None -> best := Some (a, b, cc, permutation, global_phase, sign_mask)
          | Some (best_a, best_b, best_c, _, _, _) ->
              if better (a, b, cc) (best_a, best_b, best_c) then
                best := Some (a, b, cc, permutation, global_phase, sign_mask)
      end
  in
  List.iter
    (fun permutation ->
      List.iter
        (fun global_phase ->
          for sign_mask = 0 to 15 do
            check permutation global_phase sign_mask
          done)
        [ cone; ci ])
    permutations_of_four;
  match !best with
  | None ->
      raise
        (Compilation.Invalid_unitary
           "Kak: no Weyl chamber representative found for the matrix")
  | Some (a, b, cval, permutation, global_phase, sign_mask) ->
      let a, b, cval = clamp_weyl a b cval in
      (a, b, cval, permutation, global_phase, sign_mask)

(* Real signed permutation construction for the selected Weyl transformation. *)

let permutation_matrix permutation =
  let p = Array.make_matrix 4 4 0.0 in
  for row = 0 to 3 do
    p.(row).(permutation.(row)) <- 1.0
  done;
  p

let sign_matrix sign_mask =
  Array.init 4 (fun row ->
      Array.init 4 (fun col ->
          if row = col then
            if (sign_mask land (1 lsl row)) <> 0 then -1.0 else 1.0
          else 0.0))

let complex_matrix_of_real m = complex_of_real_matrix m

(* Factor a real orthogonal 4x4 matrix into K1 kron K2 with K1,K2 in SU(2),
   using the magic basis blocks.  Returns SU(2) factors after determinant
   normalization and residual check. *)
let extract_local (o : real_matrix) : Compilation.su2 * Compilation.su2 =
  let m = magic_basis_matrix () in
  let left = complex_matrix_of_real o in
  let l =
    Compilation.matrix_mul
      (Compilation.matrix_mul m left)
      (Compilation.matrix_conj_transpose m)
  in
  let best_norm = ref (-1.0) in
  let best_block = ref (Array.make_matrix 2 2 czero) in
  for p = 0 to 1 do
    for q = 0 to 1 do
      let block =
        Array.init 2 (fun r ->
            Array.init 2 (fun col -> l.((2 * p) + r).((2 * q) + col)))
      in
      let norm =
        Array.fold_left
          (fun acc row ->
            Array.fold_left (fun acc z -> acc +. cabs2 z) acc row)
          0.0 block
      in
      if norm > !best_norm then begin
        best_norm := norm;
        best_block := block
      end
    done
  done;
  let scale = sqrt (!best_norm /. 2.0) in
  if not (scale > 1e-14) then
    raise
      (Compilation.Invalid_unitary
         "Kak: local factor extraction encountered a zero block");
  let b_factor =
    Array.map (Array.map (fun z -> cscale (1.0 /. scale) z)) !best_block
  in
  let a_factor =
    Array.init 2 (fun p ->
        Array.init 2 (fun q ->
            let sum = ref czero in
            for r = 0 to 1 do
              for col = 0 to 1 do
                let blk = l.((2 * p) + r).((2 * q) + col) in
                sum := cadd !sum (cmul (cconj b_factor.(r).(col)) blk)
              done
            done;
            cscale 0.5 !sum))
  in
  let det2 m =
    csub (cmul m.(0).(0) m.(1).(1)) (cmul m.(0).(1) m.(1).(0))
  in
  let normalize m =
    let determinant = det2 m in
    let root = csqrt determinant in
    if cabs root < 1e-14 then
      raise
        (Compilation.Invalid_unitary
           "Kak: local factor has zero determinant during extraction");
    Array.map (Array.map (fun z -> cdiv z root)) m
  in
  let k1 = normalize a_factor in
  let k2 = normalize b_factor in
  let tensor = Compilation.matrix_kron k1 k2 in
  let ratio =
    let pivot_row = ref 0 in
    let pivot_col = ref 0 in
    let best_abs = ref (-1.0) in
    for r = 0 to 3 do
      for col = 0 to 3 do
        let magnitude = cabs l.(r).(col) in
        if magnitude > !best_abs then begin
          best_abs := magnitude;
          pivot_row := r;
          pivot_col := col
        end
      done
    done;
    cdiv l.(!pivot_row).(!pivot_col) tensor.(!pivot_row).(!pivot_col)
  in
  let global_factor = ref ratio in
  let k1 =
    if cabs (cadd ratio cone) < 1e-5 then begin
      global_factor := cone;
      matrix_neg k1
    end
    else k1
  in
  let check = Compilation.matrix_kron k1 k2 in
  let residual = matrix_max_abs (matrix_sub (Compilation.matrix_scale !global_factor check) l) in
  if residual > 1e-7 then
    raise
      (Compilation.Invalid_unitary
         (Printf.sprintf
            "Kak: local factor extraction residual %.3e exceeds tolerance" residual));
  (Compilation.su2_of_matrix ~tolerance:1e-7 k1, Compilation.su2_of_matrix ~tolerance:1e-7 k2)

let local_factors_of_magic (matrix : Compilation.matrix) =
  if Array.length matrix <> 4 || Array.length matrix.(0) <> 4 then
    raise (Compilation.Invalid_unitary "Kak.local_factors_of_magic: expected 4x4");
  let o =
    Array.init 4 (fun r ->
        Array.init 4 (fun col ->
            let z = matrix.(r).(col) in
            if Float.abs z.im > 1e-7 then
              raise
                (Compilation.Invalid_unitary
                   "Kak.local_factors_of_magic: matrix is not real");
            z.re))
  in
  extract_local o

(* Main KAK decomposition.  Steps:
   1. normalize to SU(4) and transform to the magic basis;
   2. diagonalize the symmetric unitary with Jacobi (trying a few generic
      real combinations because the decomposition is degenerate on faces);
   3. choose the canonical Weyl chamber representative;
   4. extract local SU(2) factors and the overall phase. *)
let decompose ?(tolerance = 1e-10) matrix =
  if not (Float.is_finite tolerance && tolerance > 0.0) then
    invalid_arg "Kak.decompose: tolerance must be finite and positive";
  let normalized = cancel_global_phase matrix in
  let m = magic_basis_matrix () in
  let m_dag = Compilation.matrix_conj_transpose m in
  let um =
    Compilation.matrix_mul (Compilation.matrix_mul m_dag normalized) m
  in
  (* A = U_m^T U_m is symmetric unitary. *)
  let a_matrix =
    Compilation.matrix_mul (matrix_transpose um) um
  in
  let b_real =
    Array.init 4 (fun r -> Array.init 4 (fun col -> a_matrix.(r).(col).re))
  in
  let c_real =
    Array.init 4 (fun r -> Array.init 4 (fun col -> a_matrix.(r).(col).im))
  in
  (* Find a real orthogonal Q diagonalizing A.  B and C commute, so a generic
     real combination B + alpha C has the same eigenvectors as both. *)
  let alphas = [ 0.6180339887498949; 0.3819660112501051; 0.7548776662466927 ] in
  let rec find_q = function
    | [] ->
        raise
          (Compilation.Invalid_unitary
             "Kak: failed to diagonalize symmetric unitary magic-basis matrix")
    | alpha :: rest ->
        let r_matrix =
          Array.init 4 (fun row ->
              Array.init 4 (fun col ->
                  b_real.(row).(col) +. (alpha *. c_real.(row).(col))))
        in
        let _, q = jacobi_symmetric r_matrix in
        let q_complex = complex_of_real_matrix q in
        let a_rotated =
          Compilation.matrix_mul
            (Compilation.matrix_mul (matrix_transpose q_complex) a_matrix)
            q_complex
        in
        let off_diag = ref 0.0 in
        for row = 0 to 3 do
          for col = 0 to 3 do
            if row <> col then
              off_diag := Float.max !off_diag (cabs a_rotated.(row).(col))
          done
        done;
        if !off_diag <= Float.max 1e-9 tolerance then q else find_q rest
  in
  let q = find_q alphas in
  (* q columns are eigenvectors; normalize determinant to +1 for O2 = q^T. *)
  let q =
    if real_det4 q < 0.0 then
      Array.init 4 (fun row ->
          Array.init 4 (fun col -> if col = 3 then -.q.(row).(col) else q.(row).(col)))
    else q
  in
  let o2 = real_transpose q in
  let q_complex = complex_of_real_matrix q in
  let v = Compilation.matrix_mul um q_complex in
  let d = Array.make 4 czero in
  let o1 = Array.make_matrix 4 4 0.0 in
  for col = 0 to 3 do
    let pivot_row = ref 0 in
    let pivot_abs = ref (-1.0) in
    for row = 0 to 3 do
      let magnitude = cabs v.(row).(col) in
      if magnitude > !pivot_abs then begin
        pivot_abs := magnitude;
        pivot_row := row
      end
    done;
    if not (!pivot_abs > 1e-14) then
      raise
        (Compilation.Invalid_unitary
           "Kak: magic-basis decomposition found a zero column phase");
    let pivot = v.(!pivot_row).(col) in
    let phase = cscale (1.0 /. !pivot_abs) pivot in
    d.(col) <- phase;
    for row = 0 to 3 do
      let entry = cmul v.(row).(col) (cconj phase) in
      o1.(row).(col) <- entry.re
    done
  done;
  (* Choose the sign of one D entry so that O1 has determinant +1; O2 already
     has determinant +1. *)
  let o1 =
    if real_det4 o1 < 0.0 then begin
      d.(0) <- cscale (-1.0) d.(0);
      for row = 0 to 3 do
        o1.(row).(0) <- -.o1.(row).(0)
      done;
      o1
    end
    else o1
  in
  let a, b, cval, permutation, global_phase, sign_mask =
    select_candidate_record ~tolerance ~d
  in
  let p_matrix = permutation_matrix permutation in
  let s_matrix = sign_matrix sign_mask in
  let p_transpose = real_transpose p_matrix in
  let o1p = real_mul (real_mul o1 p_transpose) s_matrix in
  let o2p = real_mul p_matrix o2 in
  let o1p, o2p =
    if real_det4 o1p < 0.0 then
      let reflection =
        Array.init 4 (fun row ->
            Array.init 4 (fun col ->
                if row = col && row = 0 then -1.0
                else if row = col then 1.0
                else 0.0))
      in
      (real_mul o1p reflection, real_mul reflection o2p)
    else (o1p, o2p)
  in
  if real_det4 o1p < 0.0 || real_det4 o2p < 0.0 then
    raise
      (Compilation.Invalid_unitary
         "Kak: local factors do not have determinant +1 after canonicalization");
  let phase, o1p =
    if cabs (csub global_phase ci) < 1e-12 then
      (Compilation.Phase_i, real_scale_matrix o1p (-1.0))
    else (Compilation.Phase_one, o1p)
  in
  let k1, k2 = extract_local o1p in
  let k3, k4 = extract_local o2p in
  Compilation.make_kak ~phase ~k1 ~k2
    ~weyl:(Compilation.make_weyl a b cval) ~k3 ~k4 ()

(* Canonical Weyl coordinates of a Weyl/Kak/Matrix4 gate, plus named-gate
   accessors used by fixtures and tests. *)
let canonical_weyl ?(tolerance = 1e-10) (weyl : Compilation.weyl) =
  let kak = decompose ~tolerance (Compilation.weyl_matrix weyl) in
  Compilation.make_weyl kak.weyl.a kak.weyl.b kak.weyl.c

let reconstruct = Compilation.kak_matrix

(* Re-canonicalize any two-qubit gate representation. *)
let canonicalize ?(tolerance = 1e-10) (gate : Compilation.two_qubit) =
  match gate with
  | Compilation.Weil weyl -> decompose ~tolerance (Compilation.weyl_matrix weyl)
  | Compilation.Kak kak -> decompose ~tolerance (Compilation.kak_matrix kak)
  | Compilation.Matrix4 matrix -> decompose ~tolerance matrix

(* Named-gate table with the Weyl coordinates from the AshN/KAK literature:
   B = (pi/4, pi/8, 0), CZ/CNOT = (pi/4, 0, 0), iSWAP = (pi/4, pi/4, 0),
   SWAP = (pi/4, pi/4, pi/4). *)
let named_identity = Compilation.matrix_identity 4

let named_cz =
  [|
    [| cone; czero; czero; czero |];
    [| czero; cone; czero; czero |];
    [| czero; czero; cone; czero |];
    [| czero; czero; czero; c (-1.0) 0.0 |];
  |]

let named_cnot =
  [|
    [| cone; czero; czero; czero |];
    [| czero; cone; czero; czero |];
    [| czero; czero; czero; cone |];
    [| czero; czero; cone; czero |];
  |]

let named_iswap =
  [|
    [| cone; czero; czero; czero |];
    [| czero; czero; ci; czero |];
    [| czero; ci; czero; czero |];
    [| czero; czero; czero; cone |];
  |]

let named_swap =
  [|
    [| cone; czero; czero; czero |];
    [| czero; czero; cone; czero |];
    [| czero; cone; czero; czero |];
    [| czero; czero; czero; cone |];
  |]

let named_b =
  Compilation.weyl_matrix
    (Compilation.make_weyl (pi /. 4.0) (pi /. 8.0) 0.0)

let named_gate_entries =
  [
    ("I", named_identity, Compilation.make_weyl 0.0 0.0 0.0);
    ("CZ", named_cz, Compilation.make_weyl pi4 0.0 0.0);
    ("CNOT", named_cnot, Compilation.make_weyl pi4 0.0 0.0);
    ("CX", named_cnot, Compilation.make_weyl pi4 0.0 0.0);
    ("iSWAP", named_iswap, Compilation.make_weyl pi4 pi4 0.0);
    ("ISWAP", named_iswap, Compilation.make_weyl pi4 pi4 0.0);
    ("SWAP", named_swap, Compilation.make_weyl pi4 pi4 pi4);
    ("B", named_b, Compilation.make_weyl pi4 (pi /. 8.0) 0.0);
  ]

let named_gates : named_gate list =
  List.map
    (fun (name, matrix, weyl) -> ({ name; matrix; weyl } : named_gate))
    named_gate_entries

let named_gate_names =
  List.map (fun (gate : named_gate) -> gate.name) named_gates

let find_named_gate name =
  List.find_opt
    (fun (gate : named_gate) -> String.equal gate.name name)
    named_gates

let named_gate_matrix name =
  Option.map (fun gate -> gate.matrix) (find_named_gate name)

let named_weyl name = Option.map (fun (gate : named_gate) -> gate.weyl)
    (find_named_gate name)

let named_kak name =
  Option.map (fun gate -> decompose gate.matrix) (find_named_gate name)

let named_two_qubit name =
  Option.map (fun kak -> Compilation.Kak kak) (named_kak name)
