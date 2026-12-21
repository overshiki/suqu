(* Exact complex and real linear algebra shared by compiler targets.
   No numeric-engine dependency; every operation validates shapes and
   finiteness before computing. *)

exception Invalid_unitary of string

let invalid_unitary message = raise (Invalid_unitary message)

(* ---------- Complex scalars ---------- *)

type complex = {
  re : float;
  im : float;
}

let complex re im = { re; im }
let complex_zero = { re = 0.0; im = 0.0 }
let complex_one = { re = 1.0; im = 0.0 }
let complex_i = { re = 0.0; im = 1.0 }

let complex_add left right = { re = left.re +. right.re; im = left.im +. right.im }
let complex_sub left right = { re = left.re -. right.re; im = left.im -. right.im }
let complex_mul left right =
  { re = (left.re *. right.re) -. (left.im *. right.im);
    im = (left.re *. right.im) +. (left.im *. right.re) }
let complex_scale factor value = { re = factor *. value.re; im = factor *. value.im }
let complex_conj value = { re = value.re; im = -.value.im }
let complex_abs value = hypot value.re value.im
let complex_abs2 value = (value.re *. value.re) +. (value.im *. value.im)
let complex_finite value = Float.is_finite value.re && Float.is_finite value.im

let complex_div a b =
  let denominator = complex_abs2 b in
  if denominator = 0.0 then invalid_arg "Linalg: complex division by zero";
  complex
    (((a.re *. b.re) +. (a.im *. b.im)) /. denominator)
    (((a.im *. b.re) -. (a.re *. b.im)) /. denominator)

let complex_sqrt z =
  let modulus = complex_abs z in
  if modulus = 0.0 then complex_zero
  else
    let real_part = sqrt (max 0.0 ((modulus +. z.re) /. 2.0)) in
    let imag_part = sqrt (max 0.0 ((modulus -. z.re) /. 2.0)) in
    if z.im < 0.0 then complex real_part (-.imag_part)
    else if z.im > 0.0 then complex real_part imag_part
    else if z.re < 0.0 then complex 0.0 imag_part
    else complex real_part 0.0

let complex_exp_i angle = complex (cos angle) (sin angle)

(* ---------- Complex matrices ---------- *)

type matrix = complex array array

let matrix_of_rows rows = Array.of_list (List.map Array.of_list rows)
let matrix_rows matrix = Array.length matrix
let matrix_cols matrix =
  if Array.length matrix = 0 then 0 else Array.length matrix.(0)

(* Every matrix operation checks rectangularity first; an empty matrix has
   0 columns. *)
let require_rectangular label matrix =
  let rows = matrix_rows matrix in
  let cols = matrix_cols matrix in
  for row = 0 to rows - 1 do
    if Array.length matrix.(row) <> cols then
      invalid_arg (Printf.sprintf "%s: matrix rows have different lengths" label)
  done;
  (rows, cols)

let matrix_identity dimension =
  if dimension < 0 then invalid_arg "matrix_identity: negative dimension";
  Array.init dimension (fun row ->
      Array.init dimension (fun column ->
          if row = column then complex_one else complex_zero))

let matrix_zero rows cols =
  if rows < 0 || cols < 0 then invalid_arg "matrix_zero: negative dimension";
  Array.init rows (fun _ -> Array.make cols complex_zero)

let matrix_mul left right =
  let left_rows, left_cols = require_rectangular "matrix_mul" left in
  let right_rows, right_cols = require_rectangular "matrix_mul" right in
  if left_cols <> right_rows then
    invalid_arg
      (Printf.sprintf "matrix_mul: incompatible dimensions (%dx%d times %dx%d)" left_rows
         left_cols right_rows right_cols);
  Array.init left_rows (fun row ->
      Array.init right_cols (fun column ->
          let sum = ref complex_zero in
          for inner = 0 to left_cols - 1 do
            sum := complex_add !sum (complex_mul left.(row).(inner) right.(inner).(column))
          done;
          !sum))

let matrix_kron left right =
  let left_rows, left_cols = require_rectangular "matrix_kron" left in
  let right_rows, right_cols = require_rectangular "matrix_kron" right in
  Array.init (left_rows * right_rows) (fun row ->
      Array.init (left_cols * right_cols) (fun column ->
          let left_value = left.(row / right_rows).(column / right_cols) in
          let right_value = right.(row mod right_rows).(column mod right_cols) in
          complex_mul left_value right_value))

let matrix_add left right =
  let left_rows, left_cols = require_rectangular "matrix_add" left in
  let right_rows, right_cols = require_rectangular "matrix_add" right in
  if left_rows <> right_rows || left_cols <> right_cols then
    invalid_arg "matrix_add: incompatible dimensions";
  Array.init left_rows (fun row ->
      Array.init left_cols (fun column ->
          complex_add left.(row).(column) right.(row).(column)))

let matrix_sub left right =
  let left_rows, left_cols = require_rectangular "matrix_sub" left in
  let right_rows, right_cols = require_rectangular "matrix_sub" right in
  if left_rows <> right_rows || left_cols <> right_cols then
    invalid_arg "matrix_sub: incompatible dimensions";
  Array.init left_rows (fun row ->
      Array.init left_cols (fun column ->
          complex_sub left.(row).(column) right.(row).(column)))

let matrix_neg matrix =
  let rows, cols = require_rectangular "matrix_neg" matrix in
  Array.init rows (fun row ->
      Array.init cols (fun column -> complex_scale (-1.0) matrix.(row).(column)))

let matrix_conj_transpose matrix =
  let rows, cols = require_rectangular "matrix_conj_transpose" matrix in
  Array.init cols (fun row ->
      Array.init rows (fun column -> complex_conj matrix.(column).(row)))

let matrix_transpose matrix =
  let rows, cols = require_rectangular "matrix_transpose" matrix in
  Array.init cols (fun row ->
      Array.init rows (fun column -> matrix.(column).(row)))

let matrix_scale factor matrix =
  let rows, cols = require_rectangular "matrix_scale" matrix in
  Array.init rows (fun row ->
      Array.init cols (fun column -> complex_mul factor matrix.(row).(column)))

let matrix_trace matrix =
  let rows, cols = require_rectangular "matrix_trace" matrix in
  if rows <> cols then invalid_arg "matrix_trace: matrix must be square";
  let total = ref complex_zero in
  for index = 0 to rows - 1 do
    total := complex_add !total matrix.(index).(index)
  done;
  !total

let check_tolerance label tolerance =
  if not (Float.is_finite tolerance && tolerance >= 0.0) then
    invalid_arg (Printf.sprintf "%s: tolerance must be finite and non-negative" label)

let matrix_equal ?(tolerance = 1e-12) left right =
  check_tolerance "matrix_equal" tolerance;
  let left_rows, left_cols = require_rectangular "matrix_equal" left in
  let right_rows, right_cols = require_rectangular "matrix_equal" right in
  if left_rows <> right_rows || left_cols <> right_cols then false
  else
    let equal = ref true in
    for row = 0 to left_rows - 1 do
      for column = 0 to left_cols - 1 do
        if complex_abs (complex_sub left.(row).(column) right.(row).(column)) > tolerance then
          equal := false
      done
    done;
    !equal

(* Compare unitaries after removing one global phase inferred from the
   largest-magnitude entry (stable even when that entry is tiny). *)
let matrix_equal_up_to_global_phase ?(tolerance = 1e-12) left right =
  check_tolerance "matrix_equal_up_to_global_phase" tolerance;
  let left_rows, left_cols = require_rectangular "matrix_equal_up_to_global_phase" left in
  let right_rows, right_cols = require_rectangular "matrix_equal_up_to_global_phase" right in
  if left_rows <> right_rows || left_cols <> right_cols then false
  else
    let best_row = ref 0 in
    let best_column = ref 0 in
    let best_magnitude = ref (-1.0) in
    for row = 0 to right_rows - 1 do
      for column = 0 to right_cols - 1 do
        let magnitude = complex_abs right.(row).(column) in
        if magnitude > !best_magnitude then (
          best_magnitude := magnitude;
          best_row := row;
          best_column := column)
      done
    done;
    if !best_magnitude <= tolerance then matrix_equal ~tolerance left right
    else
      let left_entry = left.(!best_row).(!best_column) in
      let right_entry = right.(!best_row).(!best_column) in
      let product = complex_mul left_entry (complex_conj right_entry) in
      let product_magnitude = complex_abs product in
      if product_magnitude <= tolerance then false
      else
        let phase = complex_scale (1.0 /. product_magnitude) product in
        matrix_equal ~tolerance left (matrix_scale phase right)

let matrix_max_abs matrix =
  let rows, cols = require_rectangular "matrix_max_abs" matrix in
  let maximum = ref 0.0 in
  for row = 0 to rows - 1 do
    for column = 0 to cols - 1 do
      maximum := max !maximum (complex_abs matrix.(row).(column))
    done
  done;
  !maximum

let require_finite_matrix label matrix =
  let rows, cols = require_rectangular label matrix in
  for row = 0 to rows - 1 do
    for column = 0 to cols - 1 do
      if not (complex_finite matrix.(row).(column)) then
        invalid_unitary
          (Printf.sprintf "%s: matrix[%d,%d] is not finite" label row column)
    done
  done

(* Matrix exponential by scaling-and-squaring plus a truncated Taylor series
   (100 terms); adequate for the small skew-Hermitian exponents used by Weyl
   synthesis and fixtures. *)
let matrix_exp matrix =
  let rows, cols = require_rectangular "matrix_exp" matrix in
  if rows <> cols then invalid_arg "matrix_exp: matrix must be square";
  let maximum = matrix_max_abs matrix in
  if maximum = 0.0 then matrix_identity rows
  else
    let rec choose_scale exponent =
      if maximum /. (2.0 ** float exponent) <= 0.5 then exponent
      else choose_scale (exponent + 1)
    in
    let exponent = choose_scale 0 in
    let scaled = matrix_scale (complex (1.0 /. (2.0 ** float exponent)) 0.0) matrix in
    let identity = matrix_identity rows in
    let term = ref identity in
    let sum = ref identity in
    let index = ref 1 in
    let finished = ref false in
    while (not !finished) && !index <= 100 do
      let factor = complex (1.0 /. float !index) 0.0 in
      term := matrix_scale factor (matrix_mul !term scaled);
      sum := matrix_add !sum !term;
      if matrix_max_abs !term <= 1e-16 then finished := true;
      incr index
    done;
    let result = ref !sum in
    for _ = 1 to exponent do
      result := matrix_mul !result !result
    done;
    !result

(* Complex determinant by cofactor expansion; square matrices of small size. *)
let matrix_determinant matrix =
  let n, cols = require_rectangular "matrix_determinant" matrix in
  if n <> cols then invalid_arg "matrix_determinant: matrix must be square";
  let rec det_of_size size rows cols =
    if size = 1 then matrix.(rows.(0)).(cols.(0))
    else
      let total = ref complex_zero in
      for column = 0 to size - 1 do
        let minor_rows = Array.make (size - 1) 0 in
        let minor_cols = Array.make (size - 1) 0 in
        let ri = ref 0 in
        for r = 1 to size - 1 do
          minor_rows.(!ri) <- rows.(r);
          incr ri
        done;
        let cj = ref 0 in
        for col = 0 to size - 1 do
          if col <> column then begin
            minor_cols.(!cj) <- cols.(col);
            incr cj
          end
        done;
        let entry = matrix.(rows.(0)).(cols.(column)) in
        let cofactor = complex_mul entry (det_of_size (size - 1) minor_rows minor_cols) in
        let signed = if column mod 2 = 0 then cofactor else complex_scale (-1.0) cofactor in
        total := complex_add !total signed
      done;
      !total
  in
  if n = 0 then complex_one
  else
    det_of_size n (Array.init n Fun.id) (Array.init n Fun.id)

let pauli_i = matrix_identity 2
let pauli_x = matrix_of_rows [ [ complex_zero; complex_one ]; [ complex_one; complex_zero ] ]
let pauli_y =
  matrix_of_rows [ [ complex_zero; complex 0.0 (-1.0) ]; [ complex_i; complex_zero ] ]
let pauli_z =
  matrix_of_rows [ [ complex_one; complex_zero ]; [ complex_zero; complex (-1.0) 0.0 ] ]

let hadamard =
  let s = 1.0 /. sqrt 2.0 in
  matrix_of_rows [ [ complex s 0.0; complex s 0.0 ]; [ complex s 0.0; complex (-.s) 0.0 ] ]

let phase_s = matrix_of_rows [ [ complex_one; complex_zero ]; [ complex_zero; complex_i ] ]

(* exp(i theta pauli) = cos(theta) I + i sin(theta) pauli. *)
let exp_i_pauli pauli theta =
  let identity = matrix_identity (matrix_rows pauli) in
  matrix_add
    (matrix_scale (complex (cos theta) 0.0) identity)
    (matrix_scale (complex 0.0 (sin theta)) pauli)

(* ---------- SU(2) and single-qubit gates ---------- *)

type su2 = {
  m00 : complex;
  m01 : complex;
  m10 : complex;
  m11 : complex;
}

(* Construct and validate an SU(2) element from four complex entries:
   orthonormal columns and determinant +1 within tolerance. *)
let su2_make ?(tolerance = 1e-12) m00 m01 m10 m11 =
  check_tolerance "su2_make" tolerance;
  if not (List.for_all complex_finite [ m00; m01; m10; m11 ]) then
    invalid_unitary "SU(2) entries must be finite";
  let squared value = value.re *. value.re +. value.im *. value.im in
  let norm_column_left = abs_float (squared m00 +. squared m10 -. 1.0) in
  let norm_column_right = abs_float (squared m01 +. squared m11 -. 1.0) in
  let orthogonality =
    complex_abs
      (complex_add (complex_mul m00 (complex_conj m01))
         (complex_mul m10 (complex_conj m11)))
  in
  let determinant = complex_sub (complex_mul m00 m11) (complex_mul m01 m10) in
  let determinant_error = complex_abs (complex_sub determinant complex_one) in
  let error =
    List.fold_left max 0.0
      [ norm_column_left; norm_column_right; orthogonality; determinant_error ]
  in
  if error > tolerance then
    invalid_unitary
      (Printf.sprintf "matrix is not in SU(2) (max unitarity/determinant error %.3g)" error);
  { m00; m01; m10; m11 }

let su2_of_matrix ?(tolerance = 1e-12) matrix =
  check_tolerance "su2_of_matrix" tolerance;
  let rows, cols = require_rectangular "su2_of_matrix" matrix in
  if rows <> 2 || cols <> 2 then
    invalid_unitary (Printf.sprintf "SU(2) matrix must be 2x2, got %dx%d" rows cols);
  su2_make ~tolerance matrix.(0).(0) matrix.(0).(1) matrix.(1).(0) matrix.(1).(1)

let su2_to_matrix value =
  [| [| value.m00; value.m01 |]; [| value.m10; value.m11 |] |]

let su2_mul left right =
  su2_of_matrix ~tolerance:1e-9 (matrix_mul (su2_to_matrix left) (su2_to_matrix right))

let su2_conj_transpose value =
  su2_of_matrix ~tolerance:1e-9 (matrix_conj_transpose (su2_to_matrix value))

(* Normalize a 2x2 unitary to SU(2) by dividing out a square root of its
   determinant. *)
let su2_of_unitary ?(tolerance = 1e-7) matrix =
  let rows, cols = require_rectangular "su2_of_unitary" matrix in
  if rows <> 2 || cols <> 2 then
    invalid_unitary (Printf.sprintf "single-qubit matrix must be 2x2, got %dx%d" rows cols);
  require_finite_matrix "single-qubit matrix" matrix;
  let m00 = matrix.(0).(0) and m01 = matrix.(0).(1)
  and m10 = matrix.(1).(0) and m11 = matrix.(1).(1) in
  let determinant = complex_sub (complex_mul m00 m11) (complex_mul m01 m10) in
  let magnitude = complex_abs determinant in
  if Float.abs (magnitude -. 1.0) > 1e-8 then
    invalid_unitary
      (Printf.sprintf "single-qubit matrix is not unitary (|det|=%.3g)" magnitude);
  let root = complex_sqrt determinant in
  su2_make ~tolerance
    (complex_div m00 root) (complex_div m01 root)
    (complex_div m10 root) (complex_div m11 root)

let su2_rz angle =
  let half = angle /. 2.0 in
  su2_make ~tolerance:1e-9
    (complex_exp_i (-.half)) complex_zero complex_zero (complex_exp_i half)

let su2_ry angle =
  let half = angle /. 2.0 in
  let cosine = cos half and sine = sin half in
  su2_make ~tolerance:1e-9 (complex cosine 0.0) (complex (-.sine) 0.0)
    (complex sine 0.0) (complex cosine 0.0)

let su2_euler alpha beta gamma =
  su2_mul (su2_mul (su2_rz alpha) (su2_ry beta)) (su2_rz gamma)

let su2_to_euler (gate : su2) =
  let m = su2_to_matrix gate in
  let m00 = m.(0).(0) and m10 = m.(1).(0) in
  let r00 = Float.hypot m00.re m00.im and r10 = Float.hypot m10.re m10.im in
  let beta = 2.0 *. atan2 r10 r00 in
  let arg0 = atan2 m00.im m00.re and arg10 = atan2 m10.im m10.re in
  if r00 > 1e-12 && r10 > 1e-12 then
    (arg10 -. arg0, beta, -.arg10 -. arg0)
  else if r10 <= r00 then
    (-.2.0 *. arg0, 0.0, 0.0)
  else
    (2.0 *. arg10, Float.pi, 0.0)

let wrap_phase angle =
  let wrapped = mod_float (angle +. Float.pi) (2.0 *. Float.pi) in
  let wrapped = if wrapped < 0.0 then wrapped +. (2.0 *. Float.pi) else wrapped in
  wrapped -. Float.pi

type single_qubit =
  | U3 of {
      theta : float;
      phi : float;
      lambda : float;
    }
  | SU2 of su2

let require_finite_floats what values =
  List.iter
    (fun value ->
      if not (Float.is_finite value) then
        invalid_unitary (Printf.sprintf "%s must be finite" what))
    values

let make_u3 theta phi lambda =
  require_finite_floats "U3 angles" [ theta; phi; lambda ];
  U3 { theta; phi; lambda }

let single_qubit_of_su2 value = SU2 value

(* Gate-matrix convention for U3(theta, phi, lambda):
   [[cos(t/2), -exp(i lambda) sin(t/2)],
    [exp(i phi) sin(t/2), exp(i(phi+lambda)) cos(t/2)]]. *)
let single_qubit_matrix = function
  | U3 { theta; phi; lambda } ->
      require_finite_floats "U3 angles" [ theta; phi; lambda ];
      let cosine = cos (theta /. 2.0) in
      let sine = sin (theta /. 2.0) in
      [|
        [| complex cosine 0.0;
           complex_mul (complex_scale (-1.0) (complex_exp_i lambda)) (complex sine 0.0) |];
        [| complex_mul (complex_exp_i phi) (complex sine 0.0);
           complex_mul (complex_exp_i (phi +. lambda)) (complex cosine 0.0) |];
      |]
  | SU2 value -> su2_to_matrix value

let su2_of_unchecked m00 m01 m10 m11 =
  su2_make ~tolerance:1e-9 m00 m01 m10 m11

let single_qubit_x = make_u3 Float.pi 0.0 Float.pi
let single_qubit_y = make_u3 Float.pi (Float.pi /. 2.0) (Float.pi /. 2.0)
let single_qubit_z = make_u3 0.0 0.0 Float.pi
let single_qubit_h = make_u3 (Float.pi /. 2.0) 0.0 Float.pi
let single_qubit_s = make_u3 0.0 0.0 (Float.pi /. 2.0)
let single_qubit_t = make_u3 0.0 0.0 (Float.pi /. 4.0)

let single_qubit_rx angle =
  require_finite_floats "RX angle" [ angle ];
  let cosine = cos (angle /. 2.0) in
  let sine = sin (angle /. 2.0) in
  SU2
    (su2_of_unchecked (complex cosine 0.0) (complex 0.0 (-.sine)) (complex 0.0 (-.sine))
       (complex cosine 0.0))

let single_qubit_ry angle =
  require_finite_floats "RY angle" [ angle ];
  let cosine = cos (angle /. 2.0) in
  let sine = sin (angle /. 2.0) in
  SU2
    (su2_of_unchecked (complex cosine 0.0) (complex (-.sine) 0.0) (complex sine 0.0)
       (complex cosine 0.0))

let single_qubit_rz angle =
  require_finite_floats "RZ angle" [ angle ];
  SU2
    (su2_of_unchecked (complex_exp_i (-.angle /. 2.0)) complex_zero complex_zero
       (complex_exp_i (angle /. 2.0)))

(* ---------- Two-qubit KAK/Weyl values ---------- *)

type global_phase = Phase_one | Phase_i

type weyl = { a : float; b : float; c : float }

type kak = {
  phase : global_phase;
  k1 : su2;
  k2 : su2;
  weyl : weyl;
  k3 : su2;
  k4 : su2;
}

type two_qubit =
  | Weil of weyl
  | Kak of kak
  | Matrix4 of matrix

let make_weyl a b c =
  require_finite_floats "Weyl coordinates" [ a; b; c ];
  { a; b; c }

let make_kak ?(phase = Phase_one) ~k1 ~k2 ~weyl ~k3 ~k4 () =
  ignore (make_weyl weyl.a weyl.b weyl.c);
  { phase; k1; k2; weyl; k3; k4 }

(* Validate a literal 4x4 two-qubit unitary (square, finite, unitary within
   tolerance) and return a copy. *)
let su4_of_matrix ?(tolerance = 1e-12) matrix =
  check_tolerance "su4_of_matrix" tolerance;
  let rows, cols = require_rectangular "su4_of_matrix" matrix in
  if rows <> 4 || cols <> 4 then
    invalid_unitary (Printf.sprintf "SU(4) matrix must be 4x4, got %dx%d" rows cols);
  require_finite_matrix "SU(4)" matrix;
  let product = matrix_mul (matrix_conj_transpose matrix) matrix in
  if not (matrix_equal ~tolerance product (matrix_identity 4)) then
    invalid_unitary (Printf.sprintf "matrix is not unitary within tolerance %.3g" tolerance);
  Array.map Array.copy matrix

let make_two_qubit_matrix ?(tolerance = 1e-12) matrix =
  Matrix4 (su4_of_matrix ~tolerance matrix)

let scale_by_global_phase = function
  | Phase_one -> complex_one
  | Phase_i -> complex_i

(* Weyl canonical operator exp(i (a XX + b YY + c ZZ)) on two qubits. *)
let weyl_matrix weyl =
  ignore (make_weyl weyl.a weyl.b weyl.c);
  let xx = matrix_kron pauli_x pauli_x in
  let yy = matrix_kron pauli_y pauli_y in
  let zz = matrix_kron pauli_z pauli_z in
  let combination =
    Array.init 4 (fun row ->
        Array.init 4 (fun column ->
            let x_term = complex_scale weyl.a xx.(row).(column) in
            let y_term = complex_scale weyl.b yy.(row).(column) in
            let z_term = complex_scale weyl.c zz.(row).(column) in
            complex_add x_term (complex_add y_term z_term)))
  in
  matrix_exp (matrix_scale complex_i combination)

(* Reconstruct U = phase * (K1 kron K2) * Weyl(a,b,c) * (K3 kron K4). *)
let kak_matrix kak =
  let left = matrix_kron (su2_to_matrix kak.k1) (su2_to_matrix kak.k2) in
  let core = weyl_matrix kak.weyl in
  let right = matrix_kron (su2_to_matrix kak.k3) (su2_to_matrix kak.k4) in
  let result = matrix_mul left (matrix_mul core right) in
  matrix_scale (scale_by_global_phase kak.phase) result

let two_qubit_matrix = function
  | Weil weyl -> weyl_matrix weyl
  | Kak kak -> kak_matrix kak
  | Matrix4 matrix -> su4_of_matrix matrix

(* ---------- Small real matrices ---------- *)

type real_matrix = float array array

let real_identity n =
  Array.init n (fun row -> Array.init n (fun col -> if row = col then 1.0 else 0.0))

let real_dims matrix =
  let rows = Array.length matrix in
  let cols = if rows = 0 then 0 else Array.length matrix.(0) in
  (rows, cols)

let real_transpose (m : real_matrix) =
  let rows, cols = real_dims m in
  Array.init cols (fun row -> Array.init rows (fun col -> m.(col).(row)))

let real_scale_matrix (m : real_matrix) factor = Array.map (Array.map (( *. ) factor)) m

let real_mul (a : real_matrix) (b : real_matrix) =
  let a_rows, a_cols = real_dims a in
  let b_rows, b_cols = real_dims b in
  if a_cols <> b_rows then
    invalid_arg
      (Printf.sprintf "real_mul: incompatible dimensions (%dx%d times %dx%d)" a_rows
         a_cols b_rows b_cols);
  Array.init a_rows (fun row ->
      Array.init b_cols (fun col ->
          let sum = ref 0.0 in
          for k = 0 to a_cols - 1 do
            sum := !sum +. (a.(row).(k) *. b.(k).(col))
          done;
          !sum))

let real_det4 (m : real_matrix) =
  let rec det size rows cols =
    if size = 1 then m.(rows.(0)).(cols.(0))
    else
      let total = ref 0.0 in
      for column = 0 to size - 1 do
        let minor_rows = Array.make (size - 1) 0 in
        let minor_cols = Array.make (size - 1) 0 in
        let ri = ref 0 in
        for r = 1 to size - 1 do
          minor_rows.(!ri) <- rows.(r);
          incr ri
        done;
        let cj = ref 0 in
        for col = 0 to size - 1 do
          if col <> column then begin
            minor_cols.(!cj) <- cols.(col);
            incr cj
          end
        done;
        let entry = m.(rows.(0)).(cols.(column)) in
        let cofactor = entry *. det (size - 1) minor_rows minor_cols in
        total := !total +. (if column mod 2 = 0 then cofactor else -.cofactor)
      done;
      !total
  in
  det 4 [| 0; 1; 2; 3 |] [| 0; 1; 2; 3 |]

let complex_of_real_matrix (m : real_matrix) =
  Array.map (Array.map (fun value -> complex value 0.0)) m

(* Cyclic Jacobi eigensolver for a real symmetric matrix: returns eigenvalues
   and the orthogonal matrix of eigenvectors as columns. *)
let jacobi_symmetric (input : real_matrix) : float array * real_matrix =
  let n = Array.length input in
  let a = Array.map Array.copy input in
  let v = real_identity n in
  let max_sweeps = 60 in
  let sweeps = ref 0 in
  let finished = ref false in
  while (not !finished) && !sweeps < max_sweeps do
    let max_off = ref 0.0 in
    for p = 0 to n - 1 do
      for q = p + 1 to n - 1 do
        max_off := Float.max !max_off (abs_float a.(p).(q))
      done
    done;
    if !max_off < 1e-15 then finished := true
    else begin
      incr sweeps;
      for p = 0 to n - 1 do
        for q = p + 1 to n - 1 do
          let apq = a.(p).(q) in
          if abs_float apq > 1e-18 then begin
            let app = a.(p).(p) in
            let aqq = a.(q).(q) in
            let tau = (aqq -. app) /. (2.0 *. apq) in
            let t =
              if tau >= 0.0 then
                1.0 /. (tau +. sqrt (1.0 +. (tau *. tau)))
              else -1.0 /. (-.tau +. sqrt (1.0 +. (tau *. tau)))
            in
            let c = 1.0 /. sqrt (1.0 +. (t *. t)) in
            let s = t *. c in
            for k = 0 to n - 1 do
              if k <> p && k <> q then begin
                let akp = a.(k).(p) in
                let akq = a.(k).(q) in
                let new_kp = (c *. akp) -. (s *. akq) in
                let new_kq = (s *. akp) +. (c *. akq) in
                a.(k).(p) <- new_kp;
                a.(p).(k) <- new_kp;
                a.(k).(q) <- new_kq;
                a.(q).(k) <- new_kq
              end
            done;
            a.(p).(p) <- app -. (t *. apq);
            a.(q).(q) <- aqq +. (t *. apq);
            a.(p).(q) <- 0.0;
            a.(q).(p) <- 0.0;
            for k = 0 to n - 1 do
              let vkp = v.(k).(p) in
              let vkq = v.(k).(q) in
              v.(k).(p) <- (c *. vkp) -. (s *. vkq);
              v.(k).(q) <- (s *. vkp) +. (c *. vkq)
            done
          end
        done
      done
    end
  done;
  let diagonal = Array.init n (fun i -> a.(i).(i)) in
  (diagonal, v)
