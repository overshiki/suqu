(** Exact complex and real linear algebra shared by compiler targets.

    This module owns the numeric value types ([complex], [matrix], [su2],
    [single_qubit], [two_qubit]) and the small exact operations used to
    validate and synthesize gates.  [Compilation] re-exports this API so
    existing callers keep working; new code should prefer [Linalg]. *)

exception Invalid_unitary of string

(** {2 Complex scalars} *)

type complex = {
  re : float;
  im : float;
}

val complex : float -> float -> complex
val complex_zero : complex
val complex_one : complex
val complex_i : complex
val complex_add : complex -> complex -> complex
val complex_sub : complex -> complex -> complex
val complex_mul : complex -> complex -> complex
val complex_scale : float -> complex -> complex
val complex_conj : complex -> complex
val complex_abs : complex -> float
val complex_abs2 : complex -> float
val complex_div : complex -> complex -> complex
(** Raises [Invalid_argument] on a zero denominator. *)

val complex_sqrt : complex -> complex
val complex_exp_i : float -> complex
val complex_finite : complex -> bool

(** {2 Complex matrices} *)

type matrix = complex array array

val matrix_of_rows : complex list list -> matrix
val matrix_rows : matrix -> int
val matrix_cols : matrix -> int
val require_rectangular : string -> matrix -> int * int
val matrix_identity : int -> matrix
val matrix_zero : int -> int -> matrix
val matrix_add : matrix -> matrix -> matrix
val matrix_sub : matrix -> matrix -> matrix
val matrix_neg : matrix -> matrix
val matrix_scale : complex -> matrix -> matrix
val matrix_mul : matrix -> matrix -> matrix
val matrix_kron : matrix -> matrix -> matrix
val matrix_conj_transpose : matrix -> matrix
val matrix_transpose : matrix -> matrix
val matrix_trace : matrix -> complex
val matrix_equal : ?tolerance:float -> matrix -> matrix -> bool

(** Compare unitaries after removing the global phase inferred from the
    largest-magnitude entry. *)
val matrix_equal_up_to_global_phase : ?tolerance:float -> matrix -> matrix -> bool

val matrix_max_abs : matrix -> float
val matrix_exp : matrix -> matrix
val matrix_determinant : matrix -> complex
val require_finite_matrix : string -> matrix -> unit

val pauli_i : matrix
val pauli_x : matrix
val pauli_y : matrix
val pauli_z : matrix
val hadamard : matrix
val phase_s : matrix

(** [exp_i_pauli pauli theta] is [cos theta I + i sin theta pauli]. *)
val exp_i_pauli : matrix -> float -> matrix

(** {2 SU(2) and single-qubit gates} *)

type su2 = {
  m00 : complex;
  m01 : complex;
  m10 : complex;
  m11 : complex;
}

val su2_make : ?tolerance:float -> complex -> complex -> complex -> complex -> su2
val su2_of_matrix : ?tolerance:float -> matrix -> su2
val su2_to_matrix : su2 -> matrix
val su2_mul : su2 -> su2 -> su2
val su2_conj_transpose : su2 -> su2

(** Normalize a 2x2 unitary by dividing out a square root of its determinant.
    Raises [Invalid_unitary] for non-finite or non-unitary input. *)
val su2_of_unitary : ?tolerance:float -> matrix -> su2

(** Euler parameterization [Rz alpha * Ry beta * Rz gamma]. *)
val su2_rz : float -> su2
val su2_ry : float -> su2
val su2_euler : float -> float -> float -> su2
val su2_to_euler : su2 -> float * float * float

(** Wrap an angle into [(-pi, pi]]. *)
val wrap_phase : float -> float

type single_qubit =
  | U3 of {
      theta : float;
      phi : float;
      lambda : float;
    }
  | SU2 of su2

val make_u3 : float -> float -> float -> single_qubit
val single_qubit_of_su2 : su2 -> single_qubit
val single_qubit_matrix : single_qubit -> matrix
val single_qubit_x : single_qubit
val single_qubit_y : single_qubit
val single_qubit_z : single_qubit
val single_qubit_h : single_qubit
val single_qubit_s : single_qubit
val single_qubit_t : single_qubit
val single_qubit_rx : float -> single_qubit
val single_qubit_ry : float -> single_qubit
val single_qubit_rz : float -> single_qubit

(** {2 Two-qubit KAK/Weyl values} *)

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

val make_weyl : float -> float -> float -> weyl
val make_kak : ?phase:global_phase -> k1:su2 -> k2:su2 -> weyl:weyl -> k3:su2 -> k4:su2 -> unit -> kak
val su4_of_matrix : ?tolerance:float -> matrix -> matrix
val make_two_qubit_matrix : ?tolerance:float -> matrix -> two_qubit
val scale_by_global_phase : global_phase -> complex
val weyl_matrix : weyl -> matrix
val kak_matrix : kak -> matrix
val two_qubit_matrix : two_qubit -> matrix

(** {2 Small real matrices} *)

type real_matrix = float array array

val real_identity : int -> real_matrix
(* Transpose a (possibly rectangular) real matrix. *)
val real_transpose : real_matrix -> real_matrix
val real_scale_matrix : real_matrix -> float -> real_matrix
(* Matrix product of compatible (possibly rectangular) real matrices. *)
val real_mul : real_matrix -> real_matrix -> real_matrix
val real_det4 : real_matrix -> float
val complex_of_real_matrix : real_matrix -> matrix

(** Cyclic Jacobi eigensolver for a real symmetric matrix: returns the
    eigenvalues and the orthogonal eigenvector matrix with columns as vectors. *)
val jacobi_symmetric : real_matrix -> float array * real_matrix
