(** Exact pure-OCaml KAK / Weyl canonicalization for two-qubit unitaries.

    Conventions:
    - The magic basis is the standard Bell basis
      [M = 1/sqrt 2 * [[1, i, 0, 0], [0, 0, i, 1], [0, 0, i, -1], [1, -i, 0, 0]]]
      (row-major), in which every [SU(2) x SU(2)] local operation is a real
      orthogonal matrix and every Weyl core is diagonal.
    - The canonical Weyl core is
      [U_W(a,b,c) = exp(i (a XX + b YY + c ZZ))], with subsystem order
      leftmost qubit first.
    - The Weyl chamber is [pi/4 >= a >= b >= |c|], [b >= 0]; [c] may be
      negative.  Boundary ties prefer positive [c] and values are clamped to
      zero/pi/4 within [tolerance].
    - A decomposition has the form
      [lambda (K1 (x) K2) U_W(a,b,c) (K3 (x) K4)]
      with [K1..K4 in SU(2)] and [lambda in {1, i}].  Global sign is absorbed
      into a local SU(2) factor, so [lambda] needs only [Phase_one] or
      [Phase_i].
    - For an [SU(4)] input, reconstruction is exact up to numerical tolerance
      (the global phase is tracked in [phase]).  For a general unitary input
      (for example SWAP, CZ or CNOT, whose determinants are -1) the result
      reconstructs the unitary up to a global phase, because a product of
      [SU(2)] local factors and [U_W] always has determinant one. *)

val magic_basis : Compilation.matrix
(** The fixed 4x4 magic basis used by the decomposition. *)

val weyl_chamber : Compilation.weyl -> bool
(** [weyl_chamber w] tests the canonical chamber with default tolerance. *)

val in_weyl_chamber : ?tolerance:float -> Compilation.weyl -> bool
(** Tolerance-aware chamber test. *)

val cancel_global_phase : Compilation.matrix -> Compilation.matrix
(** Multiply a unitary by a fourth-root phase to make its determinant one.
    Raises [Compilation.Invalid_unitary] if the input is not a valid 4x4
    unitary. *)

val decompose : ?tolerance:float -> Compilation.matrix -> Compilation.kak
(** [decompose u] validates a 4x4 unitary and returns its canonical KAK
    decomposition with Weyl coordinates inside the chamber.  Reconstruction
    equals [u] up to a global phase (exact for [SU(4)] up to numerical
    tolerance). *)

val local_factors_of_magic : Compilation.matrix -> Compilation.su2 * Compilation.su2
(** Factor a real orthogonal 4x4 matrix expressed in the magic basis into
    [(K1, K2)] with [K1 (x) K2] equal to the corresponding physical local
    unitary (up to a global phase). *)

val canonical_weyl : ?tolerance:float -> Compilation.weyl -> Compilation.weyl
(** Map arbitrary Weyl coordinates to the canonical chamber representative
    for their local-equivalence class. *)

val canonicalize : ?tolerance:float -> Compilation.two_qubit -> Compilation.kak
(** Canonical KAK decomposition of [Weil], [Kak] or [Matrix4] payloads. *)

val reconstruct : Compilation.kak -> Compilation.matrix
(** Reconstruct the unitary represented by a KAK decomposition; this is
    [Compilation.kak_matrix]. *)

type named_gate = {
  name : string;
  matrix : Compilation.matrix;
  weyl : Compilation.weyl;
}

val named_gate_names : string list
val named_gates : named_gate list
val find_named_gate : string -> named_gate option
val named_gate_matrix : string -> Compilation.matrix option
val named_weyl : string -> Compilation.weyl option
val named_two_qubit : string -> Compilation.two_qubit option
val named_kak : string -> Compilation.kak option
