(** AshN two-qubit B-gate synthesis pass.

    Every abstract two-qubit operation is lowered to a hybrid sequence of
    exactly two physical [Ashn.B] operations separated and surrounded by
    abstract single-qubit [Abstract.SU2] gates.  The single-qubit gates remain
    abstract for the subsequent AshN single-qubit pass; this pass never leaves
    an abstract two-qubit gate unresolved.

    The B matrix is the canonical AshN point
    [U_W(pi/4, pi/8, 0) = exp(i(pi/4 XX + pi/8 YY))].  The decomposition is
    computed in the KAK/Weyl canonical form:
    [U = (K1 (x) K2) U_W(a,b,c) (K3 (x) K4)] up to global phase, then a
    calibrated local rotation [V = V1 (x) V2] is solved so that
    [B V B] is locally equivalent to [U_W(a,b,c)] and the surrounding
    single-qubit factors are absorbed into explicit [Abstract.SU2] gates. *)

open Compilation
open Linalg

(** Ideal physical B matrix used by synthesis:
    [exp(i (pi/4 XX + pi/8 YY))]. *)
val b_matrix : matrix

(** Paper Table 1 named two-qubit gates. *)
type named_gate = {
  name : string;
  aliases : string list;
  weyl : weyl;
  matrix : matrix;
  two_qubit : two_qubit;
}

val paper_named_gate_names : string list
(** Canonical names in paper Table 1 order. *)

val named_gates : named_gate list
val find_named_gate : string -> named_gate option
(** Case/punctuation-insensitive lookup over canonical names and aliases. *)

val named_gate_matrix : string -> matrix option
val named_weyl : string -> weyl option
val named_two_qubit : string -> two_qubit option
val synthesize_named :
  left:string -> right:string -> string -> located_operation list
(** [synthesize_named ~left ~right name] lowers the paper named gate on the
    ordered pair [(left, right)].  Raises [Frontend.Input_error] for an
    unknown name. *)

val synthesize_two_qubit :
  ?location:location ->
  left:string ->
  right:string ->
  two_qubit ->
  located_operation list
(** Lower one abstract two-qubit gate to [Abstract.SU2] + [Ashn.B] +
    [Abstract.SU2] + [Ashn.B] + [Abstract.SU2] operations.  Raises
    [Frontend.Input_error] / [Invalid_unitary] on invalid matrices. *)

val pass : pass
(** Compilation pass tagged target ["ashn"].  It rewrites every
    [Abstract.Two_qubit] operation and preserves abstract single-qubit,
    measurement, barrier, idle and existing physical operations. *)
