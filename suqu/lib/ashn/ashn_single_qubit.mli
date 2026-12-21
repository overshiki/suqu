(** AshN physical single-qubit compilation pass.

    This module lowers arbitrary abstract single-qubit unitaries
    ([Abstract.SU2] / [Abstract.U3]) to four physical [Ashn.PiHalf] pulses
    using the PMW-4 phase-modulated scheme, merges adjacent abstract
    single-qubit operations on the same qubit, and lowers abstract
    [Measure]/[Barrier]/[Idle] to the AshN-owned physical operations so that a
    hybrid AshN program becomes fully physical with no abstract operations
    remaining.

    Physical single-pulse convention: a pulse [gate] with drive phase [phi]
    implements [exp(-i theta/2 (cos phi X + sin phi Y))], where [theta = pi/2]
    for [Ashn.PiHalf] and [theta = pi] for [Ashn.Pi].  The phase is absolute
    in the drive frame; no virtual-Z state is carried across an [Ashn.B] gate.
    All phase rotations in single-qubit factors are therefore emitted as
    physical PMW-4 pulse phases before/after B gates rather than as virtual-Z
    metadata. *)

type pulse = {
  gate : Ashn.single_qubit_gate;
  phase_rad : float;
}

val pulse_matrix : Ashn.single_qubit_gate -> float -> Compilation.matrix
(** Matrix of one physical AshN single-qubit pulse in the convention above.

    The pulse angle is [pi/2] for [Ashn.PiHalf] and [pi] for [Ashn.Pi]. *)

val pmw4_phases : Compilation.matrix -> float array
(** Return the four phases of PMW-4 [PiHalf] pulses whose chronological
    product equals the given 2x2 unitary up to global phase.  The four phases
    are wrapped into [(-pi, pi]].  Raises [Compilation.Invalid_unitary] when
    the matrix is not a finite unitary or the decomposition cannot be
    validated. *)

val synthesize_single_qubit :
  Compilation.single_qubit -> pulse list
(** Decompose an abstract single-qubit gate to four [Ashn.PiHalf] pulses. *)

val synthesize_program : Compilation.program -> Compilation.pass_result
(** Pass implementation: merge adjacent single-qubit gates on each qubit,
    emit physical PMW-4 pulses, lower abstract Measure/Barrier/Idle to AshN
    physical operations, and require that no abstract or foreign operation
    remains.  Raises [Compilation.Invalid_operation] if an abstract two-qubit
    gate is left unlowered, and [Compilation.Incomplete_compilation] if any
    abstract operation survives. *)

val pass : Compilation.pass
(** Compilation pass named ["ashn-single-qubit"] targeting ["ashn"]. *)
