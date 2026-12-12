(** Uncached parameterized circuit rebuilds.

    Patches are transactional: invalid updates leave the workflow unchanged.
    Rebuild and snapshot results contain independent matrix copies, so callers
    cannot mutate the workflow or alter previously returned snapshots. *)

type patch = {
  capac : float array array option;
  induc : float array array option;
  resis : float array array option;
  flux : Circuit.transformed_input option;
  junc_ratio : Circuit.transformed_input option;
  charges : float array option;
}

type snapshot = {
  spec : Ast.circuit_spec;
  charges : float array;
  maxwell : Ast.maxwell_matrices;
  ec : float array array;
  el : float array array;
  ej0 : float array array;
  ej : float array array;
  hamiltonian : Hamiltonian.result;
}

type t

val empty_patch : patch
val make : ?charges:float array -> Ast.circuit_spec -> t
val rebuild : t -> patch -> snapshot
val rebuild_flux : t -> Circuit.transformed_input -> snapshot
val snapshot : t -> snapshot
val current_spec : t -> Ast.circuit_spec
val rebuild_count : t -> int
val rebuild_program : ?coupling:bool -> snapshot -> Ir.program
val spectrum_program : ?spectrum:bool -> t -> Ir.program
