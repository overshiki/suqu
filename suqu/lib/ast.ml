(** Abstract syntax for superconducting qubit circuit specifications. *)

type structure = Single | Floating

type maxwell_matrices = {
  capac : float array array;
  induc : float array array;
}

type element_matrices = {
  capacitance : float array array;
  inductance : float array array;
  resistance : float array array;
  flux : float array array;
}

type circuit_spec = {
  structure_index : int list;
  capacitance : float array array;
  inductance : float array array;
  resistance : float array array;
  flux : float array array;
  trunc_ener_level : int list;
  junc_ratio : float array array;
}
