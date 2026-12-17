(** Shared JSON frontend parsers and single-point program builders used by
    [suquc] and the parallel grid compiler. *)

exception Input_error of string

val input_error : ('a, unit, string, 'b) format4 -> 'a

val parse_circuit_spec : Yojson.Safe.t -> Ast.circuit_spec
val parse_parameter_patch : Yojson.Safe.t -> Parameterized.patch
val parse_sweep : Yojson.Safe.t -> Circuit.transformed_input list
val validate_circuit_spec : Ast.circuit_spec -> unit

val compile_ec : Ast.circuit_spec -> Ir.program
val compile_ec_matrix : float array array -> Ir.program
val compile_static_demo : Ast.circuit_spec -> Ir.program
val compile_hamiltonian :
  ?charge_offsets:float array ->
  ?spectrum:bool ->
  ?coupling:bool ->
  Ast.circuit_spec ->
  Ir.program

(** [compile_hamiltonian_model] validates mode/spectrum requirements for
    [structure] and builds from an already-patched [Hamiltonian.t] model. *)
val compile_hamiltonian_model :
  structure:int list ->
  ?spectrum:bool ->
  ?coupling:bool ->
  Hamiltonian.t ->
  Ir.program

type drive_spec = {
  time_points : float array;
  drive_samples : Ir.scalar array;
  carrier_ghz : float;
  phase : float;
  frame : string;
}

val parse_drive_json : Yojson.Safe.t -> drive_spec
val compile_drive_json : Ast.circuit_spec -> Yojson.Safe.t -> Ir.program
val compile_drive_model : Hamiltonian.t -> Yojson.Safe.t -> Ir.program
val compile_gate_json : Ast.circuit_spec -> Yojson.Safe.t -> Ir.program
val compile_gate_model : Hamiltonian.t -> Yojson.Safe.t -> Ir.program
