(** Shared IR v1 emission helpers for the instruction-set lowerings.

    The builder is imperative: each [add_op] returns the operation's slot
    index so later operations can refer back to it.  All helpers emit only
    existing IR v1 operations; no lowering-specific numeric convention lives
    here. *)

type builder

val make_builder : unit -> builder
val add_op : builder -> Ir.op -> int
val append_program : builder -> Ir.program -> unit
val count : builder -> int
val program_of_builder : builder -> Ir.program

val scale_op : builder -> int -> Ir.scalar -> int
val real_scale : builder -> int -> float -> int
val matmul : builder -> int list -> int
val add_many : builder -> int list -> int

val literal_matrix : builder -> Ir.matrix -> int
val identity_matrix : dim:int -> Ir.matrix
val projector_matrix : dim:int -> level:int -> Ir.matrix
val e0_vector : dim:int -> Ir.vector
val apply_e0 : builder -> operator:int -> dim:int -> int

val real_samples : float array -> Ir.scalar list
val scalar_samples : Ir.scalar array -> Ir.scalar list

val store_result : builder -> label:string -> operand:int -> int
val expectation : builder -> state:int -> operator:int -> int

val store_expectation :
  builder -> state:int -> operator:int -> label:string -> int
(** Emit [Expectation] followed by [StoreResult] and return the store index. *)

val evolve_op :
  ?static_hamiltonian:Ir.matrix ->
  ?static_hamiltonian_operand:int ->
  ?drive_operators:Ir.matrix list ->
  ?drive_operands:int list ->
  ?collapse_operators:Ir.matrix list ->
  ?collapse_operands:int list ->
  drive_samples:Ir.scalar list list ->
  time_points:float array ->
  ?initial_state:Ir.vector ->
  ?initial_state_operand:int ->
  unit ->
  Ir.op
(** Build an [Ir.Evolve] operation, defaulting absent operands and collapse
    channels to empty. *)

val channel_label : qubit:string -> string -> string
val measurement_label : qubit:string -> bit:int -> string
val measurement_outcome_label : qubits:string list -> bits:string -> string

val bitstring_of_int : width:int -> int -> string
(** Most-significant-bit-first bit string of [width] bits for an outcome
    index. *)
