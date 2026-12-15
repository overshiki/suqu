(** Fusion and common subexpression elimination over pure IR v1 programs.
    See [docs/parallel-compilation.md] §6.3. *)

(** [fuse_programs ?cse named_programs] merges independent programs into one
    IR v1 program. Each input program's [StoreResult] labels are prefixed with
    [prefix ^ "/"]. Pure operations with identical normalized fields and
    canonical operands are emitted once and shared. With [~cse:false], no
    operations are deduplicated (used for parity testing).

    Raises [Invalid_argument] on non-finite scalars or invalid operand indices. *)
val fuse_programs : ?cse:bool -> (string * Ir.program) list -> Ir.program
