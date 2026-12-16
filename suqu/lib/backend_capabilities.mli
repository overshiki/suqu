(** Backend capability descriptors used by the compiler to legalize and chunk
    fused parallel programs. See [docs/parallel-compilation.md] §5. *)

type precision = Fp64

type t = {
  target_name : string;
  ir_version : int;
  supported_ops : string list;
  precision : precision;
  max_ket_dim : int;
  max_lindblad_dim : int;
  max_drives : int;
  max_collapse_ops : int;
  eig_gpu_min_dim : int;
  max_batch_cases : int;
  device_memory_budget_bytes : int;
  sm_count : int option;
}

val all_ops : string list
val cpu_default : t
val cuda_default : t

(** [with_json base json] overlays fields present in [json] on [base]. Unknown
    fields are ignored; invalid types or non-positive limits raise
    [Invalid_argument]. *)
val with_json : t -> Yojson.Safe.t -> t

val of_file : t -> string -> t

(** [for_target "cpu"] is [cpu_default] and [for_target "cuda"] is
    [cuda_default]; any other target raises [Invalid_argument]. *)
val for_target : string -> t

(** [supports t op] reports whether [op] is listed in [t.supported_ops]. *)
val supports : t -> string -> bool
