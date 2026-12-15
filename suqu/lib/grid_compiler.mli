(** Multi-device / parameter-grid expansion, capability-aware chunking, and
    CSE fusion for [suquc --grid]. See [docs/parallel-compilation.md] §6. *)

type output = {
  ir_json : Yojson.Safe.t;        (* single IR v1 program or {"version":1,"programs":[...]} *)
  manifest_json : Yojson.Safe.t;  (* structured branch/result manifest *)
  chunk_count : int;
  branch_count : int;
}

(** [compile ~base_dir ~capabilities ?strict ?cse json] expands a grid
    specification. Relative [circuit_path] entries are resolved against
    [base_dir] first, then the current working directory. With [~strict:true],
    branches exceeding target dimension limits or the device memory budget are
    rejected instead of left for CPU fallback. *)
val compile :
  base_dir:string ->
  capabilities:Backend_capabilities.t ->
  ?strict:bool ->
  ?cse:bool ->
  Yojson.Safe.t ->
  output
