(* Hash-consing / program fusion: concatenate several IR programs while
   remapping every operand to the fused slot array.  Identical non-store
   operations may share one slot (CSE), and results are namespaced by program
   prefix so labels from different programs never collide. *)

module OpTable = Hashtbl.Make (struct
  type t = Ir.op

  let equal (a : Ir.op) (b : Ir.op) = a = b
  let hash (op : Ir.op) = Hashtbl.hash op
end)

(* Canonicalise -0.0 to +0.0 so structurally equal IR operations hash alike. *)
let norm_float value =
  if not (Float.is_finite value) then invalid_arg "Fuse: IR scalars must be finite";
  if value = 0.0 then 0.0 else value

let norm_scalar ({ Ir.re; im } : Ir.scalar) : Ir.scalar =
  { re = norm_float re; im = norm_float im }

let norm_matrix matrix = Array.map (Array.map norm_scalar) matrix
let norm_vector vector = Array.map norm_scalar vector
let norm_operands remap operands = List.map (Array.get remap) operands

(* Copy one operation with every operand index translated through [remap] (the
   old-index -> fused-index table) and literals normalised. *)
let rewrite remap op =
  let operand index = Array.get remap index in
  match op with
  | Ir.Diagonalize { matrix } -> Ir.Diagonalize { matrix = norm_matrix matrix }
  | Ir.DiagonalizeOperand { matrix } -> Ir.DiagonalizeOperand { matrix = operand matrix }
  | Ir.LiteralMatrix { matrix } -> Ir.LiteralMatrix { matrix = norm_matrix matrix }
  | Ir.BuildOperator fields -> Ir.BuildOperator fields
  | Ir.Identity fields -> Ir.Identity fields
  | Ir.KroneckerProduct { operands } ->
      Ir.KroneckerProduct { operands = norm_operands remap operands }
  | Ir.Matmul { operands } -> Ir.Matmul { operands = norm_operands remap operands }
  | Ir.Scale { operand = index; factor } ->
      Ir.Scale { operand = operand index; factor = norm_scalar factor }
  | Ir.Add { operands } -> Ir.Add { operands = norm_operands remap operands }
  | Ir.Truncate fields -> Ir.Truncate { fields with operand = operand fields.operand }
  | Ir.Eigenvectors { spectrum } -> Ir.Eigenvectors { spectrum = operand spectrum }
  | Ir.Eigenvalues { spectrum } -> Ir.Eigenvalues { spectrum = operand spectrum }
  | Ir.Adjoint { operand = index } -> Ir.Adjoint { operand = operand index }
  | Ir.Band { operand = index; offset } -> Ir.Band { operand = operand index; offset }
  | Ir.ApplyMatrix { operator; vector } ->
      Ir.ApplyMatrix { operator = operand operator; vector = norm_vector vector }
  | Ir.Evolve fields ->
      Ir.Evolve
        {
          static_hamiltonian = Option.map norm_matrix fields.static_hamiltonian;
          static_hamiltonian_operand = Option.map operand fields.static_hamiltonian_operand;
          drive_operators = List.map norm_matrix fields.drive_operators;
          drive_operands = List.map operand fields.drive_operands;
          drive_samples = List.map (List.map norm_scalar) fields.drive_samples;
          time_points = Array.map norm_float fields.time_points;
          initial_state = Option.map norm_vector fields.initial_state;
          initial_state_operand = Option.map operand fields.initial_state_operand;
          collapse_operators = List.map norm_matrix fields.collapse_operators;
          collapse_operands = List.map operand fields.collapse_operands;
        }
  | Ir.AnalyzeSpectrum { spectrum } -> Ir.AnalyzeSpectrum { spectrum = operand spectrum }
  | Ir.CouplingMetrics fields ->
      Ir.CouplingMetrics
        {
          fields with
          spectrum = operand fields.spectrum;
          hamiltonian = operand fields.hamiltonian;
        }
  | Ir.Expectation { state; operator } ->
      Ir.Expectation { state = operand state; operator = operand operator }
  | Ir.GateFidelity fields ->
      Ir.GateFidelity
        {
          static_hamiltonian_operand = operand fields.static_hamiltonian_operand;
          drive_operand = operand fields.drive_operand;
          drive_samples = List.map norm_scalar fields.drive_samples;
          time_points = Array.map norm_float fields.time_points;
          basis = Array.map norm_vector fields.basis;
          basis_operands = List.map operand fields.basis_operands;
          target_unitary = norm_matrix fields.target_unitary;
          phase_shift_rad = norm_float fields.phase_shift_rad;
        }
  | Ir.StoreResult { label; operand = index } ->
      Ir.StoreResult { label; operand = operand index }

(* Emit each program's operations in order; [StoreResult] is never CSE'd and
   gets the "<prefix>/<label>" name.  The result is validated so bad operand
   references fail at compile time rather than in the engine. *)
let fuse_programs ?(cse = true) named_programs =
  let table = OpTable.create 256 in
  let rev_ops = ref [] in
  let count = ref 0 in
  let emit op =
    let index = !count in
    incr count;
    rev_ops := op :: !rev_ops;
    index
  in
  List.iter
    (fun (prefix, program) ->
      let ops = program.Ir.ops in
      let remap = Array.make (List.length ops) 0 in
      List.iteri
        (fun old_index op ->
          let rewritten = rewrite remap op in
          match rewritten with
          | Ir.StoreResult { label; operand } ->
              let new_index =
                emit (Ir.StoreResult { label = prefix ^ "/" ^ label; operand })
              in
              remap.(old_index) <- new_index
          | _ when cse -> (
              match OpTable.find_opt table rewritten with
              | Some existing -> remap.(old_index) <- existing
              | None ->
                  let new_index = emit rewritten in
                  OpTable.replace table rewritten new_index;
                  remap.(old_index) <- new_index)
          | _ -> remap.(old_index) <- emit rewritten)
        ops)
    named_programs;
  Ir.validate_program { Ir.ops = List.rev !rev_ops }
