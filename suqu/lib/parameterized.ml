(** Parameterized circuit rebuild workflow, deliberately without caching.

    A rebuild applies a validated patch to a copied circuit specification,
    recomputes Ec/El/Ej0/Ej, and constructs a fresh Hamiltonian IR program.
    Previously returned values are independent copies and are never reused as
    a spectrum or Hamiltonian cache. *)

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

type t = {
  mutable current : snapshot;
  charges : float array;
  rebuild_count : int ref;
}

(* A patch with no fields leaves the current specification unchanged. *)
let empty_patch =
  { capac = None; induc = None; resis = None; flux = None; junc_ratio = None; charges = None }

(* Deep copies are what make the "no caching" guarantee real: callers can
   mutate their JSON-derived arrays without changing workflow state, and
   snapshots returned to callers never alias internal snapshots. *)
let copy_matrix = Array.map Array.copy
let copy_spec (spec : Ast.circuit_spec) =
  {
    Ast.structure_index = spec.structure_index;
    capacitance = copy_matrix spec.capacitance;
    inductance = copy_matrix spec.inductance;
    resistance = copy_matrix spec.resistance;
    flux = copy_matrix spec.flux;
    trunc_ener_level = spec.trunc_ener_level;
    junc_ratio = copy_matrix spec.junc_ratio;
  }

(* Patches carry Circuit.transformed_input; materialise it back to the
   circuit_spec matrix form (scalar -> 1x1, vector -> single row). *)
let matrix_of_transformed = function
  | Circuit.Matrix matrix -> matrix
  | Circuit.Scalar value -> [| [| value |] |]
  | Circuit.Vector values -> [| Array.copy values |]

let apply_patch_to_spec (spec : Ast.circuit_spec) patch =
  {
    spec with
    Ast.capacitance = Option.value ~default:spec.capacitance patch.capac |> copy_matrix;
    inductance = Option.value ~default:spec.inductance patch.induc |> copy_matrix;
    resistance = Option.value ~default:spec.resistance patch.resis |> copy_matrix;
    flux = (match patch.flux with Some value -> matrix_of_transformed value | None -> copy_matrix spec.flux);
    junc_ratio =
      (match patch.junc_ratio with
       | Some value -> matrix_of_transformed value
       | None -> copy_matrix spec.junc_ratio);
  }

(* Rebuild-time validation, complementing front-end JSON validation for
   patches that originate from programmatic callers rather than JSON. *)
let validate_dimensions (spec : Ast.circuit_spec) =
  let node_count = List.fold_left ( + ) 0 spec.structure_index in
  let check name matrix =
    if Array.length matrix <> node_count ||
       Array.exists (fun row -> Array.length row <> node_count) matrix then
      invalid_arg (name ^ " must be a square matrix matching the circuit node count")
  in
  if spec.structure_index = [] then invalid_arg "structure_index must not be empty";
  List.iter (fun kind -> if kind <> 1 && kind <> 2 then
      invalid_arg "structure_index entries must be 1 or 2") spec.structure_index;
  if List.length spec.trunc_ener_level <> List.length spec.structure_index then
    invalid_arg "trunc_ener_level must have one entry per circuit mode";
  check "capacitance" spec.capacitance;
  check "inductance" spec.inductance;
  check "resistance" spec.resistance;
  let structure = Array.of_list spec.structure_index in
  let check_transformed name input =
    match input with
    | Circuit.Vector [||] | Circuit.Scalar _ -> ()
    | Circuit.Vector vector when Array.length vector = Array.length structure -> ()
    | Circuit.Matrix matrix -> check name matrix
    | _ -> invalid_arg (name ^ " must be scalar, empty, reduced vector, or full square matrix")
  in
  check_transformed "flux" (Circuit.transformed_input_of_spec ~structure spec.flux);
  check_transformed "junc_ratio" (Circuit.transformed_input_of_spec ~structure spec.junc_ratio)

(* Compute Ec/El/Ej0/Ej and materialise the flux-adjusted Ej into a full
   diagonal matrix so snapshots expose a uniform matrix interface. *)
let energy_matrices spec =
  let qubit = Qubit.make spec in
  let maxwell, ec, el, ej0 = Qubit.energy_matrices qubit in
  let ej =
    match Qubit.ej_from_spec qubit with
    | Circuit.Matrix matrix -> matrix
    | Circuit.Scalar value -> [| [| value |] |]
    | Circuit.Vector values ->
        Array.mapi
          (fun row value -> Array.init (Array.length values) (fun column ->
               if row = column then value else 0.0)) values
  in
  (maxwell, ec, el, ej0, ej)

(* Fresh snapshot = validation + copies + energy matrices + full Hamiltonian
   program.  Rejecting invalid input here (before replacing [workflow.current])
   is what keeps failed patches transactional. *)
let make_snapshot spec charges =
  validate_dimensions spec;
  let spec = copy_spec spec in
  let maxwell, ec, el, ej0, ej = energy_matrices spec in
  let model = Hamiltonian.of_circuit_spec ~charges spec in
  let hamiltonian = Hamiltonian.build ~store_intermediates:true model in
  { spec; charges = Array.copy charges; maxwell; ec; el; ej0; ej; hamiltonian }

(* Create a workflow; omitted charges default to zero for every mode. *)
let make ?(charges = [||]) spec =
  let charges =
    if Array.length charges = 0 then Array.make (List.length spec.Ast.structure_index) 0.0
    else Array.copy charges
  in
  if Array.length charges <> List.length spec.Ast.structure_index then
    invalid_arg "charges must have one entry per circuit mode";
  let current = make_snapshot spec charges in
  { current; charges; rebuild_count = ref 0 }

(* Public snapshot getter: copy every mutable array and matrix so callers
   cannot observe later rebuilds or corrupt workflow state. *)
let snapshot (workflow : t) =
  let current = workflow.current in
  {
    current with
    spec = copy_spec current.spec;
    charges = Array.copy current.charges;
    maxwell = {
      Ast.capac = copy_matrix current.maxwell.capac;
      induc = copy_matrix current.maxwell.induc;
    };
    ec = copy_matrix current.ec;
    el = copy_matrix current.el;
    ej0 = copy_matrix current.ej0;
    ej = copy_matrix current.ej;
  }

(* Build the new snapshot first, then swap it in; an exception leaves the
   workflow exactly as it was. *)
let rebuild_with_charges (workflow : t) spec charges =
  let next = make_snapshot spec charges in
  workflow.current <- next;
  incr workflow.rebuild_count

(* Apply a patch transactionally and return the fresh snapshot.  Charges are
   inherited from the workflow unless the patch supplies new ones. *)
let rebuild (workflow : t) (patch : patch) =
  let charges = Option.value ~default:workflow.charges patch.charges in
  if Array.length charges <> List.length workflow.current.spec.Ast.structure_index then
    invalid_arg "charges must have one entry per circuit mode";
  let spec = apply_patch_to_spec workflow.current.spec patch in
  rebuild_with_charges workflow spec charges;
  snapshot workflow

let rebuild_flux workflow flux = rebuild workflow { empty_patch with flux = Some flux }

(* Prefix a program with literal energy matrices: shift every operand index
   in the appended Hamiltonian program so it still points at the right earlier
   slot after the prefix. *)
let shift_operand offset operand = operand + offset

let shift_operation offset = function
  | Ir.Diagonalize _ | Ir.LiteralMatrix _ | Ir.BuildOperator _ | Ir.Identity _ as operation -> operation
  | Ir.Evolve e ->
      Ir.Evolve
        {
          e with
          static_hamiltonian_operand = Option.map (shift_operand offset) e.static_hamiltonian_operand;
          drive_operands = List.map (shift_operand offset) e.drive_operands;
          initial_state_operand = Option.map (shift_operand offset) e.initial_state_operand;
          collapse_operands = List.map (shift_operand offset) e.collapse_operands;
        }
  | Ir.CouplingMetrics { spectrum; hamiltonian; nlevel; mode_labels; qc_labels; qq_labels } ->
      Ir.CouplingMetrics
        {
          spectrum = shift_operand offset spectrum;
          hamiltonian = shift_operand offset hamiltonian;
          nlevel;
          mode_labels;
          qc_labels;
          qq_labels;
        }
  | Ir.DiagonalizeOperand { matrix } -> Ir.DiagonalizeOperand { matrix = shift_operand offset matrix }
  | Ir.GateFidelity { static_hamiltonian_operand; drive_operand; drive_samples; time_points; basis; basis_operands; target_unitary; phase_shift_rad } ->
      Ir.GateFidelity
        {
          static_hamiltonian_operand = shift_operand offset static_hamiltonian_operand;
          drive_operand = shift_operand offset drive_operand;
          drive_samples;
          time_points;
          basis;
          basis_operands = List.map (shift_operand offset) basis_operands;
          target_unitary;
          phase_shift_rad;
        }
  | Ir.KroneckerProduct { operands } ->
      Ir.KroneckerProduct { operands = List.map (shift_operand offset) operands }
  | Ir.Matmul { operands } -> Ir.Matmul { operands = List.map (shift_operand offset) operands }
  | Ir.Scale { operand; factor } -> Ir.Scale { operand = shift_operand offset operand; factor }
  | Ir.Add { operands } -> Ir.Add { operands = List.map (shift_operand offset) operands }
  | Ir.Truncate { operand; old_nlevel; new_nlevel } ->
      Ir.Truncate { operand = shift_operand offset operand; old_nlevel; new_nlevel }
  | Ir.AnalyzeSpectrum { spectrum } -> Ir.AnalyzeSpectrum { spectrum = shift_operand offset spectrum }
  | Ir.Eigenvectors { spectrum } -> Ir.Eigenvectors { spectrum = shift_operand offset spectrum }
  | Ir.Eigenvalues { spectrum } -> Ir.Eigenvalues { spectrum = shift_operand offset spectrum }
  | Ir.Adjoint { operand } -> Ir.Adjoint { operand = shift_operand offset operand }
  | Ir.Band { operand; offset = band_offset } ->
      Ir.Band { operand = shift_operand offset operand; offset = band_offset }
  | Ir.ApplyMatrix { operator; vector } ->
      Ir.ApplyMatrix { operator = shift_operand offset operator; vector }
  | Ir.Expectation { state; operator } ->
      Ir.Expectation { state = shift_operand offset state; operator = shift_operand offset operator }
  | Ir.StoreResult { label; operand } ->
      Ir.StoreResult { label; operand = shift_operand offset operand }

(* Emit the stored Ec/El/Ej0/Ej literal matrices followed by the Hamiltonian
   program.  With [coupling] the Hamiltonian is rebuilt with coupling metrics
   enabled rather than reusing the cached snapshot program. *)
let rebuild_program ?(coupling = false) (snapshot : snapshot) =
  let hamiltonian_program =
    if coupling then
      (Hamiltonian.build ~store_intermediates:true ~coupling:true
         (Hamiltonian.of_circuit_spec ~charges:snapshot.charges snapshot.spec)).program
    else snapshot.hamiltonian.program
  in
  let matrices =
    [
      ("ec_2pi_GHz", snapshot.ec);
      ("el_2pi_GHz", snapshot.el);
      ("ej0_2pi_GHz", snapshot.ej0);
      ("ej_2pi_GHz", snapshot.ej);
    ]
  in
  let prefix =
    List.concat_map
      (fun (label, matrix) ->
        [
          Ir.LiteralMatrix { matrix = Ir.real_matrix matrix };
          Ir.StoreResult { label; operand = 0 };
        ])
      matrices
  in
  let prefix =
    List.mapi
      (fun index operation ->
        match operation with
        | Ir.StoreResult { label; _ } -> Ir.StoreResult { label; operand = index - 1 }
        | operation -> operation)
      prefix
  in
  { Ir.ops = prefix @ List.map (shift_operation (List.length prefix)) hamiltonian_program.Ir.ops }

(* Number of successful rebuilds; useful for tests proving uncached rebuilds. *)
let rebuild_count workflow = !(workflow.rebuild_count)
let current_spec workflow = copy_spec workflow.current.spec
(* Return either the cached Hamiltonian program or a fresh program with a
   spectrum request appended; single-mode and level-count rules match the CLI. *)
let spectrum_program ?(spectrum = false) workflow =
  if spectrum && List.length workflow.current.spec.structure_index <> 1 then
    invalid_arg "spectrum metrics require exactly one circuit mode";
  if spectrum && List.hd workflow.current.spec.trunc_ener_level < 3 then
    invalid_arg "spectrum requires at least three levels";
  if spectrum then
    (Hamiltonian.build ~store_intermediates:true ~spectrum:true
       (Hamiltonian.of_circuit_spec ~charges:workflow.current.charges workflow.current.spec)).program
  else workflow.current.hamiltonian.program
