(** Circuit topology helpers: element matrices -> energy matrices.

    This module ports the core matrix transformations from pysuqu/circuit.py. *)

open Ast

let pi = Float.pi
let hbar = 1.0545718176461565e-34
let e_charge = 1.602176634e-19

(* One retained node per structure element: grounded elements keep their
   single node, floating pairs keep their first node.  The retained-node index
   is what the energy matrices and operators are expressed in. *)
let build_retain_nodes struct_ =
  let rec loop idx = function
    | [] -> []
    | 1 :: t -> idx :: loop (idx + 1) t
    | 2 :: t -> idx :: loop (idx + 2) t
    | n :: _ -> invalid_arg ("build_retain_nodes: unsupported structure " ^ string_of_int n)
  in
  loop 0 struct_

(* Block-diagonal congruence matrix S: grounded nodes use [1], floating pairs
   use the 2x2 block [[1,-1],[1,1]].  Multiplying by S converts branch flux and
   capacitance/inductance matrices to the retained-node basis. *)
let assemble_s_matrix struct_ =
  let total_dim = List.fold_left (+) 0 struct_ in
  let blocks =
    List.map
      (function
        | 1 -> [| [| 1.0 |] |]
        | 2 -> [| [| 1.0; -1.0 |]; [| 1.0; 1.0 |] |]
        | n -> invalid_arg ("assemble_s_matrix: unsupported structure " ^ string_of_int n))
      struct_
  in
  let offsets =
    let _, rev =
      List.fold_left
        (fun (sum, acc) d -> (sum + d, sum :: acc))
        (0, [])
        struct_
    in
    List.rev rev
  in
  Array.init total_dim (fun i ->
    let rec find idx off = function
      | [] -> failwith "assemble_s_matrix: index out of range"
      | d :: t ->
          if i < off + d then (idx, i - off)
          else find (idx + 1) (off + d) t
    in
    let block_idx, local_i = find 0 0 struct_ in
    let offset = List.nth offsets block_idx in
    let block = List.nth blocks block_idx in
    let local_row = block.(local_i) in
    let row = Array.make total_dim 0.0 in
    for j = 0 to Array.length local_row - 1 do
      row.(offset + j) <- local_row.(j)
    done;
    row)

(* Shared shape checks for projecting a node-by-node matrix onto the retained
   nodes: square input, valid structure codes, and a paired node for floating
   elements. *)
let _validate_projection_layout values struct_ retain_nodes =
  if Array.length struct_ <> List.length retain_nodes then
    invalid_arg "projection: structure and retained-node counts differ";
  List.iteri
    (fun ii retain_node ->
      if retain_node < 0 || retain_node >= Array.length values then
        invalid_arg "projection: retained node is outside the input matrix";
      if struct_.(ii) <> 1 && struct_.(ii) <> 2 then
        invalid_arg "projection: structure entries must be 1 or 2";
      let width = Array.length values.(retain_node) in
      if width <> Array.length values then
        invalid_arg "projection: matrix input must be square";
      if struct_.(ii) = 2 && retain_node + 1 >= width then
        invalid_arg "projection: floating structure needs a paired node")
    retain_nodes

(* Extract the retained-node diagonal entries: a grounded element reads its
   node diagonal, a floating element reads the off-diagonal coupling to its
   paired node.  Everything else is discarded. *)
let _project_retained_diagonal values struct_ retain_nodes =
  _validate_projection_layout values struct_ retain_nodes;
  let n = List.length retain_nodes in
  let arr = Array.make_matrix n n 0.0 in
  List.iteri
    (fun ii retain_node ->
      let v =
        if struct_.(ii) = 2 then values.(retain_node).(retain_node + 1)
        else values.(retain_node).(retain_node)
      in
      arr.(ii).(ii) <- v)
    retain_nodes;
  arr

(** [transformed_input] preserves the scalar/vector/matrix distinction made by
    the Python helpers.  Scalar flux is broadcast to a vector; matrix flux and
    junction ratios are projected to a diagonal matrix in retained-node order. *)
type transformed_input =
  | Scalar of float
  | Vector of float array
  | Matrix of float array array

(* Flux projection: scalar broadcasts to one value per retained node, a vector
   is copied unchanged (already reduced), a matrix is projected diagonally. *)
let project_transformed_flux flux struct_ retain_nodes =
  match flux with
  | Scalar value -> Vector (Array.make (List.length retain_nodes) value)
  | Vector vector -> Vector (Array.copy vector)
  | Matrix matrix -> Matrix (_project_retained_diagonal matrix struct_ retain_nodes)

(* Junction ratio keeps scalar/vector inputs as-is; only full matrices need
   projection onto the retained nodes. *)
let project_transformed_junction_ratio junc_ratio struct_ retain_nodes =
  match junc_ratio with
  | Scalar _ | Vector _ as input -> input
  | Matrix matrix -> Matrix (_project_retained_diagonal matrix struct_ retain_nodes)

(** Convert the matrix-only [circuit_spec] representation to a transformed
    input: [[ ]] is empty, [[x]] is scalar, and one row with one entry per
    structure element is a vector.  Callers with a one-row full matrix should
    construct [Matrix] directly, since JSON alone cannot distinguish it from
    those scalar/vector conventions. *)
let transformed_input_of_spec ~structure = function
  | [||] | [| [||] |] -> Vector [||]
  | [| [| value |] |] when structure <> [||] -> Scalar value
  | [| vector |] when Array.length vector = Array.length structure && structure <> [||] ->
      Vector (Array.copy vector)
  | matrix -> Matrix matrix

(* Ambegaokar-Baratoff at T=0: Ej0 = (h/2e) * Ic with a 280 nA / 1 kOhm
   reference critical-current scaling.  Result in joules. *)
let convert_resistance_to_ej0 resis =
  let critical_current = 280e-9 in
  let reference_resistance = 1000.0 in
  let current = critical_current *. reference_resistance /. resis in
  current *. hbar /. 2.0 /. e_charge

(** {2 Dense real matrix helpers}

    The four routines below exist only as helper functions for
    {!convert_elements_to_energy_matrices}: they are the classical, real
    [n x n] elementary operations that turn a circuit's element matrices into
    [E_C] and [E_L], where [n] is the node count (a handful) and the whole
    conversion is a few thousand flops run once per specification at compile
    time.  They are not the numerical engine: the quantum operators built from
    these matrices are emitted as IR and evaluated by the C++ engine, whose
    [matmul] is a different function on truncated [nlevel+8] operators.  These
    four are private to this module — see [circuit.mli]. *)

(** [copy_matrix m] is a row-wise deep copy of [m].  Helper for
    {!convert_elements_to_energy_matrices}. *)
let copy_matrix m = Array.init (Array.length m) (fun i -> Array.copy m.(i))

(** [invert_matrix m] is [m^-1] by Gauss-Jordan elimination with partial
    pivoting.  Helper for {!convert_elements_to_energy_matrices}, which inverts
    only the congruence matrix [S] and the Maxwell capacitance matrix.

    The singularity test is relative to the largest entry of [m] rather than
    absolute: the entries carry SI magnitudes (capacitances of order 1e-13 F),
    so an absolute threshold would reject invertible matrices whose pivots are
    merely small in absolute terms. *)
let invert_matrix m =
  let open Array in
  let n = length m in
  let a = copy_matrix m in
  let inv = init n (fun i -> init n (fun j -> if i = j then 1.0 else 0.0)) in
  let scale =
    fold_left (fun acc row -> fold_left (fun acc v -> max acc (abs_float v)) acc row) 0.0 a
  in
  let swap_rows matrix i k =
    let row = matrix.(i) in
    matrix.(i) <- matrix.(k);
    matrix.(k) <- row
  in
  for i = 0 to n - 1 do
    let pivot_row = ref i in
    for k = i + 1 to n - 1 do
      if abs_float a.(k).(i) > abs_float a.(!pivot_row).(i) then pivot_row := k
    done;
    if !pivot_row <> i then (
      swap_rows a i !pivot_row;
      swap_rows inv i !pivot_row);
    let pivot = a.(i).(i) in
    if abs_float pivot <= 1e-12 *. scale then
      invalid_arg "invert_matrix: singular matrix";
    for j = 0 to n - 1 do
      a.(i).(j) <- a.(i).(j) /. pivot;
      inv.(i).(j) <- inv.(i).(j) /. pivot
    done;
    for k = 0 to n - 1 do
      if k <> i then
        let factor = a.(k).(i) in
        for j = 0 to n - 1 do
          a.(k).(j) <- a.(k).(j) -. factor *. a.(i).(j);
          inv.(k).(j) <- inv.(k).(j) -. factor *. inv.(i).(j)
        done
    done
  done;
  inv

(** [matmul a b] is the dense product [a * b].  Helper for
    {!convert_elements_to_energy_matrices}, which applies the congruence
    transforms [S E S^T] and [(S^-1)^T E S^-1]. *)
let matmul a b =
  let open Array in
  let n = length a in
  let m = length b.(0) in
  let p = length b in
  init n (fun i ->
    init m (fun j ->
      let sum = ref 0.0 in
      for k = 0 to p - 1 do sum := !sum +. a.(i).(k) *. b.(k).(j) done;
      !sum))

(** [transpose m] is [m^T].  Helper for {!convert_elements_to_energy_matrices},
    used to form [S^T] and [(S^-1)^T]. *)
let transpose m =
  let open Array in
  let n = length m in
  let p = length m.(0) in
  init p (fun i -> init n (fun j -> m.(j).(i)))

(* Build Maxwell capacitance/inductance matrices, convert to charging/inductive
   energies in the engine's 2*pi*GHz units, then transform by the congruence S
   and truncate to the retained nodes.  Ej0 is diagonal on retained nodes. *)
let convert_elements_to_energy_matrices capac induc resis s_matrix retain_nodes struct_ =
  let open Array in
  let n = length capac in
  let capac_maxwell = init n (fun i -> init n (fun j -> -.capac.(i).(j))) in
  let induc_maxwell = init n (fun i -> init n (fun j -> -1.0 /. induc.(i).(j))) in
  for ii = 0 to n - 1 do
    capac_maxwell.(ii).(ii) <- -.fold_left (+.) 0.0 capac_maxwell.(ii);
    induc_maxwell.(ii).(ii) <- -.fold_left (+.) 0.0 induc_maxwell.(ii)
  done;
  let s_matrix_inv = invert_matrix s_matrix in
  let ec_matrix = invert_matrix capac_maxwell in
  for i = 0 to n - 1 do
    for j = 0 to n - 1 do
      ec_matrix.(i).(j) <- e_charge *. e_charge *. ec_matrix.(i).(j) /. 2.0 /. hbar /. 1e9
    done
  done;
  let phi0 = hbar *. pi /. e_charge in
  let el_matrix =
    init n (fun i ->
      init n (fun j ->
        (phi0 /. 2.0 /. pi) ** 2.0 *. induc_maxwell.(i).(j) /. hbar /. 1e9))
  in
  let ec_transform_full = matmul (matmul s_matrix ec_matrix) (transpose s_matrix) in
  let el_transform_full = matmul (matmul (transpose s_matrix_inv) el_matrix) s_matrix_inv in
  let rn = Array.of_list retain_nodes in
  let ec_transform =
    init (length rn) (fun i ->
      init (length rn) (fun j -> ec_transform_full.(rn.(i)).(rn.(j))))
  in
  let el_transform =
    init (length rn) (fun i ->
      init (length rn) (fun j -> el_transform_full.(rn.(i)).(rn.(j))))
  in
  let ej_matrix =
    init n (fun i -> init n (fun j -> convert_resistance_to_ej0 resis.(i).(j) /. hbar /. 1e9))
  in
  let ej0_transform = _project_retained_diagonal ej_matrix struct_ retain_nodes in
  ({ capac = capac_maxwell; induc = induc_maxwell }, ec_transform, el_transform, ej0_transform)

(* The transmon's Ec is the (0,0) entry of the reduced charging matrix. *)
let _extract_primary_ec ec =
  let open Array in
  if length ec = 0 || length ec.(0) = 0 then invalid_arg "_extract_primary_ec: empty matrix"
  else ec.(0).(0)

let transmon_effective_capacitance_from_ec ec =
  let ec_value = _extract_primary_ec ec in
  if not (Float.is_finite ec_value) || ec_value <= 0.0 then
    invalid_arg "transmon_effective_capacitance_from_ec: Ec must be positive finite";
  e_charge ** 2.0 /. (2.0 *. ec_value *. 1e9 *. hbar)

type drive_coupling = Coupling of float option | Coupling_pair of float option * float option

(* Normalise the coupling-type spelling and return (inductive H, capacitive F).
   Shape mismatches (a pair supplied for a scalar type, or vice versa) are
   rejected rather than silently zeroed. *)
let _normalize_drive_couplings couple_term couple_type =
  let normalized =
    String.lowercase_ascii couple_type
    |> String.to_seq
    |> Seq.filter (fun c -> c <> '_' && c <> '-' && c <> '+')
    |> String.of_seq
  in
  let value_or_zero = function None -> 0.0 | Some v -> v in
  let pair_or_error () =
    match couple_term with
    | Coupling_pair (induc, capac) -> (value_or_zero induc, value_or_zero capac)
    | Coupling _ -> invalid_arg
        (Printf.sprintf "Coupling type %S requires a pair of coupling terms" couple_type)
  in
  match normalized with
  | "induc" | "ind" -> (
      match couple_term with
      | Coupling value -> (value_or_zero value, 0.0)
      | Coupling_pair _ -> invalid_arg "Inductive coupling requires one scalar term")
  | "capac" | "cap" -> (
      match couple_term with
      | Coupling value -> (0.0, value_or_zero value)
      | Coupling_pair _ -> invalid_arg "Capacitive coupling requires one scalar term")
  | "inducap" | "indcap" -> pair_or_error ()
  | "capind" | "capacinduc" | "capacind" ->
      let induc, capac = pair_or_error () in
      (capac, induc)
  | _ -> invalid_arg ("Unsupported couple_type: " ^ couple_type)

(* Purcell T1 from the drive line: combine inductive and capacitive loss rates
   in parallel; return [infinity] when the line carries no coupling term. *)
let estimate_drive_line_t1_ns ~qubit_frequency_ghz ~couple_term ~couple_type ?ec
    ?(effective_capacitance_f = None) ?(line_impedance_ohm = 50.0) () =
  (if qubit_frequency_ghz <= 0.0 then invalid_arg "estimate_drive_line_t1_ns: frequency must be positive");
  (if line_impedance_ohm <= 0.0 then invalid_arg "estimate_drive_line_t1_ns: impedance must be positive");
  let effective_capacitance_f =
    match effective_capacitance_f with
    | Some c -> c
    | None -> (
        match ec with
        | Some e -> transmon_effective_capacitance_from_ec e
        | None -> invalid_arg "estimate_drive_line_t1_ns requires ec or effective_capacitance_f")
  in
  (if not (Float.is_finite effective_capacitance_f) || effective_capacitance_f <= 0.0 then
     invalid_arg "estimate_drive_line_t1_ns: effective_capacitance_f must be positive");
  let omega = 2.0 *. pi *. qubit_frequency_ghz *. 1e9 in
  let induc_drive_h, capac_drive_f = _normalize_drive_couplings couple_term couple_type in
  let rates = ref [] in
  (if induc_drive_h > 0.0 then
     let t1_induc_s =
       line_impedance_ohm
       /. (omega ** 4.0 *. induc_drive_h ** 2.0 *. effective_capacitance_f)
     in
     rates := (1.0 /. t1_induc_s) :: !rates);
  (if capac_drive_f > 0.0 then
     let correction = 1.0 +. (omega *. capac_drive_f *. line_impedance_ohm) ** 2.0 in
     let t1_capac_s =
       effective_capacitance_f *. correction
       /. (omega ** 2.0 *. capac_drive_f ** 2.0 *. line_impedance_ohm)
     in
     rates := (1.0 /. t1_capac_s) :: !rates);
  match !rates with
  | [] -> infinity
  | rs -> (1.0 /. List.fold_left (+.) 0.0 rs) *. 1e9
