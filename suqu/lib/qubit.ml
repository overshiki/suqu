(** Qubit model construction helpers. *)

open Ast
open Circuit

type t = { spec : circuit_spec }

let make spec = { spec }

(* Convert the circuit element matrices to Maxwell, Ec, El and Ej0 matrices.
   The conversion happens at compile time; only literal operands reach the IR. *)
let energy_matrices q =
  let s_matrix = assemble_s_matrix q.spec.structure_index in
  let retain_nodes = build_retain_nodes q.spec.structure_index in
  let maxwell, ec, el, ej =
    convert_elements_to_energy_matrices
      q.spec.capacitance
      q.spec.inductance
      q.spec.resistance
      s_matrix
      retain_nodes
      (Array.of_list q.spec.structure_index)
  in
  (maxwell, ec, el, ej)

(** Flux/asymmetry-adjusted Josephson energy in the same units as [ej0].

    Flux is in reduced flux-quantum units and ratio is the junction asymmetry
    [r].  The expression deliberately follows NumPy arithmetic at singular
    points: invalid ratios such as [r = -1] produce NaN, not a clamped value. *)
let ej_phi_scalar ej0 flux ratio =
  let phase = Float.pi *. flux in
  let asymmetry = (ratio -. 1.0) *. tan phase /. (ratio +. 1.0) in
  ej0 *. abs_float (cos phase) *. sqrt (1.0 +. (asymmetry *. asymmetry))

type array_shape = { rows : int; columns : int }

(* Shape bookkeeping for NumPy-style broadcasting of the three Ej(phi, r)
   inputs.  A Scalar is 1x1, a Vector is 1xn and a Matrix must be rectangular. *)
let input_shape = function
  | Scalar _ -> { rows = 1; columns = 1 }
  | Vector values -> { rows = 1; columns = Array.length values }
  | Matrix values ->
      let columns = if Array.length values = 0 then 0 else Array.length values.(0) in
      Array.iteri
        (fun index row ->
          if Array.length row <> columns then
            invalid_arg (Printf.sprintf "ej_phi: ragged matrix at row %d" index))
        values;
      { rows = Array.length values; columns }

(* Broadcast lookup: size-1 axes repeat across the common result shape. *)
let input_value input row column =
  match input with
  | Scalar value -> value
  | Vector values -> values.(if Array.length values = 1 then 0 else column)
  | Matrix values -> values.(row).(column)

(* Common broadcast shape, or [Invalid_argument] when two axes disagree. *)
let broadcast_shape inputs =
  let shapes = List.map input_shape inputs in
  let result =
    List.fold_left
      (fun result shape ->
        {
          rows = max result.rows shape.rows;
          columns = max result.columns shape.columns;
        })
      { rows = 0; columns = 0 } shapes
  in
  List.iter
    (fun shape ->
      if not
          ((shape.rows = result.rows || shape.rows = 1)
          && (shape.columns = result.columns || shape.columns = 1)) then
        invalid_arg "ej_phi: inputs cannot be broadcast to a common shape")
    shapes;
  result

(* Elementwise Ej(phi, r) preserving the Python result kind (Scalar/Vector/
   Matrix) so callers can tell a scalar flux broadcast from an explicit vector. *)
let ej_phi ej0 flux ratio =
  let open Circuit in
  let inputs = [ej0; flux; ratio] in
  let result_shape = broadcast_shape inputs in
  let has_matrix = List.exists (function Matrix _ -> true | _ -> false) inputs in
  if result_shape.rows = 1 && result_shape.columns = 1 && not has_matrix then
    Scalar
      (ej_phi_scalar (input_value ej0 0 0)
         (input_value flux 0 0) (input_value ratio 0 0))
  else if result_shape.rows = 1 && not has_matrix then
    Vector
      (Array.init result_shape.columns (fun column ->
           ej_phi_scalar (input_value ej0 0 column)
             (input_value flux 0 column)
             (input_value ratio 0 column)))
  else
    Matrix
      (Array.init result_shape.rows (fun row ->
           Array.init result_shape.columns (fun column ->
               ej_phi_scalar (input_value ej0 row column)
                 (input_value flux row column)
                 (input_value ratio row column))))

(* Project flux and junction ratio onto retained nodes before broadcasting
   against the full Ej0 matrix, matching the Python helper's projection order. *)
let ej_from_spec q =
  let structure = Array.of_list q.spec.structure_index in
  let retain_nodes = build_retain_nodes q.spec.structure_index in
  let flux =
    project_transformed_flux (transformed_input_of_spec ~structure q.spec.flux)
      structure retain_nodes
  in
  let ratio =
    project_transformed_junction_ratio
      (transformed_input_of_spec ~structure q.spec.junc_ratio)
      structure retain_nodes
  in
  let _maxwell, _ec, _el, ej0 = energy_matrices q in
  ej_phi (Matrix ej0) flux ratio
