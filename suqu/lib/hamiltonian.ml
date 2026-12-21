(** Eigen-basis Hamiltonian construction in [2*pi*GHz].

    Port of [QubitBase._get_eigen_hamiltonian]. Intermediate operators use each
    requested mode dimension plus eight; final truncation is explicit IR. *)

type t = {
  nlevel : int list;
  charges : float array;
  ec : float array array;
  el : float array array;
  ej : float array array;
}

type result = {
  model : t;
  workspace_nlevel : int list;
  ns_scale : float array;
  phi_scale : float array;
  program : Ir.program;
}

type builder = { mutable reverse_operations : Ir.op list }

(* Tiny IR emitter: operations are prepended while building and reversed at
   the end.  Each helper returns the new operation's slot index, which is how
   subsequent operations refer to it (IR operands always point backward). *)
let create_builder () = { reverse_operations = [] }
let add builder operation =
  let index = List.length builder.reverse_operations in
  builder.reverse_operations <- operation :: builder.reverse_operations;
  index

let store builder label operand = ignore (add builder (Ir.StoreResult { label; operand }))
let scale builder operand factor = add builder (Ir.Scale { operand; factor = Ir.real factor })
let add_many builder operands = add builder (Ir.Add { operands })
let product builder operands = add builder (Ir.Matmul { operands })

(* Repeated matrix powers via binary-free repeated multiplication; exponent 0
   is deliberately rejected because it would need a tensor identity, not a
   local identity of unknown shape. *)
let power builder operand = function
  | 0 -> invalid_arg "Hamiltonian.power: zero power requires a tensor identity"
  | 1 -> operand
  | exponent ->
      let rec powers current remaining =
        if remaining = 1 then current
        else powers (product builder [current; operand]) (remaining - 1)
      in
      powers operand exponent

(* Assemble the builder inputs from a circuit specification: Ec/El/Ej matrices
   from the retained-node conversion, with Ej already flux/ratio adjusted. *)
let of_circuit_spec ?(charges = [||]) (spec : Ast.circuit_spec) =
  let qubit = Qubit.make spec in
  let _, ec, el, _ = Qubit.energy_matrices qubit in
  let ej =
    match Qubit.ej_from_spec qubit with
    | Circuit.Matrix matrix -> matrix
    | Circuit.Scalar value -> [| [| value |] |]
    | Circuit.Vector values ->
        Array.mapi
          (fun index value ->
            Array.init (Array.length values) (fun column -> if index = column then value else 0.0))
          values
  in
  let mode_count = List.length spec.structure_index in
  let charges =
    if Array.length charges = 0 then Array.make mode_count 0.0 else charges
  in
  if Array.length charges <> mode_count then
    invalid_arg "Hamiltonian charges must have one entry per circuit mode";
  { nlevel = spec.trunc_ener_level; charges; ec; el; ej }

let diagonal matrix index = matrix.(index).(index)

let nonnegative_finite label value =
  if value < 0.0 || not (Float.is_finite value) then
    invalid_arg ("Hamiltonian requires finite nonnegative " ^ label);
  value

(* Emit the full transmon Hamiltonian IR in 2*pi*GHz.
   Key invariants:
   - all operators live in a workspace of each mode's nlevel+8;
   - the final [Truncate] is explicit to the requested nlevel;
   - local terms are H0 = harmonic*N - Ej/24 phi^4 + Ej/720 phi^6
     - Ej/40380 phi^8, and pair terms use the same cosine expansion in
     phi_i - phi_j;
   - coupling terms use the ng-shifted charge operators;
   - optional stored intermediates/spectrum/coupling metrics are appended in
     the same program, never computed by a separate hidden path. *)
let build ?(store_intermediates = false) ?(spectrum = false) ?(coupling = false) model =
  let mode_count = List.length model.nlevel in
  if mode_count = 0 then invalid_arg "Hamiltonian requires at least one mode";
  if Array.length model.charges <> mode_count then
    invalid_arg "Hamiltonian charges must have one entry per mode";
  let matrix_shape name matrix =
    if Array.length matrix <> mode_count then
      invalid_arg (name ^ " must have one row per mode");
    Array.iter
      (fun row ->
        if Array.length row <> mode_count then
          invalid_arg (name ^ " must be square with one column per mode"))
      matrix
  in
  matrix_shape "Ec" model.ec;
  matrix_shape "El" model.el;
  matrix_shape "Ej" model.ej;
  List.iter
    (fun level -> if level <= 0 then invalid_arg "Hamiltonian nlevel must be positive")
    model.nlevel;
  let workspace_nlevel = List.map (fun level -> level + 8) model.nlevel in
  let builder = create_builder () in
  let build_operator kind mode =
    add builder (Ir.BuildOperator { kind; nlevel = workspace_nlevel; qubit_index = mode })
  in
  let number = Array.init mode_count (fun mode -> build_operator Ir.Number mode) in
  let phase = Array.init mode_count (fun mode -> build_operator Ir.Phase mode) in
  let charge = Array.init mode_count (fun mode -> build_operator Ir.Charge mode) in
  let ns_scale = Array.make mode_count 0.0 in
  let phi_scale = Array.make mode_count 0.0 in
  let shifted_charge = Array.make mode_count 0 in
  let scaled_phase = Array.make mode_count 0 in
  for mode = 0 to mode_count - 1 do
    let ec = diagonal model.ec mode in
    let el = diagonal model.el mode in
    let ej = diagonal model.ej mode in
    if ec <= 0.0 then invalid_arg "Hamiltonian requires positive diagonal Ec";
    let harmonic_coefficient =
      sqrt (nonnegative_finite "8*Ec*(El+Ej)" (8.0 *. ec *. (el +. ej)))
    in
    (* ns_scale = ((El+Ej)/(2*Ec))^0.25, matching pysuqu exactly. *)
    ns_scale.(mode) <- sqrt (sqrt ((el +. ej) /. (2.0 *. ec)));
    phi_scale.(mode) <-
      sqrt (nonnegative_finite "4*Ec/harmonic_coefficient" (4.0 *. ec /. harmonic_coefficient));
    (* (n_charge - ng*I) / ns_scale.  The identity term is omitted at ng=0;
       for nonzero offsets it is essential to the coupled charge operator. *)
    let normalized_charge = scale builder charge.(mode) (1.0 /. ns_scale.(mode)) in
    shifted_charge.(mode) <-
      if model.charges.(mode) = 0.0 then normalized_charge
      else
        add_many builder
          [
            normalized_charge;
            scale builder (add builder (Ir.Identity { nlevel = workspace_nlevel }))
              (-.model.charges.(mode) /. ns_scale.(mode));
          ];
    scaled_phase.(mode) <- scale builder phase.(mode) phi_scale.(mode)
  done;
  let phase_powers =
    Array.init mode_count (fun mode ->
        Array.init 9 (fun exponent ->
            if exponent = 0 then add builder (Ir.Identity { nlevel = workspace_nlevel })
            else power builder scaled_phase.(mode) exponent))
  in
  let hamil_0 = ref [] and hamil_high = ref [] in
  for mode = 0 to mode_count - 1 do
    let ec = diagonal model.ec mode in
    let el = diagonal model.el mode in
    let ej = diagonal model.ej mode in
    let harmonic_coefficient =
      sqrt (nonnegative_finite "8*Ec*(El+Ej)" (8.0 *. ec *. (el +. ej)))
    in
    let harmonic = scale builder number.(mode) harmonic_coefficient in
    let phase_fourth = scale builder phase_powers.(mode).(4) (ej /. 24.0) in
    hamil_0 := !hamil_0 @ [harmonic; scale builder phase_fourth (-1.0)];
    let phase_sixth = scale builder phase_powers.(mode).(6) (ej /. 720.0) in
    let phase_eighth = scale builder phase_powers.(mode).(8) (ej /. 40320.0) in
    hamil_high := !hamil_high @ [phase_sixth; scale builder phase_eighth (-1.0)]
  done;
  let hamil_c = ref [] in
  for left = 0 to mode_count - 2 do
    for right = left + 1 to mode_count - 1 do
      let pair_ec = model.ec.(left).(right) +. model.ec.(right).(left) in
      if pair_ec <> 0.0 then begin
        (* Pair charging uses ns-scaled raw charge operators offset by ng*I,
           with coefficient 4*Ec_pair. This matches pysuqu's
           n_s[i] = ns_scale[i]*n_op[i] - ng[i]*I convention exactly. *)
        let scaled_charge_left =
          add_many builder
            [
              scale builder charge.(left) ns_scale.(left);
              scale builder (add builder (Ir.Identity { nlevel = workspace_nlevel }))
                (-.model.charges.(left));
            ]
        in
        let scaled_charge_right =
          add_many builder
            [
              scale builder charge.(right) ns_scale.(right);
              scale builder (add builder (Ir.Identity { nlevel = workspace_nlevel }))
                (-.model.charges.(right));
            ]
        in
        let pair_number = product builder [scaled_charge_left; scaled_charge_right] in
        hamil_c := !hamil_c @ [scale builder pair_number (4.0 *. pair_ec)]
      end
    done
  done;
  let hamil_l = ref [] and hamil_j = ref [] in
  for left = 0 to mode_count - 2 do
    for right = left + 1 to mode_count - 1 do
      if model.el.(left).(right) <> 0.0 then begin
        let pair_phase = product builder [scaled_phase.(left); scaled_phase.(right)] in
        hamil_l := !hamil_l @ [scale builder pair_phase (model.el.(left).(right))]
      end;
      if model.ej.(left).(right) <> 0.0 then begin
        let delta =
          add_many builder [scaled_phase.(left); scale builder scaled_phase.(right) (-1.0)]
        in
        let delta_squared = product builder [delta; delta] in
        let delta_fourth = product builder [delta_squared; delta_squared] in
        let delta_sixth = product builder [delta_fourth; delta_squared] in
        let delta_eighth = product builder [delta_fourth; delta_fourth] in
        let ej = model.ej.(left).(right) in
        hamil_j :=
          !hamil_j
          @ [
              scale builder delta_squared (ej /. 2.0);
              scale builder delta_fourth (-.ej /. 24.0);
              scale builder delta_sixth (ej /. 720.0);
              scale builder delta_eighth (-.ej /. 40320.0);
            ]
      end
    done
  done;
  let sum_terms = function [] -> [] | first :: rest -> [add_many builder (first :: rest)] in
  let hamil_0_total = sum_terms !hamil_0 in
  let hamil_high_total = sum_terms !hamil_high in
  let hamil_c_total = sum_terms !hamil_c in
  let hamil_l_total = sum_terms !hamil_l in
  let hamil_j_total = sum_terms !hamil_j in
  if store_intermediates then
    List.iter2
      (fun label terms -> List.iter (store builder label) terms)
      ["hamil_0_2pi_GHz"; "hamil_high_2pi_GHz"; "hamil_c_2pi_GHz"; "hamil_l_2pi_GHz"; "hamil_j_2pi_GHz"]
      [hamil_0_total; hamil_high_total; hamil_c_total; hamil_l_total; hamil_j_total];
  let nonzero_terms =
    List.filter (fun terms -> terms <> [])
      [hamil_0_total; hamil_high_total; hamil_c_total; hamil_l_total; hamil_j_total]
  in
  let total =
    match nonzero_terms with
    | [] ->
        [
          add builder
            (Ir.Scale
               {
                 operand = add builder (Ir.Identity { nlevel = workspace_nlevel });
                 factor = Ir.real 0.0;
               });
        ]
    | terms -> [add_many builder (List.concat terms)]
  in
  if store_intermediates then List.iter (store builder "hamiltonian_workspace_2pi_GHz") total;
  let truncated =
    add builder
      (Ir.Truncate
         {
           operand = List.hd total;
           old_nlevel = workspace_nlevel;
           new_nlevel = model.nlevel;
         })
  in
  if store_intermediates then store builder "hamiltonian_2pi_GHz" truncated;
  if spectrum then begin
    let spectrum = add builder (Ir.DiagonalizeOperand { matrix = truncated }) in
    store builder "spectrum_2pi_GHz" spectrum;
    let analysis = add builder (Ir.AnalyzeSpectrum { spectrum }) in
    store builder "analysis" analysis
  end;
  if coupling then begin
    let spectrum = add builder (Ir.DiagonalizeOperand { matrix = truncated }) in
    store builder "spectrum_2pi_GHz" spectrum;
    let metrics =
      add builder
        (Ir.CouplingMetrics
           {
             spectrum;
             hamiltonian = truncated;
             nlevel = model.nlevel;
             mode_labels =
               [
                 [0; 0; 0];
                 [0; 0; 1];
                 [1; 0; 0];
                 [0; 1; 0];
                 [1; 0; 1];
                 [0; 0; 2];
                 [2; 0; 0];
               ];
             qc_labels = [[0; 0; 1]; [0; 1; 0]; [1; 0; 0]];
             qq_labels = [[0; 0; 1]; [1; 0; 0]];
           })
    in
    store builder "coupling_metrics" metrics
  end;
  {
    model;
    workspace_nlevel;
    ns_scale;
    phi_scale;
    program = { Ir.ops = List.rev builder.reverse_operations };
  }
