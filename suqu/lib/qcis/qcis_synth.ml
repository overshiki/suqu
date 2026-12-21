(* QCIS target synthesis pass: reduces every abstract gate to exact native
   QCIS operations.
   - Single-qubit SU(2)/U3 uses the ideal native-pulse convention
     exp(+i*angle/2*(sin phi X + cos phi Y)) with X/X2P/X2M/Y/Y2P/Y2M pulses
     and an explicit drive-phase parameter per pulse.
   - Two-qubit Weil/Kak/Matrix4 uses KAK local factors plus exact Weyl
     synthesis as XX/YY/ZZ steps; each ZZ step is H - CZ - RX - CZ - H, so one
     generic SU(4) becomes a fixed pattern of six calibrated CZ coupler ops
     interleaved with single-qubit pulses.
   - Barriers, idles and the terminal measurement are emitted as qcis physical
     operations.  Abstract cross-target operations are rejected rather than
     approximated.
   - [of_compilation_program] additionally turns accumulated drive-phase
     changes into [Pulse_schedule.virtual_z_op] insertions and resets virtual
     Z to zero at the end (before terminal measurement). *)

open Compilation

type pulse = { gate : Qcis.gate; phase_rad : float }

let pi = Float.pi

let c = complex
let scale_complex = matrix_scale
let normalize_u2 = su2_of_unitary
let matrix_identity2 = matrix_identity 2
let iunit = complex_i

(* Ideal native pulse matrix exp(i angle/2 * (sin(phi) X + cos(phi) Y)).
   This is the compilation convention, not the calibrated physical P96 pulse,
   whose actual matrix depends on the calibration envelope. *)
let native_pulse_matrix (gate : Qcis.gate) ~phase_rad =
  let angle =
    match gate with
    | Qcis.X | Qcis.Y -> pi
    | Qcis.X2P | Qcis.X2M | Qcis.Y2P | Qcis.Y2M -> pi /. 2.0
  in
  let phi = phase_rad in
  let axis =
    matrix_add (scale_complex (c (sin phi) 0.0) pauli_x)
      (scale_complex (c (cos phi) 0.0) pauli_y)
  in
  let half = angle /. 2.0 in
  matrix_add
    (scale_complex (c (cos half) 0.0) matrix_identity2)
    (scale_complex iunit (scale_complex (c (sin half) 0.0) axis))

(* Euler-style synthesis of an arbitrary 2x2 unitary into exactly three native
   pulses X2P-X-X2P with x/y axes selected by their drive phases. *)
let pulses_of_unitary (matrix : matrix) : pulse list =
  let su2 = normalize_u2 matrix in
  let m = su2_to_matrix su2 in
  let u00 = m.(0).(0) and u01 = m.(0).(1)
  and u10 = m.(1).(0) and u11 = m.(1).(1) in
  let w = (u00.re +. u11.re) /. 2.0 in
  let zc = (u00.im -. u11.im) /. 2.0 in
  let xc = (u01.im +. u10.im) /. 2.0 in
  let yc = (u01.re -. u10.re) /. 2.0 in
  let cos_b_abs = sqrt (max 0.0 ((w *. w) +. (zc *. zc))) in
  let sin_b_abs = sqrt (max 0.0 ((xc *. xc) +. (yc *. yc))) in
  let cos_b = if cos_b_abs < 1e-15 then 0.0 else min 1.0 cos_b_abs in
  let sin_b = if sin_b_abs < 1e-15 then 0.0 else min 1.0 sin_b_abs in
  let beta = atan2 sin_b cos_b in
  let alpha = if sin_b < 1e-14 then 0.0 else atan2 (-.yc) xc in
  let gamma = if cos_b < 1e-14 then 0.0 else atan2 (-.zc) (-.w) in
  let p1 = wrap_phase (alpha -. gamma) in
  let p2 = wrap_phase (alpha +. beta) in
  let p3 = wrap_phase (alpha +. gamma) in
  [
    { gate = Qcis.X2P; phase_rad = p1 };
    { gate = Qcis.X; phase_rad = p2 };
    { gate = Qcis.X2P; phase_rad = p3 };
  ]

let synthesize_single gate =
  pulses_of_unitary (single_qubit_matrix gate)

(* Pauli interaction exponentials and their CZ-based decompositions. *)
let zz_steps theta =
  let h = hadamard in
  let rx = exp_i_pauli pauli_x theta in
  [
    `Local (1, h);
    `Cz;
    `Local (1, rx);
    `Cz;
    `Local (1, h);
  ]

let xx_steps theta =
  let h = hadamard in
  let outer = [ `Local (0, h); `Local (1, h) ] in
  outer @ zz_steps theta @ outer

let yy_steps theta =
  let v = matrix_mul phase_s hadamard in
  let vdag = matrix_conj_transpose v in
  let outer_right = [ `Local (0, vdag); `Local (1, vdag) ] in
  let outer_left = [ `Local (0, v); `Local (1, v) ] in
  outer_right @ zz_steps theta @ outer_left

(* Exact Weyl canonical gate synthesis as XX(a) * YY(b) * ZZ(c); the ZZ
   segment contains the six CZ steps. *)
let uw_steps a b cc = xx_steps a @ yy_steps b @ zz_steps cc

(* KAK local factors + Weyl core synthesis for a generic two-qubit gate.
   Used by tests/helpers; the [pass] duplicates the step emission inline so
   it can preserve source locations and barriers. *)
let synthesize_two_qubit ~left ~right gate =
  let kak = Kak.decompose (two_qubit_matrix gate) in
  let k1 = su2_to_matrix kak.k1 and k2 = su2_to_matrix kak.k2 in
  let k3 = su2_to_matrix kak.k3 and k4 = su2_to_matrix kak.k4 in
  let steps =
    [ `Local (0, k3); `Local (1, k4) ]
    @ uw_steps kak.weyl.a kak.weyl.b kak.weyl.c
    @ [ `Local (0, k1); `Local (1, k2) ]
  in
  let qubit_of index = if index = 0 then left else right in
  List.concat_map
    (function
      | `Cz ->
          [
            make_physical_op ~isa:"qcis" ~name:"CZ" ~targets:[ left; right ] ();
          ]
      | `Local (index, matrix) ->
          let qubit = qubit_of index in
          List.map
            (fun (pulse : pulse) ->
              make_physical_op ~isa:"qcis"
                ~name:(Qcis.gate_name pulse.gate)
                ~targets:[ qubit ]
                ~parameters:[ ("drive_phase_rad", Float pulse.phase_rad) ]
                ())
            (pulses_of_unitary matrix))
    steps

let input_error_with_location location fmt =
  Printf.ksprintf
    (fun message ->
      let prefix =
        match location with
        | Some (location : location) -> Compilation.location_to_string location ^ ": "
        | None -> ""
      in
      raise (Frontend.Input_error (prefix ^ message)))
    fmt

let require_qcis_qubit ~location name =
  if not (Qcis.is_qubit name) then
    input_error_with_location location
      "QCIS target cannot realize qubit %S (QCIS qubits must be named Q...)" name

(* Pipeline pass registration and rewrite loop.  It is target-tagged "qcis"
   and rewrites the abstract gate set; already-physical operations pass
   through, and each synthesized pulse is followed by a single-qubit barrier
   so the scheduler places pulses sequentially on that qubit. *)
let pass =
  {
    Compilation.name = "qcis-synthesis";
    target = Some "qcis";
    run =
      (fun (program : Compilation.program) ->
        let operations = program.operations in
        let has_abstract =
          List.exists
            (fun (located : Compilation.located_operation) ->
              match located.operation with
              | Compilation.Abstract _ -> true
              | Compilation.Physical _ -> false)
            operations
        in
        if not has_abstract then
          Compilation.make_pass_result ~rewritten:0 program
        else begin
          let output = ref [] in
          let line_counter = ref 0 in
          let rewritten = ref 0 in
          let measurement_seen = ref false in
          let emit physical =
            incr line_counter;
            output :=
              Compilation.located_physical
                ~location:(Compilation.make_location !line_counter)
                physical
              :: !output
          in
          let emit_with_location location physical =
            incr line_counter;
            output :=
              (match location with
              | Some loc -> Compilation.located_physical ~location:loc physical
              | None ->
                  Compilation.located_physical
                    ~location:(Compilation.make_location !line_counter)
                    physical)
              :: !output
          in
          let emit_barrier targets =
            let targets =
              match targets with
              | first :: _ -> [ first ]
              | [] -> []
            in
            if targets <> [] then
              emit (make_physical_op ~isa:"qcis" ~name:"B" ~targets ())
          in
          let emit_pulse ~location ~qubit (pulse : pulse) =
            emit_with_location location
              (make_physical_op ~isa:"qcis"
                 ~name:(Qcis.gate_name pulse.gate)
                 ~targets:[ qubit ]
                 ~parameters:[ ("drive_phase_rad", Float pulse.phase_rad) ]
                 ())
          in
          let emit_local_gate ~location ~qubit matrix =
            List.iter
              (fun pulse ->
                emit_pulse ~location ~qubit pulse;
                emit_barrier [ qubit ])
              (pulses_of_unitary matrix)
          in
          let emit_cz ~location ~left ~right =
            emit_with_location location
              (make_physical_op ~isa:"qcis" ~name:"CZ" ~targets:[ left; right ] ());
            emit_barrier [ left; right ]
          in
          List.iter
            (fun (located : Compilation.located_operation) ->
              if !measurement_seen then
                (match located.operation with
                | Compilation.Abstract (Compilation.Measure _) ->
                    input_error_with_location located.location
                      "QCIS target allows at most one terminal measurement"
                | _ ->
                    input_error_with_location located.location
                      "QCIS target requires measurement to be the final operation");
              match located.operation with
              | Compilation.Physical _ ->
                  output := located :: !output
              | Compilation.Abstract operation -> (
                  incr rewritten;
                  match operation with
                  | Compilation.Single_qubit { qubit; gate } ->
                      require_qcis_qubit ~location:located.location qubit;
                      List.iter
                        (fun pulse ->
                          emit_pulse ~location:located.location ~qubit pulse;
                          emit_barrier [ qubit ])
                        (synthesize_single gate)
                  | Compilation.Two_qubit { qubits = (left, right); gate } ->
                      require_qcis_qubit ~location:located.location left;
                      require_qcis_qubit ~location:located.location right;
                      let steps =
                        let kak = Kak.decompose (two_qubit_matrix gate) in
                        let k1 = su2_to_matrix kak.k1
                        and k2 = su2_to_matrix kak.k2 in
                        let k3 = su2_to_matrix kak.k3
                        and k4 = su2_to_matrix kak.k4 in
                        [ `Local (0, k3); `Local (1, k4) ]
                        @ uw_steps kak.weyl.a kak.weyl.b kak.weyl.c
                        @ [ `Local (0, k1); `Local (1, k2) ]
                      in
                      List.iter
                        (function
                          | `Cz ->
                              emit_cz ~location:located.location ~left ~right
                          | `Local (index, matrix) ->
                              let qubit = if index = 0 then left else right in
                              emit_local_gate ~location:located.location ~qubit
                                matrix)
                        steps
                  | Compilation.Barrier { qubits } ->
                      if qubits = [] then
                        input_error_with_location located.location
                          "QCIS target cannot realize an empty barrier";
                      List.iter
                        (require_qcis_qubit ~location:located.location)
                        qubits;
                      emit_with_location located.location
                        (make_physical_op ~isa:"qcis" ~name:"B"
                           ~targets:qubits ())
                  | Compilation.Idle { qubit; duration_ns } ->
                      require_qcis_qubit ~location:located.location qubit;
                      if not (Float.is_finite duration_ns && duration_ns > 0.0) then
                        input_error_with_location located.location
                          "QCIS idle duration must be positive and finite";
                      emit_with_location located.location
                        (make_physical_op ~isa:"qcis" ~name:"I"
                           ~targets:[ qubit ]
                           ~parameters:[ ("duration_ns", Float duration_ns) ]
                           ());
                      emit_barrier [ qubit ]
                  | Compilation.Measure { qubits } ->
                      if qubits = [] then
                        input_error_with_location located.location
                          "QCIS measurement requires at least one qubit";
                      List.iter
                        (require_qcis_qubit ~location:located.location)
                        qubits;
                      let seen = Hashtbl.create 4 in
                      List.iter
                        (fun qubit ->
                          if Hashtbl.mem seen qubit then
                            input_error_with_location located.location
                              "QCIS measurement names qubit %S more than once"
                              qubit;
                          Hashtbl.add seen qubit ())
                        qubits;
                      emit_with_location located.location
                        (make_physical_op ~isa:"qcis" ~name:"M"
                           ~targets:qubits ());
                      measurement_seen := true))
            operations;
          Compilation.make_pass_result ~rewritten:!rewritten
            (Compilation.make_program (List.rev !output))
        end);
  }

(* Convert a completed qcis physical program into the typed QCIS program plus
   virtual-Z insertions.  Pair-target CZ operations are resolved to a
   calibrated coupler via [find_coupler]; per-qubit drive_phase parameters are
   converted to virtual-Z deltas relative to the accumulated phase, and any
   remaining rotation is reset after the final instruction. *)
let of_compilation_program ?find_coupler (program : Compilation.program) =
  let completed = Compilation.require_complete ~target:"qcis" program in
  let transformed =
    List.map
      (fun (located : Compilation.located_operation) ->
        match located.operation with
        | Compilation.Abstract _ ->
            invalid_arg "Qcis_synth.of_compilation_program: abstract operation remains"
        | Compilation.Physical physical ->
            if
              String.equal physical.name "CZ"
              && List.length physical.targets = 2
            then begin
              let left = List.nth physical.targets 0
              and right = List.nth physical.targets 1 in
              let line = match located.location with Some l -> l.line | None -> 1 in
              let coupler =
                match find_coupler with
                | None ->
                    raise
                      (Frontend.Input_error
                         (Printf.sprintf
                            "QCIS line %d: CZ on qubit pair (%s, %s) requires a calibrated coupler"
                            line left right))
                | Some find -> (
                    match find left right with
                    | Some coupler -> coupler
                    | None ->
                        raise
                          (Frontend.Input_error
                             (Printf.sprintf
                                "QCIS line %d: no calibrated coupler connects %s and %s"
                                line left right)))
              in
              let physical' =
                make_physical_op ~isa:"qcis" ~name:"CZ" ~targets:[ coupler ] ()
              in
              Compilation.located_physical ?location:located.location physical'
            end
            else located)
      completed.operations
  in
  let transformed_program = Compilation.make_program transformed in
  let qcis_program = Qcis.of_compilation_program transformed_program in
  let accumulated = Hashtbl.create 8 in
  let qubit_order = ref [] in
  let touch qubit =
    if not (Hashtbl.mem accumulated qubit) then begin
      Hashtbl.add accumulated qubit 0.0;
      qubit_order := qubit :: !qubit_order
    end
  in
  let virtual_z_ops = ref [] in
  List.iteri
    (fun index (located : Compilation.located_operation) ->
      match located.operation with
      | Compilation.Abstract _ -> ()
      | Compilation.Physical physical ->
          let name = physical.name in
          let targets = physical.targets in
          let parameters = physical.parameters in
          (match Qcis.gate_of_string name with
          | Some _gate -> (
              match targets with
              | [ qubit ] ->
                  touch qubit;
                  let current = Hashtbl.find accumulated qubit in
                  (match List.assoc_opt "drive_phase_rad" parameters with
                  | Some (Compilation.Float target_phase) ->
                      let delta = target_phase -. current in
                      if Float.abs delta > 1e-14 then
                        virtual_z_ops :=
                          {
                            Pulse_schedule.at_instruction_index = index;
                            qubit;
                            radians = delta;
                          }
                          :: !virtual_z_ops;
                      Hashtbl.replace accumulated qubit target_phase
                  | _ -> ())
              | _ -> ())
          | None -> ()))
    completed.operations;
  let ordered = ref (List.rev !virtual_z_ops) in
  List.iter
    (fun qubit ->
      let current = Hashtbl.find accumulated qubit in
      if Float.abs current > 1e-14 then
        let reset =
          {
            Pulse_schedule.at_instruction_index =
              List.length qcis_program.instructions;
            qubit;
            radians = -.current;
          }
        in
        ordered := !ordered @ [ reset ])
    (List.rev !qubit_order);
  (qcis_program, !ordered)
