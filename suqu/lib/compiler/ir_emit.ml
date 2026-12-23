(** Shared IR v1 emission helpers for the instruction-set lowerings.

    The builder is imperative: each [add_op] returns the operation's slot
    index so later operations can refer back to it.  All helpers emit only
    existing IR v1 operations; no lowering-specific numeric convention lives
    here. *)

type builder = { mutable ops_rev : Ir.op list; mutable count : int }

let make_builder () = { ops_rev = []; count = 0 }

let add_op builder operation =
  let index = builder.count in
  builder.ops_rev <- operation :: builder.ops_rev;
  builder.count <- index + 1;
  index

let append_program builder (program : Ir.program) =
  List.iter (fun operation -> ignore (add_op builder operation)) program.Ir.ops

let count builder = builder.count

let program_of_builder builder = { Ir.ops = List.rev builder.ops_rev }

let scale_op builder operand factor =
  add_op builder (Ir.Scale { operand; factor })

let real_scale builder operand factor =
  scale_op builder operand (Ir.real factor)

let matmul builder operands = add_op builder (Ir.Matmul { operands })

let add_many builder operands = add_op builder (Ir.Add { operands })

let literal_matrix builder matrix =
  add_op builder (Ir.LiteralMatrix { matrix })

let identity_matrix ~dim =
  Array.init dim (fun row ->
      Array.init dim (fun column ->
          Ir.real (if row = column then 1.0 else 0.0)))

let projector_matrix ~dim ~level =
  Array.init dim (fun row ->
      Array.init dim (fun column ->
          Ir.real (if row = level && column = level then 1.0 else 0.0)))

let e0_vector ~dim =
  Array.init dim (fun index -> Ir.real (if index = 0 then 1.0 else 0.0))

let apply_e0 builder ~operator ~dim =
  add_op builder (Ir.ApplyMatrix { operator; vector = e0_vector ~dim })

let real_samples values = Array.to_list (Array.map Ir.real values)

let scalar_samples values = Array.to_list values

let store_result builder ~label ~operand =
  add_op builder (Ir.StoreResult { label; operand })

let expectation builder ~state ~operator =
  add_op builder (Ir.Expectation { state; operator })

let store_expectation builder ~state ~operator ~label =
  let expectation_index = expectation builder ~state ~operator in
  store_result builder ~label ~operand:expectation_index

let evolve_op ?static_hamiltonian ?static_hamiltonian_operand ?drive_operators
    ?drive_operands ?collapse_operators ?collapse_operands ~drive_samples
    ~time_points ?initial_state ?initial_state_operand () =
  Ir.Evolve
    {
      static_hamiltonian;
      static_hamiltonian_operand;
      drive_operators = Option.value drive_operators ~default:[];
      drive_operands = Option.value drive_operands ~default:[];
      drive_samples;
      time_points;
      initial_state;
      initial_state_operand;
      collapse_operators = Option.value collapse_operators ~default:[];
      collapse_operands = Option.value collapse_operands ~default:[];
    }

let channel_label ~qubit channel = qubit ^ "|" ^ channel

let measurement_label ~qubit ~bit =
  Printf.sprintf "measurement_%s_%d" qubit bit

let measurement_outcome_label ~qubits ~bits =
  match qubits with
  | [ qubit ] -> measurement_label ~qubit ~bit:(if bits = "1" then 1 else 0)
  | _ -> Printf.sprintf "measurement_%s_%s" (String.concat "_" qubits) bits

let bitstring_of_int ~width value =
  String.init width (fun position ->
      let bit = (value lsr (width - 1 - position)) land 1 in
      if bit = 1 then '1' else '0')
