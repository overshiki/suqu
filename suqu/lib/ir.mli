(** Numerical instruction IR emitted by the OCaml compiler for the C++ engine.

    See [docs/ir-schema.md] for the version 1 numerical contract, including
    complex encoding, units, operator normalization, tensor order, and the
    [nlevel + 8] Eigen-mode workspace policy.

    Real JSON numbers are accepted as complex scalars with zero imaginary part.
    Use [real_matrix] to convert existing real circuit matrices.  Serialization
    uses real-number shorthand when the imaginary part is zero and the explicit
    [{"re": ..., "im": ...}] form for non-real complex scalars. *)

exception Parse_error of string

val version : int

type complex = { re : float; im : float }
type scalar = complex
type matrix = scalar array array
type vector = scalar array

val real : float -> scalar
val imaginary : float -> scalar
val complex : float -> float -> scalar
val real_matrix : float array array -> matrix
val matrix_to_json : matrix -> Yojson.Safe.t
val matrix_of_json : Yojson.Safe.t -> matrix
val scalar_to_json : scalar -> Yojson.Safe.t
val scalar_of_json : Yojson.Safe.t -> scalar

type operator_kind = Number | Phase | Charge | Creation | Annihilation | Identity

type op =
  | Diagonalize of { matrix : matrix }
  | DiagonalizeOperand of { matrix : int }
  | LiteralMatrix of { matrix : matrix }
  | BuildOperator of {
      kind : operator_kind;
      nlevel : int list;
      qubit_index : int;
    }
  | Identity of { nlevel : int list }
  | KroneckerProduct of { operands : int list }
  | Matmul of { operands : int list }
  | Scale of { operand : int; factor : scalar }
  | Add of { operands : int list }
  | Truncate of {
      operand : int;
      old_nlevel : int list;
      new_nlevel : int list;
    }
  | Eigenvectors of { spectrum : int }
  | Eigenvalues of { spectrum : int }
  | Adjoint of { operand : int }
  | Band of { operand : int; offset : int }
  | ApplyMatrix of { operator : int; vector : vector }
  | Evolve of {
      static_hamiltonian : matrix option;      (* literal, or None with static_hamiltonian_operand *)
      static_hamiltonian_operand : int option; (* reference to an earlier matrix *)
      drive_operators : matrix list;           (* literal matrices *)
      drive_operands : int list;               (* references to earlier matrices *)
      drive_samples : scalar list list;
      time_points : float array;
      initial_state : vector option;
      initial_state_operand : int option;      (* reference to an earlier vector *)
      (* Open-system (Lindblad) collapse operators. When present, the engine
         integrates d rho/dt = -i[H,rho] + sum_k (L_k rho L_k^dag - 1/2{L_k^dag L_k, rho})
         starting from rho0 = |psi0><psi0| and returns density matrices. *)
      collapse_operators : matrix list;
      collapse_operands : int list;
    }
  | AnalyzeSpectrum of { spectrum : int }
  | CouplingMetrics of {
      spectrum : int;
      hamiltonian : int;
      nlevel : int list;
      mode_labels : int list list;  (* metric state labels, e.g. [(0,0,0);(0,0,1);...] *)
      qc_labels : int list list;
      qq_labels : int list list;
    }
  | Expectation of {
      state : int;
      operator : int;
    }
  | GateFidelity of {
      static_hamiltonian_operand : int;
      drive_operand : int;
      drive_samples : scalar list;
      time_points : float array;
      basis : vector array;
      basis_operands : int list;
      target_unitary : matrix;
      phase_shift_rad : float;
    }
  | StoreResult of { label : string; operand : int }

type program = { ops : op list }

val validate_program : program -> program
val program_to_json : program -> Yojson.Safe.t
val program_of_json : Yojson.Safe.t -> program
val to_string : program -> string
val of_string : string -> program
