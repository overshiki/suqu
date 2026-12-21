(** AshN v1 instruction set and target resolver.

    This module is completely independent of QCIS: it owns the AshN physical
    instruction vocabulary and legality rules, converts AshN programs to and
    from the format-neutral [Compilation] mixed-circuit representation, and
    knows nothing about QCIS names, QCIS calibration fields, or QCIS gates.

    Native AshN operations:
    - [Ashn.PiHalf] / [Ashn.Pi]: calibrated single-qubit microwave pulses with
      an explicit drive phase in radians.  Amplitude, envelope shape and
      duration come from the qubit calibration entry; the phase is applied to
      the drive (after adding any accumulated virtual-Z).
    - [Ashn.B]: the calibrated B point two-qubit pulse on an ordered pair
      [(q0, q1)] (tensor order q0 left, q1 right).  Its calibrated controls
      come from the pair calibration and must satisfy the AshN model B point.
    - [Ashn.AshN]: parameterized native AshN two-qubit pulse on an ordered
      pair with controls [(Omega1, Omega2, Delta, tau)].  When [controls] is
      [None], the pair's calibrated default AshN profile is used; the
      exchange coupling [g] always comes from the pair calibration.
    - [Idle], [Barrier] and terminal [Measure] follow the same scheduling
      conventions as other targets, but are AshN-owned operations.

    Units: control fields ending in [_over_2pi_ghz] are cyclic frequencies
    (Omega/(2*pi) or g/(2*pi) in GHz).  The effective Hamiltonian model
    converts them with [Ashn_model.angular_from_cyclic_ghz] to angular
    2*pi*GHz (rad/ns); [duration_ns] is nanoseconds. *)

type single_qubit_gate = PiHalf | Pi

type controls = {
  omega1_over_2pi_ghz : float;
  omega2_over_2pi_ghz : float;
  detuning_over_2pi_ghz : float;
  duration_ns : float;
}
(** Native two-qubit AshN control point in cyclic GHz and ns.  Signed drive
    amplitudes and detuning are allowed; duration must be positive. *)

type barrier = { line : int; targets : string list }

type instruction =
  | Single of {
      line : int;
      gate : single_qubit_gate;
      qubit : string;
      phase_rad : float;
    }
  | B of { line : int; qubits : string * string }
  | AshN of {
      line : int;
      qubits : string * string;
      controls : controls option;
    }
  | Idle of { line : int; qubit : string; duration_ns : float }
  | Measure of { line : int; qubits : string list }
  | Barrier of barrier

type block = {
  instructions : instruction list;
  barrier : barrier option;
}

type program = {
  instructions : instruction list;
  blocks : block list;
}

val single_gate_name : single_qubit_gate -> string
val single_gate_of_string : string -> single_qubit_gate option
val is_valid_target_name : string -> bool
(** True for non-empty ASCII identifier tokens [A-Za-z0-9_]+; AshN does not
    impose QCIS [Qnn]/[Gnn] naming rules on its own targets. *)

val validate_controls : line:int -> controls -> unit
(** Validate finite control parameters and a positive finite duration. *)

val validate_instruction : instruction -> unit
val validate_program : program -> unit
(** Enforce target-name syntax, pair distinctness, idle duration, and the
    terminal-measurement rule (one Measure, nothing gate-like after it). *)

val build_blocks : instruction list -> block list
val make_program : instruction list -> program
val program_of_blocks : block list -> program
(** [program_of_blocks] flattens validated blocks and validates the result. *)

(** {2 Phases and virtual-Z} *)

val drive_phase_rad : float -> virtual_z_rad:float -> float
(** Effective physical drive phase = instruction phase + accumulated virtual-Z,
    both finite and in radians. *)

val measurement_basis_rad : virtual_z_rad:float -> float
(** Bases rotation recorded for terminal measurement (same convention as
    other targets: accumulated virtual-Z is undone in the readout basis). *)

(** {2 Compilation bridge} *)

val physical_of_instruction : instruction -> Compilation.located_operation
val instruction_of_physical : Compilation.located_operation -> instruction
(** Decode a completed [ashn] physical operation; abstract operations and
    physical operations from other ISAs are rejected. *)

val to_compilation_program : program -> Compilation.program
val of_compilation_program : Compilation.program -> program
(** Require complete compilation to [ashn], decode, rebuild blocks and
    validate the typed program. *)
