(** Shared compilation model: qualified names, exact abstract operations,
    physical operations tagged by instruction-set id, mixed programs,
    compilation passes, and explicit incomplete-compilation errors.

    This layer is independent of IR v1 and of any particular input format.
    Formats provide [program] values with named/abstract operations; passes
    rewrite them into physical operations of a requested target instruction
    set. A program is complete only when no abstract operation remains and
    every physical operation belongs to that target. *)

type isa_id = string
(** Canonical lower-case instruction-set identifier, for example ["qcis"] or
    ["ashn"]. *)

exception Invalid_name of string
exception Invalid_operation of string

val isa_id_of_string : string -> isa_id
val isa_id_to_string : isa_id -> string

type namespace = Abstract | Isa of isa_id
type qualified_name = private {
  namespace : namespace;
  name : string;
}

val make_qualified_name : namespace -> string -> qualified_name
val qualified_name_of_string : string -> qualified_name
(** Parse a qualified name such as ["Abstract.U3"], ["Qcis.X2P"], or
    ["Ashn.B"]. The namespace is matched case-insensitively; instruction-set
    identifiers are normalized to lower case. A bare name is rejected because
    names such as [B] are ambiguous between instruction sets. *)

val qualified_name_to_string : qualified_name -> string
val namespace_to_string : namespace -> string
val equal_qualified_name : qualified_name -> qualified_name -> bool

type location = private {
  file : string option;
  line : int;
  column : int option;
}

val make_location : ?file:string -> ?column:int -> int -> location
val location_to_string : location -> string
val format_location : location option -> string

(** {2 Exact unitary payloads}

    Re-exported from [Linalg], the single source of exact complex-matrix,
    SU(2) and two-qubit KAK/Weyl arithmetic. *)
include module type of Linalg

(** {2 Abstract operations} *)

type abstract_op =
  | Single_qubit of { qubit : string; gate : single_qubit }
  | Two_qubit of { qubits : string * string; gate : two_qubit }
  | Measure of { qubits : string list }
  | Barrier of { qubits : string list }
  | Idle of { qubit : string; duration_ns : float }

val abstract_single_qubit : string -> single_qubit -> abstract_op
val abstract_two_qubit : string * string -> two_qubit -> abstract_op
val abstract_measure : string list -> abstract_op
val abstract_barrier : string list -> abstract_op
val abstract_idle : string -> float -> abstract_op

val abstract_op_name : abstract_op -> qualified_name

(** {2 Physical operations and mixed programs} *)

type parameter_value =
  | Float of float
  | Int of int
  | Bool of bool
  | String of string
  | Float_list of float list
  | String_list of string list

type physical_op = private {
  isa : isa_id;
  name : string;
  targets : string list;
  parameters : (string * parameter_value) list;
}
(** A physical operation is tagged with the instruction set that owns its
    semantics. [targets] and [parameters] are interpreted by that instruction
    set. *)

val make_physical_op :
  isa:isa_id ->
  name:string ->
  targets:string list ->
  ?parameters:(string * parameter_value) list ->
  unit ->
  physical_op
val physical_op_name : physical_op -> qualified_name

type operation =
  | Abstract of abstract_op
  | Physical of physical_op

type located_operation = {
  location : location option;
  operation : operation;
}

val located_abstract : ?location:location -> abstract_op -> located_operation
val located_physical : ?location:location -> physical_op -> located_operation

type program = private { operations : located_operation list }

val empty_program : program
val make_program : located_operation list -> program
val validate_program : program -> unit
(** Raises [Invalid_name], [Invalid_unitary], or [Invalid_operation]. *)

val operation_name : operation -> qualified_name
val operation_isa : operation -> isa_id option

(** {2 Compilation passes and completion} *)

type pass_result = {
  program : program;
  rewritten : int;
  notes : string list;
}

val make_pass_result : ?rewritten:int -> ?notes:string list -> program -> pass_result

type pass = {
  name : string;
  target : isa_id option;
      (** [None] for a shared/abstract pass, [Some isa] for a pass that only
          applies when compiling to [isa]. *)
  run : program -> pass_result;
}

val pass_applies_to_target : pass -> target:isa_id -> bool
val run_pass : pass -> target:isa_id -> program -> pass_result

type unresolved_reason = Remaining_abstract | Foreign_physical of isa_id

type unresolved = {
  operation : operation;
  location : location option;
  reason : unresolved_reason;
}

type incomplete = {
  target : isa_id;
  passes : string list;
  remaining : unresolved list;
}

exception Incomplete_compilation of incomplete

val check_complete :
  target:isa_id -> ?passes:string list -> program -> (program, incomplete) result

val require_complete :
  target:isa_id -> ?passes:string list -> program -> program

val incomplete_message : incomplete -> string

val run_passes : target:isa_id -> passes:pass list -> program -> program
(** Apply every applicable pass in the given list order, validating the
    program after each pass, then require completion. The list is the explicit
    schedule (targets own their ordered [passes]); there is no inferred
    dependency ordering. Raises [Incomplete_compilation] when any abstract or
    foreign physical operation remains. *)
