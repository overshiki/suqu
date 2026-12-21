(** Common compilation-target interface implementation. *)

type named_operation = {
  location : Compilation.location option;
  name : string;
  arguments : string list;
}

type named_program = { operations : named_operation list }

type t = {
  target_id : Compilation.isa_id;
  description : string;
  passes : Compilation.pass list;
  resolve : named_program -> Compilation.program;
}

let make ~id ~description ~passes ~resolve =
  {
    target_id = Compilation.isa_id_of_string id;
    description;
    passes;
    resolve;
  }

let id_to_string (target : t) =
  Compilation.isa_id_to_string target.target_id

module type S = sig
  val id : string
  val description : string
  val passes : Compilation.pass list
  val resolve : named_program -> Compilation.program
  val target : t
end
