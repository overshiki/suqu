(** QCIS compilation target adapter. *)

let id = "qcis"
let description = "QCIS v1 native instruction set"

let location_line = function
  | Some (location : Compilation.location) -> location.line
  | None -> 1

let named_program_of_qcis_format (program : Qcis_format.program) =
  {
    Target.operations =
      List.map
        (fun (operation : Qcis_format.operation) ->
          {
            Target.location = Some (Compilation.make_location operation.line);
            name = operation.name;
            arguments = operation.arguments;
          })
        program.operations;
  }

let qcis_format_of_named_program (program : Target.named_program) =
  {
    Qcis_format.operations =
      List.map
        (fun (operation : Target.named_operation) ->
          {
            Qcis_format.line = location_line operation.location;
            name = operation.name;
            arguments = operation.arguments;
          })
        program.operations;
  }

let resolve named =
  let raw = qcis_format_of_named_program named in
  let program = Qcis.resolve raw in
  Qcis.to_compilation_program program

let passes = [ Qcis_synth.pass ]

let target =
  Target.make ~id ~description ~passes ~resolve
