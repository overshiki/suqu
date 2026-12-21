(** AshN compilation target adapter.

    Named-program parsing for AshN is intentionally not invented here yet;
    abstract programs enter through target-independent formats such as
    [suqu-json]. Empty named programs resolve to an empty mixed circuit. *)

let id = "ashn"
let description = "AshN effective exchange/drive instruction set"

let resolve (named : Target.named_program) =
  match named.operations with
  | [] -> Compilation.make_program []
  | _ ->
      Frontend.input_error
        "AshN named-format resolution is not implemented yet; use an \
         abstract format such as suqu-json or the AshN instruction API"

let passes : Compilation.pass list =
  [ Ashn_b_synth.pass; Ashn_single_qubit.pass ]

let target =
  Target.make ~id ~description ~passes ~resolve
