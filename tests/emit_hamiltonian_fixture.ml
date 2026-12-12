(** Emit an explicit direct-model IR fixture. Numerical golden matrices are
    generated independently by scripts/export_p3_hamiltonian_fixtures.py. *)

let () =
  if Array.length Sys.argv <> 2 then (
    prerr_endline "usage: emit_hamiltonian_fixture <output.ir.json>";
    exit 2);
  let model : Suqu.Hamiltonian.t =
    {
      nlevel = [2; 2];
      charges = [| 0.2; -0.15 |];
      ec = [| [| 0.25; 0.025 |]; [| 0.025; 0.2 |] |];
      el = [| [| 2.0; 0.08 |]; [| 0.08; 1.8 |] |];
      ej = [| [| 60.0; 1.5 |]; [| 1.5; 50.0 |] |];
    }
  in
  let result = Suqu.Hamiltonian.build ~store_intermediates:true model in
  let channel = open_out Sys.argv.(1) in
  Fun.protect
    ~finally:(fun () -> close_out_noerr channel)
    (fun () ->
      output_string channel (Suqu.Ir.to_string result.program);
      output_char channel '\n')
