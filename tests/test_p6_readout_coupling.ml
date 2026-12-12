(** P6 readout-coupling parity with independent references. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P6_READOUT_FIXTURE" with
  | Some p -> p
  | None -> "tests/fixtures/p6_readout_coupling.json"

module U = Yojson.Safe.Util

let rel_close rel abs_ e a =
  let allowed = abs_ +. rel *. Float.max (Float.abs e) (Float.abs a) in
  assert_bool
    (Printf.sprintf "expected %.12e, got %.12e" e a)
    (Float.abs (e -. a) <= allowed)

let tolerance d =
  let t = U.member "tolerance" d in
  (U.member "relative" t |> U.to_float, U.member "absolute" t |> U.to_float)

let test_grounded _ =
  let d = Yojson.Safe.from_file (fixture_path ()) in
  let open Noise_decoherence in
  let rel, ab = tolerance d in
  let g = U.member "grounded" d in
  let c = U.member "case" g in
  let actual = grounded_readout_coupling
      ~qubit_freq:(U.member "qubit_freq" c |> U.to_float)
      ~readout_freq:(U.member "readout_freq" c |> U.to_float)
      ~ec_2pi_ghz:(U.member "ec_2pi_ghz" c |> U.to_float)
      ~couple_capacitance:(U.member "couple_capacitance" c |> U.to_float) in
  rel_close rel ab (U.member "expected_g" g |> U.to_float) actual;
  rel_close rel ab (U.member "expected_mhz" g |> U.to_float) (actual /. 1e6 /. 2.0 /. pi)

let test_floating _ =
  let d = Yojson.Safe.from_file (fixture_path ()) in
  let open Noise_decoherence in
  let rel, ab = tolerance d in
  let f = U.member "floating" d in
  let c = U.member "case" f in
  let qr = U.member "qrcouple" c |> U.to_list in
  let cqr1 = List.nth qr 0 |> U.to_float and cqr2 = List.nth qr 1 |> U.to_float in
  let actual = readout_coupling
      ~qubit_freq:(U.member "qubit_freq" c |> U.to_float)
      ~readout_freq:(U.member "readout_freq" c |> U.to_float)
      ~ec_2pi_ghz:(U.member "ec_2pi_ghz" c |> U.to_float)
      ~maxwell_capac_i:(U.member "maxwell_capac_i" c |> U.to_float)
      ~maxwell_capac_j:(U.member "maxwell_capac_j" c |> U.to_float)
      ~c_ij:(U.member "c_ij" c |> U.to_float)
      ~c_ji:(U.member "c_ji" c |> U.to_float)
      ~qrcouple:(cqr1, cqr2) in
  rel_close rel ab (U.member "expected_g" f |> U.to_float) actual;
  rel_close rel ab (U.member "expected_mhz" f |> U.to_float) (actual /. 1e6 /. 2.0 /. pi)

let suite =
  "p6_readout_coupling"
  >::: [ "grounded" >:: test_grounded; "floating" >:: test_floating ]

let () = run_test_tt_main suite
