(** P6 noise-decoherence (Z/XY/R) parity with independent references. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P6_NOISE_FIXTURE" with
  | Some p -> p
  | None -> "tests/fixtures/p6_noise_decoherence.json"

module U = Yojson.Safe.Util

let rel_close rel abs_ e a =
  let allowed = abs_ +. rel *. Float.max (Float.abs e) (Float.abs a) in
  assert_bool
    (Printf.sprintf "expected %.15e, got %.15e (err > %.2e)" e a allowed)
    (Float.abs (e -. a) <= allowed)
let test_helpers _ =
  let d = Yojson.Safe.from_file (fixture_path ()) in
  let open Noise_decoherence in
  let h = U.member "helpers" d in
  let rel = U.member "relative" (U.member "tolerance" d) |> U.to_float in
  let ab = U.member "absolute" (U.member "tolerance" d) |> U.to_float in
  let nbar = U.member "nbar" h in
  rel_close rel ab (U.member "expected" nbar |> U.to_float)
    (temp_to_nbar ~temperature:(U.member "temperature" nbar |> U.to_float)
       ~freq:(U.member "freq" nbar |> U.to_float));
  let t2 = U.member "t2sii" h in
  rel_close rel ab (U.member "expected" t2 |> U.to_float)
    (t2sii_double ~temperature:(U.member "temperature" t2 |> U.to_float)
       ~freq:(U.member "freq" t2 |> U.to_float)
       ~resistance:(U.member "resistance" t2 |> U.to_float));
  let sd = U.member "sii_d2s" h in
  rel_close rel ab (U.member "expected" sd |> U.to_float)
    (sii_d2s ~double_sided:(U.member "double_sided" sd |> U.to_float)
       ~freq:(U.member "freq" sd |> U.to_float)
       ~resistance:(U.member "resistance" sd |> U.to_float))

let test_z_noise _ =
  let d = Yojson.Safe.from_file (fixture_path ()) in
  let open Noise_decoherence in
  let z = U.member "z" d in
  let c = U.member "case" z in
  let rel = U.member "relative" (U.member "tolerance" d) |> U.to_float in
  let ab = U.member "absolute" (U.member "tolerance" d) |> U.to_float in
  let tphi1 = z_tphi1
      ~white_noise:(U.member "white_noise" c |> U.to_float)
      ~white_ref_freq:(U.member "white_ref_freq" c |> U.to_float)
      ~sensitivity:(U.member "sensitivity" c |> U.to_float)
      ~couple_term:(U.member "couple_term" c |> U.to_float) in
  rel_close rel ab (U.member "expected_tphi1" z |> U.to_float) tphi1

let test_xy_noise _ =
  let d = Yojson.Safe.from_file (fixture_path ()) in
  let open Noise_decoherence in
  let xy = U.member "xy" d in
  let c = U.member "case" xy in
  let e = U.member "expected" xy in
  let rel = U.member "relative" (U.member "tolerance" d) |> U.to_float in
  let ab = U.member "absolute" (U.member "tolerance" d) |> U.to_float in
  let couple_type = U.member "couple_type" c |> U.to_string in
  let gu, gdn, t1n, _gd, _t1d, _t1 =
    xy_t1 ~white_noise_temperature:(U.member "white_noise_temperature" c |> U.to_float)
      ~qubit_freq:(U.member "qubit_freq" c |> U.to_float)
      ~ej:(U.member "ej" c |> U.to_float) ~ec:(U.member "ec" c |> U.to_float)
      ~couple_term:(Circuit.Coupling (Some (U.member "couple_term" c |> U.to_float)))
      ~couple_type ~line_impedance:(U.member "line_impedance" c |> U.to_float)
  in
  rel_close rel ab (U.member "gamma_up" e |> U.to_float) gu;
  rel_close rel ab (U.member "gamma_down_noise" e |> U.to_float) gdn;
  rel_close rel ab (U.member "t1_noise" e |> U.to_float) t1n

let test_r_noise _ =
  let d = Yojson.Safe.from_file (fixture_path ()) in
  let open Noise_decoherence in
  let r = U.member "r" d in
  let c = U.member "case" r in
  let rel = U.member "relative" (U.member "tolerance" d) |> U.to_float in
  let ab = U.member "absolute" (U.member "tolerance" d) |> U.to_float in
  let tphi = r_tphi ~nbar:(U.member "nbar" c |> U.to_float)
      ~kappa:(U.member "kappa" c |> U.to_float) ~chi:(U.member "chi" c |> U.to_float) in
  rel_close rel ab (U.member "expected_tphi" r |> U.to_float) tphi

let suite =
  "p6_noise_decoherence"
  >::: [
         "helpers" >:: test_helpers;
         "z_noise_dephasing" >:: test_z_noise;
         "xy_noise_relaxation" >:: test_xy_noise;
         "r_noise_readout" >:: test_r_noise;
       ]

let () = run_test_tt_main suite
