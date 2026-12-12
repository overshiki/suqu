(** P6 dephasing-model parity against independent exact-PSD references. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P6_DEPhasing" with
  | Some p -> p
  | None -> "tests/fixtures/p6_dephasing.json"

let open_json path = Yojson.Safe.from_file path
module U = Yojson.Safe.Util

let assert_float_equal ~eps expected actual =
  assert_bool
    (Printf.sprintf "expected %g, got %g" expected actual)
    (Float.abs (expected -. actual) <= eps *. (1.0 +. Float.abs expected))

let test_dephasing_fixture _ =
  let d = open_json (fixture_path ()) in
  let open Decoherence in
  let f_min = U.member "frequency_range" d |> U.index 0 |> U.to_float in
  let f_max = U.member "frequency_range" d |> U.index 1 |> U.to_float in
  let a = U.member "a" (U.member "psd" d) |> U.to_float in
  let b = U.member "b" (U.member "psd" d) |> U.to_float in
  let tol = U.member "tolerance" d in
  let rel_tol = U.member "relative" tol |> U.to_float in
  let abs_tol = U.member "absolute" tol |> U.to_float in
  let psd = psd_one_over_f ~a ~b in
  let n = 40001 in
  let freqs = Array.init n (fun i ->
      exp (log f_min +. (log f_max -. log f_min) *. float_of_int i /. float_of_int (n - 1))) in
  let experiments = [ ("ramsey", Ramsey); ("echo", Spin_echo); ("cpmg3", Cpmg 3) ] in
  let taus = U.member "taus" d |> U.to_list |> List.map U.to_float in
  List.iter
    (fun (name, experiment) ->
      let expected = U.member name (U.member "dfactors" d) |> U.to_list |> List.map U.to_float in
      List.iter2
        (fun tau exp_val ->
          let got = dephase_integral ~psd ~experiment ~tau ~len_pi:100e-9 freqs in
          let err = Float.abs (got -. exp_val) in
          let allowed = abs_tol +. rel_tol *. Float.max (Float.abs exp_val) (Float.abs got) in
          assert_bool
            (Printf.sprintf "%s tau=%g: exp %.10e got %.10e (err %.2e > %.2e)"
               name tau exp_val got err allowed)
            (err <= allowed))
        taus expected)
    experiments

let test_transfer_and_psd_spots _ =
  let d = open_json (fixture_path ()) in
  let open Decoherence in
  let spot = U.member "transfer_spot" d in
  let freqs = U.member "frequencies" spot |> U.to_list |> List.map U.to_float |> Array.of_list in
  let tau = U.member "tau" spot |> U.to_float in
  let check name fn =
    let expected = U.member name spot |> U.to_list |> List.map U.to_float in
    Array.iteri (fun i f -> assert_float_equal ~eps:1e-12 (List.nth expected i) (fn f)) freqs
  in
  check "ramsey" (ramsey_transfer ~tau);
  check "echo" (echo_transfer ~tau);
  check "cpmg3" (fun f -> cpmg_transfer ~tau ~n:3 ~len_pi:100e-9 f);
  let a = U.member "a" (U.member "psd" d) |> U.to_float in
  let b = U.member "b" (U.member "psd" d) |> U.to_float in
  let psd_vals = U.member "values" (U.member "psd_spot" d) |> U.to_list |> List.map U.to_float in
  let psd_freqs = U.member "frequencies" (U.member "psd_spot" d) |> U.to_list |> List.map U.to_float in
  List.iter2 (fun f exp -> assert_float_equal ~eps:1e-9 exp (psd_one_over_f ~a ~b f)) psd_freqs psd_vals

let test_white_ramsey_analytic _ =
  (* For white noise S and a Ramsey filter, int S|F|^2 df = S*tau (since
     int sinc^2 = 1). So decay(tau) = exp(-S*(2*sens)^2*tau/2), and
     tphi = ln(e) / (S*(2*sens)^2/2) = 2 / (S*(2*sens)^2). This closed form is
     an independent analytic check of the integration + tphi extraction. *)
  let open Decoherence in
  let s = 1e-7 and sens = 1e6 in
  let psd = psd_white ~b:s in
  let freqs = Array.init 20001 (fun i -> 10.0 ** (1.0 +. 11.0 *. float_of_int i /. 20000.0)) in
  let tau = 1e-5 in
  let integral = dephase_integral ~psd ~experiment:Ramsey ~tau ~len_pi:100e-9 freqs in
  (* Positive-frequency integral: int_0^inf sinc^2(f tau) df = 1/(2 tau),
     so int S|F|^2 df = S * tau^2 * 1/(2 tau) = S*tau/2. *)
  assert_float_equal ~eps:2e-3 (s *. tau /. 2.0) integral;
  let decay = dephase_decay ~psd ~sensitivity:sens ~experiment:Ramsey ~len_pi:100e-9
      ~freqs [| tau |] in
  assert_float_equal ~eps:2e-3 (exp (-.(s *. tau /. 2.0) *. (2.0 *. sens) ** 2.0 /. 2.0)) decay.(0);
  (* decay = exp(-S*sens^2*tau); tphi satisfies S*sens^2*tphi = 1. *)
  let analytic_tphi = 1.0 /. (s *. sens *. sens) in
  let delays = Array.init 400 (fun i -> float_of_int (i + 1) *. 1e-7) in
  let curve = dephase_decay ~psd ~sensitivity:sens ~experiment:Ramsey ~len_pi:100e-9 ~freqs delays in
  let tphi = tphi_from_decay ~delays ~decay:curve in
  assert_float_equal ~eps:5e-2 analytic_tphi tphi

let suite =
  "p6_decoherence"
  >::: [
         "dephasing_fixture" >:: test_dephasing_fixture;
         "transfer_and_psd_spots" >:: test_transfer_and_psd_spots;
         "white_ramsey_analytic" >:: test_white_ramsey_analytic;
       ]

let () = run_test_tt_main suite
