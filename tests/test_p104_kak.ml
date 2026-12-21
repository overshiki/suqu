open OUnit2
open Suqu
open Compilation

let fixture () =
  match Sys.getenv_opt "SUQU_P104_KAK_FIXTURE" with
  | Some path -> Yojson.Safe.from_file path
  | None -> assert_failure "SUQU_P104_KAK_FIXTURE is not set"

let complex_of_json = function
  | `Assoc fields ->
      let re =
        match List.assoc_opt "re" fields with
        | Some (`Float x) -> x
        | Some (`Int x) -> float_of_int x
        | _ -> assert_failure "complex matrix entry is missing re"
      in
      let im =
        match List.assoc_opt "im" fields with
        | Some (`Float x) -> x
        | Some (`Int x) -> float_of_int x
        | _ -> assert_failure "complex matrix entry is missing im"
      in
      Compilation.complex re im
  | _ -> assert_failure "expected complex object"

let matrix_of_json = function
  | `List rows ->
      Array.of_list
        (List.map
           (function
             | `List row -> Array.of_list (List.map complex_of_json row)
             | _ -> assert_failure "matrix row must be a list")
           rows)
  | _ -> assert_failure "matrix must be a list of rows"

let weyl_of_json = function
  | `List [ `Float a; `Float b; `Float c ] -> (a, b, c)
  | _ -> assert_failure "weyl must be a three-number array"

let approx ~tolerance a b = abs_float (a -. b) <= tolerance

let assert_weyl_equal ~tolerance ~name (a, b, c) (wa, wb, wc) =
  assert_bool
    (Printf.sprintf "%s: weyl [%.12g, %.12g, %.12g] expected [%.12g, %.12g, %.12g]"
       name a b c wa wb wc)
    (approx ~tolerance a wa && approx ~tolerance b wb
   && approx ~tolerance c wc)

let assert_in_chamber name (kak : Compilation.kak) =
  let w = Compilation.make_weyl kak.weyl.a kak.weyl.b kak.weyl.c in
  assert_bool (name ^ ": decomposition outside Weyl chamber")
    (Kak.in_weyl_chamber ~tolerance:1e-7 w)

let assert_reconstructs ~name ~matrix (kak : Compilation.kak) =
  let reconstructed = Kak.reconstruct kak in
  assert_bool (name ^ ": reconstruction differs from input up to global phase")
    (Compilation.matrix_equal_up_to_global_phase ~tolerance:1e-7 matrix
       reconstructed)

let field name fields =
  match List.assoc_opt name fields with
  | Some value -> value
  | None -> assert_failure ("fixture is missing field " ^ name)

let string_field name fields =
  match field name fields with
  | `String value -> value
  | _ -> assert_failure ("fixture field " ^ name ^ " must be a string")

let list_field name fields =
  match field name fields with
  | `List value -> value
  | _ -> assert_failure ("fixture field " ^ name ^ " must be a list")

let test_named_gates _ =
  let data = fixture () in
  let cases =
    list_field "named_gates"
      (match data with `Assoc fields -> fields | _ -> assert_failure "root")
  in
  List.iter
    (fun item ->
      match item with
      | `Assoc fields ->
          let name = string_field "name" fields in
          let matrix = matrix_of_json (field "matrix" fields) in
          let expected = weyl_of_json (field "weyl" fields) in
          let kak = Kak.decompose ~tolerance:1e-8 matrix in
          assert_in_chamber name kak;
          assert_reconstructs ~name ~matrix kak;
          assert_weyl_equal ~tolerance:1e-6 ~name
            (kak.weyl.a, kak.weyl.b, kak.weyl.c) expected;
          let named_matrix = Kak.named_gate_matrix name in
          assert_bool (name ^ ": named matrix lookup")
            (match named_matrix with
            | Some m -> Compilation.matrix_equal ~tolerance:1e-12 m matrix
            | None -> false);
          let named_weyl = Kak.named_weyl name in
          assert_bool (name ^ ": named weyl lookup")
            (match named_weyl with
            | Some w ->
                approx ~tolerance:1e-12 w.a (let a, _, _ = expected in a)
                && approx ~tolerance:1e-12 w.b (let _, b, _ = expected in b)
                && approx ~tolerance:1e-12 w.c (let _, _, c = expected in c)
            | None -> false);
          assert_bool (name ^ ": named two-qubit reconstruction")
            (match Kak.named_two_qubit name with
            | Some (Compilation.Kak k) ->
                Compilation.matrix_equal_up_to_global_phase ~tolerance:1e-7
                  matrix (Kak.reconstruct k)
            | _ -> false)
      | _ -> assert_failure "named_gates entry must be an object")
    cases

let test_chamber_and_faces _ =
  let data = fixture () in
  let cases =
    list_field "chamber_points"
      (match data with `Assoc fields -> fields | _ -> assert_failure "root")
  in
  List.iter
    (fun item ->
      match item with
      | `Assoc fields ->
          let name = string_field "name" fields in
          let matrix = matrix_of_json (field "matrix" fields) in
          let expected = weyl_of_json (field "weyl" fields) in
          let kak = Kak.decompose ~tolerance:1e-8 matrix in
          assert_in_chamber name kak;
          assert_reconstructs ~name ~matrix kak;
          assert_weyl_equal ~tolerance:1e-6 ~name
            (kak.weyl.a, kak.weyl.b, kak.weyl.c) expected;
          let canonical = Kak.canonical_weyl (Compilation.make_weyl
            (let a, _, _ = weyl_of_json (field "requested_weyl" fields) in a)
            (let _, b, _ = weyl_of_json (field "requested_weyl" fields) in b)
            (let _, _, c = weyl_of_json (field "requested_weyl" fields) in c)) in
          assert_weyl_equal ~tolerance:1e-6 ~name
            (canonical.a, canonical.b, canonical.c) expected
      | _ -> assert_failure "chamber_points entry must be an object")
    cases

let test_random_su4 _ =
  let data = fixture () in
  let cases =
    list_field "random_su4"
      (match data with `Assoc fields -> fields | _ -> assert_failure "root")
  in
  List.iter
    (fun item ->
      match item with
      | `Assoc fields ->
          let name = string_field "name" fields in
          let matrix = matrix_of_json (field "matrix" fields) in
          let expected = weyl_of_json (field "weyl" fields) in
          let kak = Kak.decompose ~tolerance:1e-8 matrix in
          assert_in_chamber name kak;
          assert_reconstructs ~name ~matrix kak;
          assert_weyl_equal ~tolerance:1e-5 ~name
            (kak.weyl.a, kak.weyl.b, kak.weyl.c) expected;
          let via_two_qubit = Kak.canonicalize ~tolerance:1e-8
              (Compilation.Matrix4 matrix) in
          assert_reconstructs ~name:(name ^ " canonicalize") ~matrix
            via_two_qubit;
          assert_weyl_equal ~tolerance:1e-5 ~name:(name ^ " canonicalize")
            (via_two_qubit.weyl.a, via_two_qubit.weyl.b, via_two_qubit.weyl.c)
            expected
      | _ -> assert_failure "random_su4 entry must be an object")
    cases

let test_degenerate_local _ =
  let data = fixture () in
  let cases =
    list_field "degenerate_local"
      (match data with `Assoc fields -> fields | _ -> assert_failure "root")
  in
  List.iter
    (fun item ->
      match item with
      | `Assoc fields ->
          let name = string_field "name" fields in
          let matrix = matrix_of_json (field "matrix" fields) in
          let expected = weyl_of_json (field "weyl" fields) in
          let kak = Kak.decompose ~tolerance:1e-8 matrix in
          assert_in_chamber name kak;
          assert_reconstructs ~name ~matrix kak;
          assert_weyl_equal ~tolerance:1e-6 ~name
            (kak.weyl.a, kak.weyl.b, kak.weyl.c) expected
      | _ -> assert_failure "degenerate_local entry must be an object")
    cases

let test_named_gate_aliases _ =
  assert_equal [ "I"; "CZ"; "CNOT"; "CX"; "iSWAP"; "ISWAP"; "SWAP"; "B" ]
    Kak.named_gate_names;
  assert_bool "CX and CNOT have the same canonical coordinates"
    (match (Kak.named_weyl "CX", Kak.named_weyl "CNOT") with
    | Some a, Some b ->
        approx ~tolerance:1e-12 a.a b.a
        && approx ~tolerance:1e-12 a.b b.b
        && approx ~tolerance:1e-12 a.c b.c
    | _ -> false);
  assert_bool "unknown named gate" (Option.is_none (Kak.named_gate_matrix "nope"))

let test_rejects_nonunitary _ =
  let bad =
    Compilation.matrix_identity 4 |> fun m ->
    (Array.of_list (Array.to_list m))
  in
  bad.(0).(0) <- Compilation.complex (2.0) 0.0;
  (match Kak.decompose ~tolerance:1e-10 bad with
  | _ -> assert_failure "expected non-unitary rejection"
  | exception Compilation.Invalid_unitary _ -> ()) ;
  (match Kak.canonical_weyl ~tolerance:1e-8 (Compilation.make_weyl 0.3 0.2 0.1) with
  | w -> assert_bool "canonical_weyl result in chamber"
           (Kak.in_weyl_chamber w)
  | exception _ -> assert_failure "canonical_weyl raised unexpectedly")

let tests =
  "p104 kak"
  >::: [
         "named gates" >:: test_named_gates;
         "chamber faces and corners" >:: test_chamber_and_faces;
         "random SU(4)" >:: test_random_su4;
         "degenerate local factors" >:: test_degenerate_local;
         "named aliases" >:: test_named_gate_aliases;
         "diagnostics" >:: test_rejects_nonunitary;
       ]

let () = run_test_tt_main tests
