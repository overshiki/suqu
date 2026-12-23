(* P137: multi-qubit/multi-mode LRU/RST product-space lowering with explicit
   resonator truncation, subsystem ordering, and strict rejection checks. *)

open OUnit2
open Suqu

let fixture_path () =
  match Sys.getenv_opt "SUQU_P137_MULTIMODE_RESET_FIXTURE" with
  | Some path -> path
  | None -> Filename.concat (Sys.getcwd ()) "fixtures/p137_multimode_reset.json"

let fixture = lazy (Yojson.Safe.from_file (fixture_path ()))

let failf fmt = Printf.ksprintf failwith fmt

let json_field name (json : Yojson.Safe.t) : Yojson.Safe.t =
  match json with
  | `Assoc fields -> (
      match List.assoc_opt name fields with
      | Some value -> value
      | None -> failf "fixture missing field %S" name)
  | _ -> failf "fixture value is not an object (expected field %S)" name

let json_opt_field name (json : Yojson.Safe.t) : Yojson.Safe.t option =
  match json with
  | `Assoc fields -> List.assoc_opt name fields
  | _ -> None

let string_value name (json : Yojson.Safe.t) =
  match json with
  | `String value -> value
  | _ -> failf "fixture field %S is not a string" name

let number_value name (json : Yojson.Safe.t) =
  match json with
  | `Float value -> value
  | `Int value -> float_of_int value
  | _ -> failf "fixture field %S is not a number" name

let int_value name (json : Yojson.Safe.t) =
  match json with
  | `Int value -> value
  | _ -> failf "fixture field %S is not an int" name

let list_value name (json : Yojson.Safe.t) : Yojson.Safe.t list =
  match json with
  | `List values -> values
  | _ -> failf "fixture field %S is not a list" name

let json_string name json = string_value name (json_field name json)
let json_number name json = number_value name (json_field name json)
let json_int name json = int_value name (json_field name json)
let json_list name json = list_value name (json_field name json)

let json_strings name json = List.map (string_value name) (json_list name json)

let tolerance () =
  let tolerance = json_field "tolerance" (Lazy.force fixture) in
  let abs_eps = number_value "absolute" (json_field "absolute" tolerance) in
  let rel_eps = number_value "relative" (json_field "relative" tolerance) in
  Float.max abs_eps rel_eps

let assert_close ~eps ~message actual expected =
  let scale = Float.max 1.0 (Float.max (Float.abs actual) (Float.abs expected)) in
  if Float.abs (actual -. expected) > eps *. scale then
    assert_failure
      (Printf.sprintf "%s: expected %.17g, got %.17g" message expected actual)

let expect_input_error ~name ~needles thunk =
  try
    ignore (thunk ());
    assert_failure (name ^ ": expected Frontend.Input_error")
  with
  | Frontend.Input_error message ->
      List.iter
        (fun needle ->
          assert_bool
            (Printf.sprintf "%s: expected %S in error %S" name needle message)
            (let lowered = String.lowercase_ascii message in
             let needle_lower = String.lowercase_ascii needle in
             let length = String.length needle_lower in
             let rec search index =
               if index + length > String.length lowered then false
               else if String.sub lowered index length = needle_lower then true
               else search (index + 1)
             in
             search 0))
        needles

let calibration_of_json ?num_modes json =
  Calibration.Table.of_json ?num_modes json

let calibration_of_fixture () =
  calibration_of_json (json_field "calibration" (Lazy.force fixture))

let expected_sparse_matrix ~dim ~(entries : Yojson.Safe.t list) :
    Linalg.matrix =
  let matrix = Array.make_matrix dim dim (Linalg.complex 0.0 0.0) in
  List.iter
    (function
      | `List [ `Int row; `Int col; `Float re; `Float im ] ->
          matrix.(row).(col) <- Linalg.complex re im
      | _ -> failwith "malformed sparse matrix fixture entry")
    entries;
  matrix

let linalg_of_ir (matrix : Ir.matrix) : Linalg.matrix =
  Array.map (fun row -> Array.map (fun (c : Ir.complex) -> Linalg.complex c.re c.im) row) matrix

let assert_matrix_close ~eps ~name (actual : Linalg.matrix)
    (expected : Linalg.matrix) =
  let rows = Array.length expected in
  assert_equal ~msg:(name ^ ": rows") rows (Array.length actual);
  for row = 0 to rows - 1 do
    let cols = Array.length expected.(row) in
    assert_equal ~msg:(name ^ ": cols") cols (Array.length actual.(row));
    for col = 0 to cols - 1 do
      let got : Linalg.complex = actual.(row).(col) in
      let want : Linalg.complex = expected.(row).(col) in
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].re" name row col)
        got.re want.re;
      assert_close ~eps
        ~message:(Printf.sprintf "%s[%d][%d].im" name row col)
        got.im want.im
    done
  done

let evolve_of_program (program : Ir.program) =
  let found = ref None in
  List.iteri
    (fun index op ->
      match op with
      | Ir.Evolve
          {
            static_hamiltonian;
            static_hamiltonian_operand;
            drive_operators;
            drive_operands;
            drive_samples;
            time_points;
            initial_state;
            initial_state_operand;
            collapse_operators;
            collapse_operands;
          } ->
          if !found <> None then assert_failure "expected a single Evolve op";
          found :=
            Some
              ( index,
                static_hamiltonian,
                static_hamiltonian_operand,
                drive_operators,
                drive_operands,
                drive_samples,
                time_points,
                initial_state,
                initial_state_operand,
                collapse_operators,
                collapse_operands )
      | _ -> ())
    program.Ir.ops;
  match !found with
  | Some value -> value
  | None -> failwith "expected an Evolve op"

let test_provenance _ =
  let fixture = Lazy.force fixture in
  let provenance = json_field "provenance" fixture in
  assert_equal (json_string "reference_class" provenance)
    "independent_numpy_scipy";
  assert_bool "fixture must not import qutip"
    (not
       (match json_opt_field "imports_qutip" provenance with
       | Some (`Bool value) -> value
       | _ -> false));
  assert_bool "fixture must not use engine output as reference"
    (not
       (match json_opt_field "uses_engine_output_as_reference" provenance with
       | Some (`Bool value) -> value
       | _ -> false))

let test_product_cases _ =
  let fixture = Lazy.force fixture in
  let eps = tolerance () in
  let calibration = calibration_of_fixture () in
  let mixed_calibration =
    calibration_of_json
      (json_field "mixed_calibration" fixture)
  in
  List.iteri
    (fun index case ->
      let name = json_string "name" case in
      let calibration = if index = 0 then calibration else mixed_calibration in
      let program = Qcis.parse (json_string "program" case) in
      let compiled = Qcis_compile.compile_from_calibration calibration program in
      let dim = json_int "dim" case in
      let ordered = json_strings "ordered_qubits" case in
      let subsystem_levels =
        List.map (int_value "subsystem_levels")
          (json_list "subsystem_levels" case)
      in
      let product =
        Qcis_sideband.create_product ~mode_count:2 calibration ordered
      in
      assert_equal ~msg:(name ^ ": ordered slots")
        ordered
        (List.map (fun (slot : Qcis_sideband.product_qubit) -> slot.pq_name)
           product.p_qubits);
      assert_equal ~msg:(name ^ ": product subsystem levels")
        subsystem_levels product.p_subsystem_levels;
      assert_equal ~msg:(name ^ ": product dim") dim product.p_dim;
      let free_expected =
        expected_sparse_matrix ~dim
          ~entries:(json_list "free_hamiltonian_sparse" case)
      in
      assert_matrix_close ~eps ~name:(name ^ ": product free Hamiltonian")
        product.p_free_hamiltonian free_expected;
      let reordered =
        Qcis_sideband.create_product ~mode_count:2 calibration
          (List.rev ordered)
      in
      assert_equal ~msg:(name ^ ": order-independent product dim") dim
        reordered.p_dim;
      let static_expected =
        expected_sparse_matrix ~dim
          ~entries:
            (if json_opt_field "static_hamiltonian_sparse" case <> None then
               json_list "static_hamiltonian_sparse" case
             else [])
      in
      assert_matrix_close ~eps ~name:(name ^ ": product static Hamiltonian")
        product.p_static_hamiltonian static_expected;
      let collapse_operators = json_list "collapse_operators" case in
      assert_equal ~msg:(name ^ ": product collapse count")
        (json_int "collapse_count" case)
        (List.length product.p_collapse_operators);
      List.iteri
        (fun collapse_index entries ->
          let expected =
            expected_sparse_matrix ~dim ~entries:(list_value "collapse" entries)
          in
          assert_matrix_close ~eps
            ~name:
              (Printf.sprintf "%s: product collapse %d" name collapse_index)
            (List.nth product.p_collapse_operators collapse_index)
            expected)
        collapse_operators;
      let ( _evolve_index,
            static_hamiltonian,
            static_hamiltonian_operand,
            drive_operators,
            drive_operands,
            drive_samples,
            time_points,
            initial_state,
            initial_state_operand,
            collapse_operators_ir,
            collapse_operands ) =
        evolve_of_program compiled
      in
      assert_bool (name ^ ": static literal present") (Option.is_some static_hamiltonian);
      assert_equal ~msg:(name ^ ": no static operand") None
        static_hamiltonian_operand;
      assert_equal ~msg:(name ^ ": no initial-state operand") None
        initial_state_operand;
      assert_equal ~msg:(name ^ ": no drive operands") [] drive_operands;
      assert_equal ~msg:(name ^ ": no collapse operands") [] collapse_operands;
      assert_matrix_close ~eps ~name:(name ^ ": emitted static Hamiltonian")
        (linalg_of_ir (Option.get static_hamiltonian)) static_expected;
      assert_equal ~msg:(name ^ ": emitted collapse count")
        (json_int "collapse_count" case)
        (List.length collapse_operators_ir);
      List.iteri
        (fun collapse_index entries ->
          let expected =
            expected_sparse_matrix ~dim ~entries:(list_value "collapse" entries)
          in
          assert_matrix_close ~eps
            ~name:
              (Printf.sprintf "%s: emitted collapse %d" name collapse_index)
            (linalg_of_ir (List.nth collapse_operators_ir collapse_index))
            expected)
        collapse_operators;
      let drive_fixtures = json_list "drive_operators" case in
      assert_equal ~msg:(name ^ ": drive operator count")
        (json_int "drive_count" case)
        (List.length drive_operators);
      assert_equal ~msg:(name ^ ": drive row count")
        (List.length drive_fixtures) (List.length drive_samples);
      List.iteri
        (fun drive_index drive ->
          let expected =
            expected_sparse_matrix ~dim
              ~entries:(json_list "sparse" drive)
          in
          assert_matrix_close ~eps
            ~name:(Printf.sprintf "%s: drive %d" name drive_index)
            (linalg_of_ir (List.nth drive_operators drive_index)) expected;
          let samples = List.nth drive_samples drive_index in
          assert_equal ~msg:(name ^ ": sample count")
            (Array.length time_points) (List.length samples);
          ignore (json_number "coupling_ghz" drive);
          let peak = ref 0.0 in
          List.iter
            (fun (sample : Ir.scalar) ->
              assert_close ~eps
                ~message:
                  (Printf.sprintf "%s: drive %d sample imaginary" name
                     drive_index)
                sample.im 0.0;
              peak := Float.max !peak (Float.abs sample.re))
            samples;
          assert_close ~eps
            ~message:(Printf.sprintf "%s: drive %d peak" name drive_index)
            !peak 1.0)
        drive_fixtures;
      let time_summary = json_field "time_summary" case in
      assert_equal ~msg:(name ^ ": time point count")
        (json_int "count" time_summary)
        (Array.length time_points);
      assert_equal ~msg:(name ^ ": first time") 0.0 time_points.(0);
      assert_close ~eps
        ~message:(name ^ ": final time")
        time_points.(Array.length time_points - 1)
        (json_number "final_time_ns" time_summary);
      Array.iteri
        (fun time_index value ->
          if time_index > 0 then
            assert_close ~eps
              ~message:(Printf.sprintf "%s: dt[%d]" name time_index)
              (value -. time_points.(time_index - 1))
              (json_number "sample_dt_ns" time_summary))
        time_points;
      let initial_state = Option.get initial_state in
      assert_equal ~msg:(name ^ ": initial state length") dim
        (Array.length initial_state);
      Array.iteri
        (fun state_index (value : Ir.scalar) ->
          assert_close ~eps
            ~message:
              (Printf.sprintf "%s: initial_state[%d].re" name state_index)
            value.re
            (if state_index = 0 then 1.0 else 0.0);
          assert_close ~eps
            ~message:
              (Printf.sprintf "%s: initial_state[%d].im" name state_index)
            value.im 0.0)
        initial_state;
      let windows =
        List.map
          (function
            | `List [ start; stop ] ->
                ( number_value "window start" start,
                  number_value "window stop" stop )
            | _ -> failwith "malformed pulse window")
          (json_list "pulse_windows_ns" time_summary)
      in
      List.iteri
        (fun drive_index samples ->
          let (start_ns, stop_ns) = List.nth windows drive_index in
          let active = ref [] in
          List.iteri
            (fun time_index (sample : Ir.scalar) ->
              if Float.abs sample.re > 1.0e-12 then
                active := time_index :: !active)
            samples;
          let active = List.rev !active in
          assert_bool (name ^ ": drive has active samples")
            (active <> []);
          let first = List.hd active in
          let last = List.hd (List.rev active) in
          assert_close ~eps
            ~message:(Printf.sprintf "%s: drive %d start" name drive_index)
            time_points.(first) start_ns;
          assert_close ~eps
            ~message:(Printf.sprintf "%s: drive %d stop" name drive_index)
            time_points.(last) stop_ns)
        drive_samples)
    (json_list "cases" fixture)

let test_rejections _ =
  let fixture = Lazy.force fixture in
  let calibration = calibration_of_fixture () in
  let rejection_calibrations = json_field "rejection_calibrations" fixture in
  List.iter
    (fun rejection ->
      let name = json_string "name" rejection in
      let program = Qcis.parse (json_string "program" rejection) in
      let needles = json_strings "error_contains" rejection in
      let thunk =
        let case_calibration () =
          match json_string "calibration" rejection with
          | "two_qubit" -> calibration
          | key ->
              calibration_of_json (json_field key rejection_calibrations)
        in
        match json_opt_field "model_modes" rejection with
        | None ->
            fun () ->
              Qcis_compile.compile_from_calibration (case_calibration ()) program
        | Some (`Int modes) ->
            let nlevel = List.init modes (fun _ -> 3) in
            let matrix =
              Array.init modes (fun _ -> Array.make modes 0.0)
            in
            let model : Hamiltonian.t =
              {
                nlevel;
                charges = Array.make modes 0.0;
                ec = matrix;
                el =
                  Array.init modes (fun row ->
                      Array.init modes (fun col ->
                          if row = col then 1.0 else 0.0));
                ej = matrix;
              }
            in
            fun () ->
              Qcis_compile.compile model (case_calibration ()) program
        | Some _ -> failwith (name ^ ": malformed model_modes")
      in
      expect_input_error ~name ~needles thunk)
    (json_list "rejections" fixture)

let test_duplicate_product_names _ =
  let calibration = calibration_of_fixture () in
  expect_input_error ~name:"duplicate product qubit names"
    ~needles:[ "more than once"; "Q01" ]
    (fun () ->
      Qcis_sideband.create_product calibration [ "Q01"; "Q01" ])

let suite =
  "p137_multimode_reset"
  >::: [
         "provenance" >:: test_provenance;
         "product_cases" >:: test_product_cases;
         "rejections" >:: test_rejections;
         "duplicate_product_names" >:: test_duplicate_product_names;
       ]

let () = run_test_tt_main suite
