(** suquc — superconducting qubit compiler.

    Reads a circuit specification (JSON) and emits a numerical instruction IR
    program for the C++ engine, or expands a multi-device parameter grid
    ([--grid]) into a fused, capability-chunked IR v1 program.

    Usage:
      suquc <circuit.json>
      suquc <circuit.json> -o <program.ir.json>
      suquc --grid <grid.json> --target=cuda --manifest <manifest.json>
      suquc --version
      suquc --help

    Output is written to stdout unless [-o]/[--output] is supplied.  Command
    line errors use status 2; input, compilation, and output errors use 1. *)

open Suqu
open Suqu.Frontend

type compile_mode =
  | Energy_spectrum
  | Static_demo
  | Eigen_hamiltonian
  | Parameter_patch
  | Flux_sweep
  | Driven_evolution
  | Gate_fidelity
  | Grid_compile
  | Qcis_compile

let usage_text =
  "Usage: suquc <circuit.json> [-o <program.ir.json>] [--static-demo|--hamiltonian]\n" ^
  "       suquc <circuit.json> --hamiltonian [--spectrum] [--charge-offsets 0,0.1]\n" ^
  "       suquc <circuit.json> --patch <changes.json>\n" ^
  "       suquc <circuit.json> --sweep <flux-changes.json>\n" ^
  "       suquc <circuit.json> --drive <drive.json>\n" ^
  "       suquc <circuit.json> --gate <gate.json>\n" ^
  "       suquc [<circuit.json>] --qcis <program.qcis> --calibration <cal.json>\n" ^
  "             [--frame rotating|lab]\n" ^
  "       suquc --format qcis --target qcis <program.qcis> [--calibration <cal.json>]\n" ^
  "             [--frame rotating|lab]\n" ^
  "       suquc --format suqu-json --target ashn <program.json> --calibration <ashn.json>\n" ^
  "             [--frame rotating|lab]\n" ^
  "       suquc --format ashn-json --target ashn <program.json> --calibration <ashn.json>\n" ^
  "             [--frame rotating|lab]\n" ^
  "       suquc --grid <grid.json> [--target cpu|cuda] [--capabilities <caps.json>]\n" ^
  "             [--manifest <manifest.json>] [--strict-target] [-o <program.ir.json>]\n" ^
  "       suquc <circuit.json> --output <program.ir.json>\n" ^
  "       suquc --version\n" ^
  "       suquc --help\n\n" ^
  "With no output option, the IR JSON is written to stdout.\n" ^
  "--static-demo emits a nontrivial operator/tensor/truncation test program;\n" ^
  "--hamiltonian emits the Eigen-basis Hamiltonian and its nlevel+8 workspace;\n" ^
  "--spectrum adds transmon eigenlevels, f01, anharmonicity, and eigenstates;\n" ^
  "--coupling adds three-mode coupler metrics (mode f01s, qc_g, qq_g, qq_geff);\n" ^
  "--patch rebuilds Ec/El/Ej/H after capac/induc/resis/flux/ratio changes;\n" ^
  "--sweep emits one freshly rebuilt IR program per flux patch, without cache;\n" ^
  "--drive emits a sampled-waveform driven evolution (single mode);\n" ^
  "--gate emits driven-gate process/average fidelity and leakage (single mode);\n" ^
  "--qcis compiles the QCIS v1 subset (qubit gates, CZ, idle, terminal M)\n" ^
  "       into one IR v1 program; it is shorthand for --format qcis --target qcis;\n" ^
  "--format selects the input format and --target selects the instruction set;\n" ^
  "--calibration supplies calibrated qubit envelopes/frequency and couplers;\n" ^
  "--frame selects rotating (default) or lab-frame drive lowering for QCIS/AshN;\n" ^
  "--grid fuses independent device/parameter/sweep branches with CSE and chunks\n" ^
  "  them against the selected backend's capabilities;\n" ^
  "the default remains the circuit's EC spectrum program."

let usage () =
  print_endline usage_text;
  exit 0

let cli_error message =
  Printf.eprintf "suquc: %s\n%s\n%!" message usage_text;
  exit 2

(* Parse --charge-offsets "0,0.1" into finite floats; malformed input is a
   CLI error (exit 2), not an input-file error. *)
let parse_charge_offsets text =
  match String.split_on_char ',' text with
  | [] -> cli_error "--charge-offsets requires comma-separated numbers"
  | values ->
      Array.of_list
        (List.map
           (fun value ->
             match float_of_string_opt value with
             | Some value when Float.is_finite value -> value
             | _ -> cli_error ("invalid charge offset: " ^ value))
           values)

(* Compile-mode selection is mutually exclusive; --qcis/--format share the
   QCIS mode and may be repeated only with the same meaning. *)
let set_mode current new_mode option_name =
  match current with
  | Energy_spectrum -> new_mode
  | mode when mode = new_mode -> cli_error (option_name ^ " specified more than once")
  | _ -> cli_error "compile modes are mutually exclusive"

let set_qcis_mode current option_name =
  match current with
  | Energy_spectrum | Qcis_compile -> Qcis_compile
  | _ -> cli_error (option_name ^ " cannot be combined with another compile mode")

type cli_options = {
  input : string option;
  output : string option;
  mode : compile_mode;
  charge_offsets : float array option;
  spectrum : bool;
  coupling : bool;
  parameter_file : string option;
  target : string option;
  capabilities_file : string option;
  manifest_file : string option;
  strict_target : bool;
  qcis_file : string option;
  format : string option;
  calibration_file : string option;
  frame : string option;
}

(* Full CLI parser.  It accepts both "--opt value" and "--opt=value" forms,
   distinguishes the legacy single-mode circuit options from the generic
   --format/--target pipeline, and rejects ambiguous or duplicate options
   before any file is opened. *)
let parse_arguments arguments =
  let rec loop opts = function
    | [] -> (
        match (opts.mode, opts.input) with
        | Grid_compile, Some _ ->
            cli_error "--grid specifies its own devices; do not pass a positional circuit file"
        | Grid_compile, None -> opts
        | Qcis_compile, None -> opts
        | Qcis_compile, Some _ -> opts
        | _, Some _ -> opts
        | _, None -> cli_error "missing input file")
    | "--" :: rest -> (
        match (opts.input, opts.mode, rest) with
        | None, Grid_compile, [] -> { opts with input = None }
        | None, _, [ path ] -> { opts with input = Some path }
        | _ -> cli_error "expected exactly one input file after --")
    | ("-h" | "--help") :: _ -> usage ()
    | "--version" :: _ ->
        if List.length arguments = 1 then (
          Printf.printf "suquc IR schema %d\n%!" Ir.version;
          exit 0)
        else cli_error "--version cannot be combined with other arguments"
    | ("-o" | "--output") :: path :: rest ->
        if Option.is_some opts.output then cli_error "output file specified more than once";
        loop { opts with output = Some path } rest
    | ("-o" | "--output") :: [] -> cli_error "missing path after output option"
    | "--static-demo" :: rest ->
        loop { opts with mode = set_mode opts.mode Static_demo "--static-demo" } rest
    | "--hamiltonian" :: rest ->
        loop { opts with mode = set_mode opts.mode Eigen_hamiltonian "--hamiltonian" } rest
    | "--drive" :: path :: rest ->
        let mode = set_mode opts.mode Driven_evolution "--drive" in
        if Option.is_some opts.parameter_file then cli_error "drive file specified more than once";
        loop { opts with mode; parameter_file = Some path } rest
    | "--drive" :: [] -> cli_error "missing path after --drive"
    | "--gate" :: path :: rest ->
        let mode = set_mode opts.mode Gate_fidelity "--gate" in
        if Option.is_some opts.parameter_file then cli_error "gate file specified more than once";
        loop { opts with mode; parameter_file = Some path } rest
    | "--gate" :: [] -> cli_error "missing path after --gate"
    | "--patch" :: path :: rest ->
        let mode = set_mode opts.mode Parameter_patch "--patch" in
        if Option.is_some opts.parameter_file then cli_error "parameter file specified more than once";
        loop { opts with mode; parameter_file = Some path } rest
    | "--sweep" :: path :: rest ->
        let mode = set_mode opts.mode Flux_sweep "--sweep" in
        if Option.is_some opts.parameter_file then cli_error "parameter file specified more than once";
        loop { opts with mode; parameter_file = Some path } rest
    | "--grid" :: path :: rest ->
        let mode = set_mode opts.mode Grid_compile "--grid" in
        if Option.is_some opts.parameter_file then cli_error "parameter file specified more than once";
        loop { opts with mode; parameter_file = Some path } rest
    | "--grid" :: [] -> cli_error "missing path after --grid"
    | "--qcis" :: path :: rest ->
        let mode = set_qcis_mode opts.mode "--qcis" in
        if Option.is_some opts.qcis_file then cli_error "--qcis specified more than once";
        loop { opts with mode; qcis_file = Some path } rest
    | "--qcis" :: [] -> cli_error "missing path after --qcis"
    | "--calibration" :: path :: rest ->
        if Option.is_some opts.calibration_file then
          cli_error "--calibration specified more than once";
        loop { opts with calibration_file = Some path } rest
    | "--calibration" :: [] -> cli_error "missing path after --calibration"
    | "--frame" :: value :: rest ->
        if Option.is_some opts.frame then cli_error "--frame specified more than once";
        if value <> "rotating" && value <> "lab" then
          cli_error ("invalid --frame " ^ value ^ " (expected rotating or lab)");
        loop { opts with frame = Some value } rest
    | "--frame" :: [] -> cli_error "missing value after --frame"
    | option :: rest when String.starts_with ~prefix:"--qcis=" option ->
        let mode = set_qcis_mode opts.mode "--qcis" in
        if Option.is_some opts.qcis_file then cli_error "--qcis specified more than once";
        let path = String.sub option 7 (String.length option - 7) in
        loop { opts with mode; qcis_file = Some path } rest
    | option :: rest when String.starts_with ~prefix:"--calibration=" option ->
        if Option.is_some opts.calibration_file then
          cli_error "--calibration specified more than once";
        let path = String.sub option 14 (String.length option - 14) in
        loop { opts with calibration_file = Some path } rest
    | option :: rest when String.starts_with ~prefix:"--frame=" option ->
        if Option.is_some opts.frame then cli_error "--frame specified more than once";
        let value = String.sub option 8 (String.length option - 8) in
        if value <> "rotating" && value <> "lab" then
          cli_error ("invalid --frame " ^ value ^ " (expected rotating or lab)");
        loop { opts with frame = Some value } rest
    | "--target" :: value :: rest ->
        if Option.is_some opts.target then cli_error "--target specified more than once";
        loop { opts with target = Some value } rest
    | "--target" :: [] -> cli_error "missing value after --target"
    | option :: rest when String.starts_with ~prefix:"--target=" option ->
        if Option.is_some opts.target then cli_error "--target specified more than once";
        let value = String.sub option 9 (String.length option - 9) in
        loop { opts with target = Some value } rest
    | "--format" :: value :: rest ->
        let mode = set_qcis_mode opts.mode "--format" in
        if Option.is_some opts.format then cli_error "--format specified more than once";
        loop { opts with mode; format = Some value } rest
    | "--format" :: [] -> cli_error "missing value after --format"
    | option :: rest when String.starts_with ~prefix:"--format=" option ->
        let mode = set_qcis_mode opts.mode "--format" in
        if Option.is_some opts.format then cli_error "--format specified more than once";
        let value = String.sub option 9 (String.length option - 9) in
        loop { opts with mode; format = Some value } rest
    | option :: rest when String.starts_with ~prefix:"--grid=" option ->
        let mode = set_mode opts.mode Grid_compile "--grid" in
        if Option.is_some opts.parameter_file then cli_error "parameter file specified more than once";
        let path = String.sub option 7 (String.length option - 7) in
        loop { opts with mode; parameter_file = Some path } rest
    | option :: rest when String.starts_with ~prefix:"--capabilities=" option ->
        if Option.is_some opts.capabilities_file then cli_error "--capabilities specified more than once";
        let path = String.sub option 15 (String.length option - 15) in
        loop { opts with capabilities_file = Some path } rest
    | option :: rest when String.starts_with ~prefix:"--manifest=" option ->
        if Option.is_some opts.manifest_file then cli_error "--manifest specified more than once";
        let path = String.sub option 11 (String.length option - 11) in
        loop { opts with manifest_file = Some path } rest
    | "--capabilities" :: path :: rest ->
        if Option.is_some opts.capabilities_file then cli_error "--capabilities specified more than once";
        loop { opts with capabilities_file = Some path } rest
    | "--capabilities" :: [] -> cli_error "missing path after --capabilities"
    | "--manifest" :: path :: rest ->
        if Option.is_some opts.manifest_file then cli_error "--manifest specified more than once";
        loop { opts with manifest_file = Some path } rest
    | "--manifest" :: [] -> cli_error "missing path after --manifest"
    | "--strict-target" :: rest ->
        loop { opts with strict_target = true } rest
    | "--spectrum" :: rest ->
        if opts.spectrum then cli_error "--spectrum specified more than once";
        loop { opts with spectrum = true } rest
    | "--coupling" :: rest ->
        if opts.coupling then cli_error "--coupling specified more than once";
        loop { opts with coupling = true } rest
    | "--charge-offsets" :: values :: rest ->
        if Option.is_some opts.charge_offsets then cli_error "--charge-offsets specified more than once";
        loop { opts with charge_offsets = Some (parse_charge_offsets values) } rest
    | "--charge-offsets" :: [] -> cli_error "missing values after --charge-offsets"
    | option :: _ when String.length option > 0 && option.[0] = '-' ->
        cli_error ("unknown option: " ^ option)
    | path :: rest ->
        if opts.mode = Qcis_compile then begin
          if Option.is_some opts.qcis_file then begin
            if Option.is_some opts.input then
              cli_error "more than one input file specified";
            loop { opts with input = Some path } rest
          end
          else if Option.is_some opts.format then
            loop { opts with qcis_file = Some path } rest
          else if Option.is_some opts.input then
            cli_error "more than one input file specified"
          else loop { opts with input = Some path } rest
        end
        else begin
          if Option.is_some opts.input then cli_error "more than one input file specified";
          loop { opts with input = Some path } rest
        end
  in
  let opts =
    loop
      {
        input = None;
        output = None;
        mode = Energy_spectrum;
        charge_offsets = None;
        spectrum = false;
        coupling = false;
        parameter_file = None;
        target = None;
        capabilities_file = None;
        manifest_file = None;
        strict_target = false;
        qcis_file = None;
        format = None;
        calibration_file = None;
        frame = None;
      }
      arguments
  in
  let opts =
    if
      opts.mode = Qcis_compile
      && Option.is_none opts.qcis_file
      && Option.is_some opts.input
      && Option.is_some opts.format
    then { opts with qcis_file = opts.input; input = None }
    else opts
  in
  let requested_target_is_isa =
    match opts.target with
    | Some target -> Option.is_some (Pipeline.find_target target)
    | None -> false
  in
  if
    not (opts.mode = Qcis_compile)
    && (opts.mode = Grid_compile || (Option.is_none opts.format && not requested_target_is_isa))
  then begin
    match opts.target with
    | Some ("cpu" | "cuda") | None -> ()
    | Some target ->
        cli_error ("invalid --target " ^ target ^ " (expected cpu or cuda)")
  end;
  let opts =
    if opts.mode = Qcis_compile then begin
    let format_id =
      match opts.format with
      | Some format_id -> format_id
      | None when Option.is_some opts.qcis_file -> "qcis"
      | None -> input_error "missing --format (for example --format qcis --target qcis)"
    in
    let target_id =
      match opts.target with
      | Some target -> target
      | None when Option.is_some opts.qcis_file -> "qcis"
      | None -> input_error "missing --target (for example --format qcis --target qcis)"
    in
    if
      Option.is_none (Pipeline.find_format format_id)
      && Option.is_none (Pipeline.find_program_format format_id)
    then input_error "unknown format %S" format_id;
    if Option.is_none (Pipeline.find_target target_id) then
      input_error "unknown target %S" target_id;
    if format_id = "qcis" && Option.is_none opts.calibration_file then
      cli_error "--qcis requires --calibration <cal.json>";
    if Option.is_some opts.parameter_file then
      cli_error "--format/--qcis cannot be combined with --drive/--gate/--patch/--sweep/--grid";
    let opts = { opts with format = Some format_id; target = Some target_id } in
    let opts =
      match (opts.qcis_file, opts.input) with
      | Some _, _ -> opts
      | None, Some path -> { opts with qcis_file = Some path; input = None }
      | None, None -> cli_error "--format/--qcis requires a program path"
    in
    opts
  end
  else begin
    if requested_target_is_isa then
      input_error "missing --format (for example --format qcis --target qcis)";
    if Option.is_some opts.format then cli_error "--format requires QCIS compilation mode";
    if Option.is_some opts.qcis_file then cli_error "--qcis requires --qcis mode";
    if Option.is_some opts.calibration_file then
      cli_error "--calibration requires --qcis/--format";
    if Option.is_some opts.frame then cli_error "--frame requires --qcis/--format";
    opts
  end
  in
  if opts.mode = Qcis_compile && (opts.spectrum || opts.coupling) then
    cli_error "--spectrum/--coupling are not supported with --qcis/--format";
  opts

(* Atomically-enough output helper: always closes the file, appends one
   trailing newline, and lets Sys_error be reported as an output error. *)
let write_output path contents =
  let channel = open_out path in
  Fun.protect
    ~finally:(fun () -> close_out_noerr channel)
    (fun () ->
      output_string channel contents;
      output_char channel '\n';
      close_out channel)

let read_parameter_file (path : string) : Yojson.Safe.t =
  try Yojson.Safe.from_file path with
  | Yojson.Json_error message -> input_error "failed to parse parameter JSON: %s" message
  | Sys_error message -> input_error "%s" message

(* --patch and --sweep: rebuild from the parameterized workflow without
   caching.  A sweep returns {version, programs:[...]}; each program is built
   from a fresh transactional snapshot. *)
let compile_parameterized spec mode parameter_file charge_offsets spectrum coupling =
  let path = Option.get parameter_file in
  let charges = Option.value ~default:[||] charge_offsets in
  let workflow = Parameterized.make ~charges spec in
  match mode with
  | Parameter_patch ->
      if spectrum then input_error "--spectrum is not supported with --patch";
      if coupling then input_error "--coupling is not supported with --patch";
      let patch = parse_parameter_patch (read_parameter_file path) in
      let snapshot = Parameterized.rebuild workflow patch in
      Ir.program_to_json (Parameterized.rebuild_program snapshot)
  | Flux_sweep ->
      if spectrum then input_error "--spectrum is not supported with --sweep";
      let flux_values = parse_sweep (read_parameter_file path) in
      if coupling && List.length spec.Ast.structure_index <> 3 then
        input_error "--coupling sweep metrics require exactly three circuit modes";
      let programs =
        List.map
          (fun flux ->
            let snapshot = Parameterized.rebuild_flux workflow flux in
            Ir.program_to_json (Parameterized.rebuild_program ~coupling snapshot))
          flux_values
      in
      `Assoc [("version", `Int Ir.version); ("programs", `List programs)]
  | _ -> assert false

(* --grid: expand devices/axes, fuse and chunk against backend capabilities,
   optionally write the branch manifest, and return the engine IR JSON. *)
let compile_grid opts =
  let path = Option.get opts.parameter_file in
  let base = Backend_capabilities.for_target (Option.value ~default:"cpu" opts.target) in
  let capabilities =
    match opts.capabilities_file with
    | Some caps_path -> Backend_capabilities.of_file base caps_path
    | None -> base
  in
  let grid_json = read_parameter_file path in
  let result =
    Grid_compiler.compile
      ~base_dir:(Filename.dirname path)
      ~capabilities
      ~strict:opts.strict_target
      grid_json
  in
  (match opts.manifest_file with
  | Some manifest_path ->
      write_output manifest_path (Yojson.Safe.pretty_to_string result.manifest_json)
  | None -> ());
  Yojson.Safe.pretty_to_string result.ir_json

(* Generic pipeline compilation for --format/--target (and --qcis alias):
   parse the program through the selected format, run the target's passes,
   bind QCIS CZ pairs to calibrated couplers, then lower the completed
   program to a single IR v1 program.  A positional circuit JSON supplies
   the coupled Hamiltonian when present; otherwise a model is synthesized
   from the calibration table. *)
let compile_qcis opts spec_option =
  let program_path = Option.get opts.qcis_file in
  let format_id = Option.get opts.format in
  let target_id = Option.get opts.target in
  let compiled =
    Pipeline.compile_file ~format:format_id ~target:target_id program_path
  in
  let calibration_path =
    match opts.calibration_file with
    | Some path -> path
    | None ->
        if format_id = "qcis" then
          cli_error "--qcis requires --calibration <cal.json>"
        else
          cli_error
            (Printf.sprintf
               "--format %s --target %s requires --calibration <cal.json>"
               format_id target_id)
  in
  if target_id = "ashn" then begin
    let table =
      match spec_option with
      | Some spec ->
          Ashn_calibration.of_file
            ~num_modes:(List.length spec.Ast.structure_index)
            calibration_path
      | None -> Ashn_calibration.of_file calibration_path
    in
    let frame = Option.map Ashn_calibration.frame_of_string opts.frame in
    Ashn_compile.compile_compilation_program ?frame table compiled
  end
  else begin
    let frame = Option.map Calibration.frame_of_string opts.frame in
    let table, model =
      match spec_option with
      | Some spec ->
          let model = Hamiltonian.of_circuit_spec spec in
          let table =
            Calibration.Table.of_file ~num_modes:(List.length spec.Ast.structure_index)
              calibration_path
          in
          (table, Some model)
      | None ->
          let table = Calibration.Table.of_file calibration_path in
          (table, None)
    in
    let find_coupler table left right =
      List.find_map
        (fun (coupler : Calibration.coupler) ->
          let a, b = coupler.qubits in
          if (a = left && b = right) || (a = right && b = left) then
            Some coupler.name
          else None)
        table.Calibration.Table.couplers
    in
    let program, virtual_z_ops =
      Qcis_synth.of_compilation_program ~find_coupler:(find_coupler table) compiled
    in
    match model with
    | Some model ->
        Qcis_compile.compile ?frame ~virtual_z_ops model table program
    | None ->
        Qcis_compile.compile_from_calibration ?frame ~virtual_z_ops table program
  end

(* Entry point: parse arguments, dispatch to the selected compiler mode,
   and map every error class to the documented stderr prefix and exit code. *)
let () =
  let opts =
    try parse_arguments (List.tl (Array.to_list Sys.argv))
    with Input_error message ->
      Printf.eprintf "suquc: input error: %s\n%!" message;
      exit 1
  in
  (try
     let contents =
       if opts.mode = Grid_compile then compile_grid opts
       else if opts.mode = Qcis_compile then
         let spec_option =
           match opts.input with
           | None -> None
           | Some input ->
               let json =
                 try Yojson.Safe.from_file input with
                 | Yojson.Json_error message ->
                     input_error "failed to parse input JSON: %s" message
                 | Sys_error message -> input_error "%s" message
               in
               Some (parse_circuit_spec json)
         in
         compile_qcis opts spec_option
         |> Ir.program_to_json |> Yojson.Safe.pretty_to_string
       else
         let input = Option.get opts.input in
         let json =
           try Yojson.Safe.from_file input with
           | Yojson.Json_error message -> input_error "failed to parse input JSON: %s" message
           | Sys_error message -> input_error "%s" message
         in
         let spec = parse_circuit_spec json in
         match opts.mode with
         | Parameter_patch | Flux_sweep ->
             compile_parameterized spec opts.mode opts.parameter_file opts.charge_offsets
               opts.spectrum opts.coupling
             |> Yojson.Safe.pretty_to_string
         | Driven_evolution ->
             compile_drive_json spec (read_parameter_file (Option.get opts.parameter_file))
             |> Ir.program_to_json
             |> Yojson.Safe.pretty_to_string
         | Gate_fidelity ->
             compile_gate_json spec (read_parameter_file (Option.get opts.parameter_file))
             |> Ir.program_to_json
             |> Yojson.Safe.pretty_to_string
         | _ ->
             let program =
               match (opts.mode, opts.charge_offsets) with
               | Energy_spectrum, None when not opts.spectrum -> compile_ec spec
               | Static_demo, None when not opts.spectrum -> compile_static_demo spec
               | Eigen_hamiltonian, offsets ->
                   compile_hamiltonian ?charge_offsets:offsets ~spectrum:opts.spectrum
                     ~coupling:opts.coupling spec
               | (Energy_spectrum | Static_demo), Some _ ->
                   input_error "--charge-offsets requires --hamiltonian"
               | (Energy_spectrum | Static_demo), None ->
                   input_error "--spectrum requires --hamiltonian"
               | (Parameter_patch | Flux_sweep | Driven_evolution | Gate_fidelity | Grid_compile | Qcis_compile), _ ->
                   assert false
             in
             Ir.to_string program
     in
     match opts.output with
     | Some path -> write_output path contents
     | None -> print_endline contents
   with
   | Input_error message ->
       Printf.eprintf "suquc: input error: %s\n%!" message;
       exit 1
   | Compilation.Incomplete_compilation incomplete ->
       Printf.eprintf "suquc: compilation error: %s\n%!"
         (Compilation.incomplete_message incomplete);
       exit 1
   | Compilation.Invalid_name message
   | Linalg.Invalid_unitary message
   | Compilation.Invalid_operation message ->
       Printf.eprintf "suquc: input error: %s\n%!" message;
       exit 1
   | Invalid_argument message ->
       Printf.eprintf "suquc: input error: %s\n%!" message;
       exit 1
   | Sys_error message ->
       Printf.eprintf "suquc: output error: %s\n%!" message;
       exit 1);
  flush stdout;
  flush stderr
