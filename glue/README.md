# Suqu compiler-to-engine runner

`run_suqu.py` invokes `suquc`, writes its IR to a temporary file, executes the
C++ engine, validates the resulting JSON, and emits a structured result object.
It does not invoke a shell or require the Python `pysuqu` package.

## Usage

From the project root:

```sh
python3 glue/run_suqu.py examples/single_qubit.json
python3 glue/run_suqu.py circuit.json --pretty -o results.json
python3 glue/run_suqu.py circuit.json --keep-ir program.ir.json
python3 glue/run_suqu.py circuit.json --compiler-arg=--static-demo
```

The default compiler is the project-built `suquc.exe` when present, otherwise
`suquc` on `PATH`. The default engine is `_build_cpp/suqu_engine` when present,
otherwise `suqu_engine` on `PATH`. Repeatable `--compiler-arg=OPTION` forwards
advanced compiler options; the equals-sign form is required when the option
starts with `-`. `--static-demo` is a deterministic numerical regression mode,
not a completed transmon Hamiltonian compiler.

For parallel device/parameter grids compiled by `suquc --grid`, pass
`--target cpu|cuda` (queries `<engine> --capabilities` automatically, or use
`--capabilities <path>`) and `--manifest <path>` to retain the structured result
manifest. Multi-chunk envelopes are flattened into a single result object:

```sh
python3 glue/run_suqu.py --target cuda \
  --compiler-arg=--grid --compiler-arg=grid.json --manifest grid.manifest.json
```

Override the executables with:

```sh
python3 glue/run_suqu.py circuit.json \
  --compiler /path/to/suquc --engine /path/to/suqu_engine
```

On success, stdout is a JSON object mapping `store_result` labels to numerical
values. Real scalars are JSON numbers; non-real scalars retain the IR's
`{"re": ..., "im": ...}` encoding. `-o`/`--output` writes the same JSON to a
file using an atomic replacement, and `--pretty` indents it. Diagnostics and
stage warnings go to stderr, never into the JSON stream.

Temporary IR is removed on success and failure. `--keep-ir` is the explicit
way to retain it; its destination is also replaced atomically.

## Failure behavior

- Compiler failure: forward its diagnostic, identify the compiler stage, and
  return its nonzero status.
- Engine failure: forward its diagnostic, identify the engine stage, and return
  its nonzero status.
- Missing executable, missing IR, malformed result JSON, or output failure:
  print a controlled error and return 1.
- Command-line usage errors: return 2.
- A stage terminated by signal `N`: return `128 + N`.

No successful result JSON is emitted after a failed stage.

## Test

The public glue integration test uses both the real toolchain and injected
failing stages:

```sh
python3 glue/test_run_suqu.py \
  _build/default/suqu/bin/suquc.exe _build_cpp/suqu_engine \
  examples/single_qubit.json --glue glue/run_suqu.py
```

It also runs as the `structured_glue_pipeline` CTest target and through
`dune test`.
