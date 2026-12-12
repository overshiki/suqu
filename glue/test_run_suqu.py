#!/usr/bin/env python3
"""Integration tests for the public compiler -> engine glue command."""

import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


def invoke(glue, arguments):
    return subprocess.run(
        [sys.executable, str(glue), *map(str, arguments)],
        text=True,
        capture_output=True,
        check=False,
    )


def expect_success(result, label):
    assert result.returncode == 0, (label, result.returncode, result.stderr)
    assert result.stderr == "", (label, result.stderr)
    return json.loads(result.stdout)


def expect_failure(result, status, stage_text, label):
    assert result.returncode == status, (label, result.returncode, result.stderr)
    assert stage_text in result.stderr, (label, result.stderr)
    assert result.stdout == "", (label, result.stdout)


def executable(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def fake_stages(directory):
    compiler = directory / "compiler.py"
    engine = directory / "engine.py"
    executable(
        compiler,
        """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
if os.environ.get('FAKE_COMPILER_WARN'):
    print('injected compiler warning', file=sys.stderr)
if os.environ.get('FAKE_COMPILER_FAIL'):
    print('injected compiler failure', file=sys.stderr)
    raise SystemExit(7)
output = args[args.index('--output') + 1]
program = {'version': 1, 'operations': []}
with open(output, 'w') as handle:
    json.dump(program, handle)
""",
    )
    executable(
        engine,
        """#!/usr/bin/env python3
import os, sys
if os.environ.get('FAKE_ENGINE_FAIL'):
    print('injected engine failure', file=sys.stderr)
    raise SystemExit(9)
if os.environ.get('FAKE_ENGINE_INVALID'):
    print('not JSON')
    raise SystemExit(0)
print('{"complex":{"re":1.25,"im":-0.5}}')
""",
    )
    return compiler, engine


def test_success(glue, compiler, engine, example):
    result = invoke(glue, ["--compiler", compiler, "--engine", engine, example])
    results = expect_success(result, "real pipeline")
    assert results["ec_eigenvalues"]["eigenvalues"] == [1.521334253617467]

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "nested" / "results.json"
        ir = Path(directory) / "retained.json"
        result = invoke(
            glue,
            ["--compiler", compiler, "--engine", engine, "--pretty",
             "--keep-ir", ir, "--output", output, example],
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == ""
        assert json.loads(output.read_text()) == results
        program = json.loads(ir.read_text())
        assert program["version"] == 1 and len(program["operations"]) == 2
    print("PASS real glue pipeline, structured output, and retained IR")


def test_complex_and_failures(glue, example, real_compiler, real_engine):
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        compiler, engine = fake_stages(directory)
        result = invoke(glue, ["--compiler", compiler, "--engine", engine, example])
        results = expect_success(result, "complex glue output")
        assert results == {"complex": {"re": 1.25, "im": -0.5}}

        environment = os.environ.copy()
        for name, status, expected, stage in [
            ("FAKE_COMPILER_FAIL", 7, "compiler failed with status 7", "compiler"),
            ("FAKE_ENGINE_FAIL", 9, "engine failed with status 9", "engine"),
            ("FAKE_ENGINE_INVALID", 1, "invalid result JSON", "engine"),
        ]:
            environment[name] = "1"
            result = subprocess.run(
                [sys.executable, str(glue), "--compiler", str(compiler),
                 "--engine", str(engine), str(example)],
                env=environment, text=True, capture_output=True,
            )
            expect_failure(result, status, expected, stage)
            del environment[name]

        environment["FAKE_COMPILER_WARN"] = "1"
        warning = subprocess.run(
            [sys.executable, str(glue), "--compiler", str(compiler),
             "--engine", str(engine), str(example)],
            env=environment, text=True, capture_output=True,
        )
        assert warning.returncode == 0, warning.stderr
        assert "injected compiler warning" in warning.stderr
        assert json.loads(warning.stdout) == results
        del environment["FAKE_COMPILER_WARN"]

        missing = invoke(
            glue, ["--compiler", directory / "missing", "--engine", engine, example]
        )
        expect_failure(missing, 1, "compiler could not be started", "missing compiler")

        malformed = directory / "malformed.json"
        malformed.write_text("{", encoding="utf-8")
        malformed_result = invoke(glue, ["--compiler", real_compiler, "--engine", real_engine, malformed])
        expect_failure(malformed_result, 1, "compiler failed", "malformed real input")

        environment["FAKE_ENGINE_FAIL"] = "1"
        failed_output = directory / "must-not-exist.json"
        failed = subprocess.run(
            [sys.executable, str(glue), "--compiler", str(compiler),
             "--engine", str(engine), "--output", str(failed_output), str(example)],
            env=environment, text=True, capture_output=True,
        )
        expect_failure(failed, 9, "engine failed", "failed output")
        assert not failed_output.exists(), "failed pipeline created a result file"
        del environment["FAKE_ENGINE_FAIL"]

        # A directory is never a valid output file, and failure must not emit
        # successful JSON to stdout.
        output_failure = invoke(
            glue, ["--compiler", compiler, "--engine", engine, "--output", directory, example]
        )
        expect_failure(output_failure, 1, "cannot write result file", "output failure")
    print("PASS complex output and compiler/engine/JSON/output failure propagation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("example")
    parser.add_argument("--glue", required=True)
    args = parser.parse_args()
    test_success(Path(args.glue), args.compiler, args.engine, args.example)
    test_complex_and_failures(Path(args.glue), args.example, args.compiler, args.engine)


if __name__ == "__main__":
    main()
