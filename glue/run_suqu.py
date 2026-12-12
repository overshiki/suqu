#!/usr/bin/env python3
"""Compile a Suqu circuit, execute its IR, and emit structured JSON results.

The two stages are deliberately invoked without a shell.  Compiler and engine
stderr is forwarded with the failing stage identified, temporary IR is removed
on every path, and no success-looking JSON is emitted after a failure.

Example:
    python3 glue/run_suqu.py examples/single_qubit.json
    python3 glue/run_suqu.py circuit.json -o results.json --keep-ir program.json

Exit status is the failing stage's nonzero status (or 1 for JSON/output
failures).  Usage errors use status 2.  Signals are mapped to 128 + signal.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence


class GlueError(Exception):
    """A controlled input/output failure with an associated exit status."""

    def __init__(self, message: str, status: int = 1):
        super().__init__(message)
        self.status = status


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_compiler() -> str:
    executable = project_root() / "_build" / "default" / "suqu" / "bin" / "suquc.exe"
    return str(executable) if executable.is_file() else "suquc"


def default_engine() -> str:
    executable = project_root() / "_build_cpp" / "suqu_engine"
    return str(executable) if executable.is_file() else "suqu_engine"


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="suqu",
        description="Run suquc followed by suqu_engine and emit JSON results.",
    )
    parser.add_argument("input", help="Circuit specification JSON")
    parser.add_argument(
        "-o", "--output", metavar="PATH", help="Write result JSON here instead of stdout"
    )
    parser.add_argument(
        "--compiler", default=default_compiler(), help="suquc executable (default: project build or PATH)"
    )
    parser.add_argument(
        "--engine", default=default_engine(), help="suqu_engine executable (default: project build or PATH)"
    )
    parser.add_argument(
        "--compiler-arg", action="append", default=[], metavar="ARG",
        help="Additional suquc option; repeat for multiple options (advanced usage)",
    )
    parser.add_argument(
        "--keep-ir", metavar="PATH", help="Retain the generated IR at this path"
    )
    parser.add_argument(
        "--pretty", action="store_true", help="Indent result JSON for readability"
    )
    return parser


def write_json(path: str | None, result: dict, pretty: bool) -> None:
    try:
        text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None)
    except (TypeError, ValueError) as exc:
        raise GlueError(f"cannot encode result JSON: {exc}") from exc
    text += "\n"
    if path is None:
        try:
            sys.stdout.write(text)
            sys.stdout.flush()
        except (OSError, BrokenPipeError) as exc:
            raise GlueError(f"cannot write results to stdout: {exc}") from exc
        return

    # Replace a destination atomically when possible, so an encoding or write
    # failure does not leave a partial results file mistaken for a valid run.
    destination = Path(path)
    temporary = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except (OSError, ValueError) as exc:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise GlueError(f"cannot write result file {path}: {exc}") from exc


def launch(stage: str, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, text=True, capture_output=True, check=False)
    except OSError as exc:
        raise GlueError(f"{stage} could not be started: {command[0]}: {exc}") from exc


def check_stage(stage: str, result: subprocess.CompletedProcess[str]) -> None:
    if result.stdout:
        # Compiler output should be empty with --output.  Preserve unexpected
        # stdout on stderr rather than contaminating the JSON results stream.
        print(f"{stage} stdout:", file=sys.stderr)
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", file=sys.stderr)
    if result.returncode == 0:
        if result.stderr:
            # Warnings from a successful stage are not fatal and remain visible.
            print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
        return
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
    print(f"suqu: {stage} failed with status {result.returncode}", file=sys.stderr)
    status = result.returncode if result.returncode > 0 else 128 - result.returncode
    raise GlueError("", status=status)


def run_pipeline(args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="suqu-") as directory:
        ir_path = Path(directory) / "program.ir.json"
        compiler = launch(
            "compiler",
            [args.compiler, args.input, *args.compiler_arg, "--output", str(ir_path)],
        )
        check_stage("compiler", compiler)
        try:
            if not ir_path.is_file():
                raise GlueError("compiler succeeded without producing its IR output")
            if args.keep_ir is not None:
                destination = Path(args.keep_ir)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=destination.parent,
                    prefix=f".{destination.name}.", suffix=".tmp", delete=False
                ) as handle:
                    retained_temporary = Path(handle.name)
                    with ir_path.open("r", encoding="utf-8") as source:
                        shutil.copyfileobj(source, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                try:
                    os.replace(retained_temporary, destination)
                except OSError:
                    retained_temporary.unlink(missing_ok=True)
                    raise
        except OSError as exc:
            raise GlueError(f"cannot retain or inspect generated IR: {exc}") from exc

        engine = launch("engine", [args.engine, str(ir_path)])
        if engine.returncode != 0:
            check_stage("engine", engine)
        # On success, engine stdout is data, not a diagnostic to forward.
        if engine.stderr:
            print(engine.stderr, end="" if engine.stderr.endswith("\n") else "\n", file=sys.stderr)
        try:
            result = json.loads(engine.stdout)
        except json.JSONDecodeError as exc:
            raise GlueError(
                f"engine succeeded but produced invalid result JSON: {exc}"
            ) from exc
        if not isinstance(result, dict):
            raise GlueError("engine result JSON must be an object")
        return result


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        result = run_pipeline(args)
        write_json(args.output, result, args.pretty)
        return 0
    except GlueError as exc:
        if str(exc):
            print(f"suqu: {exc}", file=sys.stderr)
        return exc.status


if __name__ == "__main__":
    raise SystemExit(main())
