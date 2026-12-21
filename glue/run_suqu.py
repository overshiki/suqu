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
        """Store the user-facing message and process exit status."""
        super().__init__(message)
        self.status = status


def project_root() -> Path:
    """Repository root (parent of the glue directory)."""
    return Path(__file__).resolve().parents[1]


def default_compiler() -> str:
    """Prefer the local dune build of suquc, falling back to PATH."""
    executable = project_root() / "_build" / "default" / "suqu" / "bin" / "suquc.exe"
    return str(executable) if executable.is_file() else "suquc"


def default_engine() -> str:
    """Prefer the local C++ build of suqu_engine, falling back to PATH."""
    executable = project_root() / "_build_cpp" / "suqu_engine"
    return str(executable) if executable.is_file() else "suqu_engine"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the two-stage compile-and-run wrapper."""
    parser = argparse.ArgumentParser(
        prog="suqu",
        description="Run suquc followed by suqu_engine and emit JSON results.",
    )
    parser.add_argument(
        "input", nargs="?", default=None,
        help="Circuit specification JSON (omit when forwarding --grid to suquc)",
    )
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
        "--target", choices=["cpu", "cuda"], default=None,
        help="Compile a fused program for this backend target (queries engine capabilities)",
    )
    parser.add_argument(
        "--capabilities", metavar="PATH", default=None,
        help="Explicit backend capabilities JSON (default: query --engine --capabilities)",
    )
    parser.add_argument(
        "--manifest", metavar="PATH", default=None,
        help="Write the compiler's parallel-grid result manifest here",
    )
    parser.add_argument(
        "--pretty", action="store_true", help="Indent result JSON for readability"
    )
    return parser


def write_json(path: str | None, result: dict, pretty: bool) -> None:
    """Emit result JSON to stdout, or atomically replace a destination file."""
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
    """Run one stage without a shell, converting spawn failures to GlueError."""
    try:
        return subprocess.run(command, text=True, capture_output=True, check=False)
    except OSError as exc:
        raise GlueError(f"{stage} could not be started: {command[0]}: {exc}") from exc


def check_stage(stage: str, result: subprocess.CompletedProcess[str]) -> None:
    """Forward diagnostics and raise GlueError when a stage exits nonzero."""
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


def copy_atomic(source: Path, destination: Path) -> None:
    """Copy via a temporary file + os.replace so partial files never survive."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent,
        prefix=f".{destination.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        with source.open("r", encoding="utf-8") as src:
            shutil.copyfileobj(src, handle)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, destination)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def discover_capabilities(engine: str, directory: Path) -> Path | None:
    """Query `<engine> --capabilities`; return None if unsupported."""
    try:
        proc = subprocess.run(
            [engine, "--capabilities"],
            text=True, capture_output=True, check=False, timeout=15.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    caps_path = directory / "capabilities.json"
    caps_path.write_text(json.dumps(parsed), encoding="utf-8")
    return caps_path


def merge_envelope_results(result: dict) -> dict:
    """Flatten a multi-program engine envelope into one label -> value object."""
    if "results" not in result or "version" not in result:
        return result
    if not isinstance(result["results"], list):
        raise GlueError("engine envelope field 'results' must be an array")
    merged: dict = {}
    for sub in result["results"]:
        if not isinstance(sub, dict):
            raise GlueError("engine envelope results must be objects")
        for key, value in sub.items():
            if key in merged:
                raise GlueError(f"duplicate result label across chunks: {key}")
            merged[key] = value
    return merged


def run_pipeline(args: argparse.Namespace) -> dict:
    """Compile to a temporary IR, execute it, and return the parsed engine JSON."""
    has_grid = any(
        arg == "--grid" or arg.startswith("--grid=") for arg in args.compiler_arg
    )
    if args.input is None and not has_grid:
        raise GlueError(
            "missing input circuit JSON (or forward --grid via --compiler-arg)", status=2
        )
    with tempfile.TemporaryDirectory(prefix="suqu-") as directory:
        work = Path(directory)
        ir_path = work / "program.ir.json"
        compiler_cmd = [args.compiler]
        if args.input is not None:
            compiler_cmd.append(args.input)
        compiler_cmd.extend(args.compiler_arg)
        if args.target is not None:
            compiler_cmd.append(f"--target={args.target}")
            caps_path = (
                Path(args.capabilities)
                if args.capabilities is not None
                else discover_capabilities(args.engine, work)
            )
            if caps_path is not None:
                compiler_cmd.append(f"--capabilities={caps_path}")
            manifest_tmp = work / "manifest.json"
            compiler_cmd.extend(["--manifest", str(manifest_tmp)])
        compiler_cmd.extend(["--output", str(ir_path)])

        compiler = launch("compiler", compiler_cmd)
        check_stage("compiler", compiler)
        try:
            if not ir_path.is_file():
                raise GlueError("compiler succeeded without producing its IR output")
            if args.keep_ir is not None:
                copy_atomic(ir_path, Path(args.keep_ir))
            if args.target is not None and args.manifest is not None:
                manifest_tmp = work / "manifest.json"
                if manifest_tmp.is_file():
                    copy_atomic(manifest_tmp, Path(args.manifest))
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
        if args.target is not None:
            result = merge_envelope_results(result)
        return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: parse, compile+run, write JSON, map errors to statuses."""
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
