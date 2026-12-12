# Running Suqu: write IR, call suqu_engine, read results.
#
# The engine is a separate process; every failure mode is converted into a
# typed exception carrying the engine's own message so the caller never has to
# parse stderr.
"""Subprocess glue between a Python program and the Suqu engine."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .ir import Program, suqu_error_message

__all__ = [
    "SuquError",
    "EngineNotFound",
    "SuquEngineError",
    "SuquInvalidProgram",
    "SuquResult",
    "Engine",
    "find_engine",
    "find_compiler",
    "run_program",
]


class SuquError(RuntimeError):
    """Base class for all Suqu interaction failures."""


class EngineNotFound(SuquError):
    """No ``suqu_engine`` binary could be located."""


class SuquEngineError(SuquError):
    """The engine ran but rejected the program (invalid IR / bad shapes)."""


class SuquInvalidProgram(SuquError):
    """The IR we produced is not even JSON / not what we intended to send."""


@dataclass
class SuquResult:
    """Decoded engine output plus the raw JSON for debugging."""

    values: Mapping[str, Any]
    raw: Mapping[str, Any]
    elapsed_s: float

    def vector(self, label: str) -> list[complex]:
        from .ir import decode_vector

        return decode_vector(self.values[label])

    def real_vector(self, label: str) -> list[float]:
        return [value.real for value in self.vector(label)]


def _project_root() -> Path:
    """Walk upwards looking for the Suqu checkout (has scripts/build_cpp.sh)."""
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "scripts" / "build_cpp.sh").is_file():
            return parent
    return Path.cwd()


def _candidates(name: str) -> list[Path]:
    """Search order: project build tree first, then PATH.

    The build tree wins so a developer editing Suqu always tests the binaries
    they just built, instead of a stale copy installed earlier.
    """
    root = _project_root()
    guesses = [
        root / "_build_cpp" / name,
        root / "_build" / "default" / "suqu" / "bin" / f"{name}.exe",
        root / "_build" / "install" / "default" / "bin" / name,
    ]
    on_path = shutil.which(name)
    if on_path:
        guesses.append(Path(on_path))
    return guesses


def find_engine(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise EngineNotFound(f"suqu_engine not found at {path}")
        return path
    env = os.environ.get("SUQU_ENGINE")
    if env:
        path = Path(env)
        if not path.is_file():
            raise EngineNotFound(f"SUQU_ENGINE points at {path}, which is not a file")
        return path
    for candidate in _candidates("suqu_engine"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise EngineNotFound(
        "could not find suqu_engine. Build it with ./scripts/build_cpp.sh, install it "
        "with ./scripts/install.sh, put it on PATH, or set SUQU_ENGINE=/path/to/suqu_engine"
    )


def find_compiler(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise EngineNotFound(f"suquc not found at {path}")
        return path
    env = os.environ.get("SUQU_COMPILER")
    if env:
        path = Path(env)
        if path.is_file():
            return path
    for candidate in _candidates("suquc"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise EngineNotFound(
        "could not find suquc. Install with ./scripts/install.sh, put it on PATH, "
        "or set SUQU_COMPILER=/path/to/suquc"
    )


class Engine:
    """A reusable handle to the engine binary."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        timeout_s: float = 600.0,
        keep_ir: Path | None = None,
    ) -> None:
        self.binary = find_engine(binary)
        self.timeout_s = timeout_s
        self.keep_ir = keep_ir

    def run(self, program: Program | Mapping[str, Any]) -> SuquResult:
        import time

        document = program.to_json() if isinstance(program, Program) else dict(program)
        try:
            text = json.dumps(document, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise SuquInvalidProgram(f"IR cannot be encoded as JSON: {error}") from error

        with tempfile.TemporaryDirectory() as directory:
            ir_path = Path(directory) / "program.ir.json"
            ir_path.write_text(text, encoding="utf-8")
            if self.keep_ir is not None:
                Path(self.keep_ir).write_text(text, encoding="utf-8")
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    [str(self.binary), str(ir_path)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired as error:
                raise SuquEngineError(
                    f"suqu_engine timed out after {self.timeout_s:g}s"
                ) from error
            elapsed = time.perf_counter() - started

        if completed.returncode != 0:
            message = suqu_error_message(completed.stderr) or (
                f"suqu_engine exited with status {completed.returncode}"
            )
            raise SuquEngineError(message)
        try:
            raw = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise SuquEngineError(
                f"suqu_engine produced invalid JSON: {error}; stdout={completed.stdout[:200]!r}"
            ) from error
        return SuquResult(values=raw, raw=raw, elapsed_s=elapsed)


def run_program(
    program: Program | Mapping[str, Any],
    *,
    binary: str | os.PathLike[str] | None = None,
    timeout_s: float = 600.0,
) -> SuquResult:
    return Engine(binary, timeout_s=timeout_s).run(program)
