# Running Suqu: write IR, call suqu_engine, read results.
#
# The engine is a separate process; every failure mode is converted into a
# typed exception carrying the engine's own message so the caller never has to
# parse stderr.
"""Subprocess glue between a Python program and the Suqu engine."""

from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import weakref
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
        """Decode a stored vector result by its label."""
        from .ir import decode_vector

        return decode_vector(self.values[label])

    def real_vector(self, label: str) -> list[float]:
        """Real parts of a stored vector result."""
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
    """Locate ``suqu_engine``: explicit path, SUQU_ENGINE, build tree, PATH."""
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
    """Locate ``suquc``: explicit path, SUQU_COMPILER, build tree, PATH."""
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


_SERVE_SUPPORT: dict[str, bool] = {}
_SERVE_SUPPORT_LOCK = threading.Lock()
_SHARED_WORKERS: dict[tuple[str, str], tuple["_PersistentWorker", int]] = {}
_SHARED_WORKERS_LOCK = threading.Lock()


def _worker_key(binary: Path) -> tuple[str, str]:
    """Sharing key: binary path plus GPU visibility, so CUDA contexts stay per-device."""
    return (str(binary.resolve()), os.environ.get("CUDA_VISIBLE_DEVICES", ""))


def _supports_serve(binary: Path) -> bool:
    """Probe (and cache) whether the engine binary supports ``--serve``."""
    key = str(binary.resolve())
    with _SERVE_SUPPORT_LOCK:
        if key in _SERVE_SUPPORT:
            return _SERVE_SUPPORT[key]
    supported = False
    try:
        proc = subprocess.run(
            [str(binary), "--help"], capture_output=True, text=True, timeout=10.0, check=False
        )
        supported = proc.returncode == 0 and "--serve" in proc.stdout
    except (OSError, subprocess.SubprocessError):
        supported = False
    with _SERVE_SUPPORT_LOCK:
        _SERVE_SUPPORT[key] = supported
    return supported


class _PersistentWorker:
    """A long-lived ``suqu_engine_cuda --serve`` subprocess.

    Reuses one CUDA context across ``Engine.run()`` calls. A daemon reader
    thread decodes framed responses so callers retain timeout enforcement.
    """

    def __init__(self, binary: Path) -> None:
        """Start the framed stdio worker and its daemon response reader."""
        self.binary = binary
        self._lock = threading.RLock()
        self._responses: queue.Queue[dict[str, Any] | BaseException] = queue.Queue()
        self._next_id = 0
        self._closed = False
        self._proc = subprocess.Popen(
            [str(binary), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    @property
    def alive(self) -> bool:
        """True while the worker process is running and not closed by us."""
        return not self._closed and self._proc.poll() is None

    def _read_loop(self) -> None:
        """Read length-prefixed JSON responses; propagate failure to waiters."""
        assert self._proc.stdout is not None
        try:
            while True:
                header = self._proc.stdout.read(4)
                if not header:
                    break
                if len(header) != 4:
                    raise SuquEngineError("truncated response frame header from engine")
                (length,) = struct.unpack("<I", header)
                payload = self._proc.stdout.read(length)
                if len(payload) != length:
                    raise SuquEngineError("truncated response frame payload from engine")
                self._responses.put(json.loads(payload))
        except BaseException as error:  # propagated to the waiting caller
            self._responses.put(error)
        finally:
            stderr = b""
            if self._proc.stderr is not None:
                try:
                    stderr = self._proc.stderr.read() or b""
                except OSError:
                    pass
            self._responses.put(
                SuquEngineError(
                    suqu_error_message(stderr.decode("utf-8", errors="replace"))
                    or f"suqu_engine serve worker exited with status {self._proc.poll()}"
                )
            )

    def run(self, ir_text: str, timeout_s: float) -> dict[str, Any]:
        """Submit one framed IR request and wait for its matching response."""
        with self._lock:
            if self._closed or self._proc.poll() is not None:
                raise SuquEngineError("suqu_engine serve worker is not running")
            self._next_id += 1
            req_id = f"req-{self._next_id}"
            body = (
                b'{"id":'
                + json.dumps(req_id).encode("utf-8")
                + b',"program":'
                + ir_text.encode("utf-8")
                + b"}"
            )
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.write(struct.pack("<I", len(body)) + body)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                self.close()
                raise SuquEngineError(f"suqu_engine serve worker pipe failed: {error}") from error

            try:
                item = self._responses.get(timeout=timeout_s)
            except queue.Empty as error:
                self.close()
                raise SuquEngineError(
                    f"suqu_engine timed out after {timeout_s:g}s"
                ) from error
            if isinstance(item, BaseException):
                self.close()
                raise item
            if item.get("id") != req_id:
                self.close()
                raise SuquEngineError("mismatched response id from suqu_engine serve worker")
            if not item.get("ok"):
                raise SuquEngineError(str(item.get("error", "unknown engine error")))
            result = item.get("result")
            if not isinstance(result, dict):
                raise SuquEngineError("suqu_engine serve worker returned a non-object result")
            return result

    def close(self) -> None:
        """Kill and reap the worker; idempotent and safe under the lock."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.SubprocessError:
                pass


def _acquire_worker(binary: Path) -> _PersistentWorker:
    """Return a shared persistent worker for ``(binary, GPU)``, refcount + 1.

    Sharing one worker per binary/device bounds CUDA context memory to a single
    context no matter how many short-lived ``Engine`` objects a process creates.
    """
    key = _worker_key(binary)
    with _SHARED_WORKERS_LOCK:
        entry = _SHARED_WORKERS.get(key)
        if entry is not None and entry[0].alive:
            worker, count = entry
            _SHARED_WORKERS[key] = (worker, count + 1)
            return worker
        worker = _PersistentWorker(binary)
        _SHARED_WORKERS[key] = (worker, 1)
        return worker


def _release_worker(binary: Path, worker: _PersistentWorker) -> None:
    """Drop one reference to a shared worker; close it at refcount zero."""
    key = _worker_key(binary)
    with _SHARED_WORKERS_LOCK:
        entry = _SHARED_WORKERS.get(key)
        if entry is None or entry[0] is not worker:
            worker.close()
            return
        count = entry[1] - 1
        if count <= 0:
            del _SHARED_WORKERS[key]
            worker.close()
        else:
            _SHARED_WORKERS[key] = (worker, count)


def _shutdown_all_workers() -> None:
    """atexit hook: close every persistent engine worker still registered."""
    with _SHARED_WORKERS_LOCK:
        workers = [worker for worker, _ in _SHARED_WORKERS.values()]
        _SHARED_WORKERS.clear()
    for worker in workers:
        worker.close()


atexit.register(_shutdown_all_workers)


class Engine:
    """A reusable handle to the engine binary.

    When the binary supports ``--serve`` (such as ``suqu_engine_cuda``),
    ``Engine`` instances in the same process share one reference-counted
    persistent worker per ``(binary, CUDA_VISIBLE_DEVICES)`` so repeated
    ``run()`` calls reuse a single CUDA context. Other binaries use one-shot
    subprocess execution as before.
    """

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        timeout_s: float = 600.0,
        keep_ir: Path | None = None,
    ) -> None:
        """Resolve the engine binary and configure timeout/IR retention."""
        self.binary = find_engine(binary)
        self.timeout_s = timeout_s
        self.keep_ir = keep_ir
        self._worker: _PersistentWorker | None = None
        self._release: weakref.finalize | None = None

    def close(self) -> None:
        """Release this handle's reference to a shared serve worker."""
        if self._release is not None and self._release.alive:
            self._release()
        self._worker = None

    def run(self, program: Program | Mapping[str, Any]) -> SuquResult:
        """Execute one IR program and return its decoded result."""
        document = program.to_json() if isinstance(program, Program) else dict(program)
        try:
            text = json.dumps(document, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise SuquInvalidProgram(f"IR cannot be encoded as JSON: {error}") from error

        use_worker = _supports_serve(self.binary)
        with tempfile.TemporaryDirectory() as directory:
            ir_path = Path(directory) / "program.ir.json"
            ir_path.write_text(text, encoding="utf-8")
            if self.keep_ir is not None:
                Path(self.keep_ir).write_text(text, encoding="utf-8")
            started = time.perf_counter()
            if use_worker:
                if self._worker is None or not self._worker.alive:
                    self.close()
                    self._worker = _acquire_worker(self.binary)
                    self._release = weakref.finalize(
                        self, _release_worker, self.binary, self._worker
                    )
                raw = self._worker.run(text, self.timeout_s)
                elapsed = time.perf_counter() - started
                return SuquResult(values=raw, raw=raw, elapsed_s=elapsed)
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
    """One-shot convenience wrapper around :class:`Engine`."""
    return Engine(binary, timeout_s=timeout_s).run(program)
