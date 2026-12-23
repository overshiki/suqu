"""Format/target selection and the generic ``suqu`` Python namespace.

The Suqu compiler accepts several *formats* (syntax) and *instruction-set
targets* (physical lowering).  This module makes that distinction explicit in
the Python demo:

* formats: ``qcis``, ``suqu-json`` (target-independent abstract programs), and
  ``ashn-json`` (AshN-native physical programs);
* targets: ``qcis`` and ``ashn``.

``run_program`` and ``compile_program`` submit a program to
``suquc --format <format> --target <target>`` and decode the result with the
same trace/measurement helpers as ``run_qcis``.  ``run_qcis`` remains available
and returns a compatible result object.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .ashn import AshnFormatError, AshnProgram, build_ashn_calibration
from .circuit import CircuitError
from .qcis import (
    QcisError,
    QcisFormatError,
    QcisProgram,
    QcisResult,
    build_calibration,
    format_qcis,
    make_envelope,
    _decode_density_payload,
    _decode_scalar,
    _decode_trace,
    _density_terminal_measurements,
    _measurement_float,
)
from .run import Engine, SuquError, SuquResult, find_compiler

__all__ = [
    "AUTO",
    "SUPPORTED_FORMATS",
    "SUPPORTED_TARGETS",
    "ALLOWED_FORMAT_TARGETS",
    "AbstractProgram",
    "AshnProgram",
    "CompiledProgram",
    "ProgramResult",
    "QcisResult",
    "SuquCompileError",
    "UnsupportedSelection",
    "compile_program",
    "run_program",
    "allowed_targets",
    "infer_format",
    "validate_selection",
    "build_ashn_calibration",
]

AUTO = "auto"
SUPPORTED_FORMATS = ("qcis", "suqu-json", "ashn-json")
SUPPORTED_TARGETS = ("qcis", "ashn")
ALLOWED_FORMAT_TARGETS = {
    "qcis": ("qcis",),
    "suqu-json": ("qcis", "ashn"),
    "ashn-json": ("ashn",),
}
ProgramResult = QcisResult


class UnsupportedSelection(ValueError):
    """Invalid or unsupported (format, target) selection."""


class SuquCompileError(CircuitError):
    """The selected suquc format/target rejected the program."""

    def __init__(
        self,
        message: str,
        *,
        command: Sequence[str] | None = None,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.command = tuple(command or ())
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def allowed_targets(fmt: str) -> tuple[str, ...]:
    """Return the targets compatible with a format."""
    try:
        return ALLOWED_FORMAT_TARGETS[fmt]
    except KeyError as exc:
        raise UnsupportedSelection(
            f"unknown format {fmt!r}; expected one of {SUPPORTED_FORMATS}"
        ) from exc


def validate_selection(fmt: str, target: str) -> tuple[str, str]:
    """Validate and normalize one (format, target) pair."""
    if fmt not in SUPPORTED_FORMATS:
        raise UnsupportedSelection(
            f"unknown format {fmt!r}; expected one of {SUPPORTED_FORMATS}"
        )
    if target not in SUPPORTED_TARGETS:
        raise UnsupportedSelection(
            f"unknown target {target!r}; expected one of {SUPPORTED_TARGETS}"
        )
    if target not in ALLOWED_FORMAT_TARGETS[fmt]:
        raise UnsupportedSelection(
            f"format {fmt!r} is not compatible with target {target!r} "
            f"(supported targets: {ALLOWED_FORMAT_TARGETS[fmt]})"
        )
    return fmt, target


def _finite(value: Any, *, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _complex_json(value: complex) -> Any:
    number = complex(value)
    if abs(number.imag) == 0.0:
        return float(number.real)
    return {"re": float(number.real), "im": float(number.imag)}


def _encode_matrix(matrix: Any) -> list[list[Any]]:
    rows = np_array(matrix)
    if rows.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    return [[_complex_json(rows[i, j]) for j in range(rows.shape[1])] for i in range(rows.shape[0])]


def np_array(matrix: Any) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - demo always has numpy
        raise RuntimeError("numpy is required for matrix helpers") from exc
    array = np.asarray(matrix, dtype=complex)
    return array


@dataclass
class AbstractProgram:
    """Builder for target-independent ``suqu-json`` abstract programs."""

    operations: list[dict[str, Any]] = field(default_factory=list)
    qubits: list[str] | None = None

    def declare(self, *qubits: str) -> "AbstractProgram":
        """Declare the legal qubit names (checked by the parser)."""
        self.qubits = [str(qubit) for qubit in qubits]
        return self

    def u3(
        self,
        qubit: str,
        theta: float,
        phi: float,
        lambda_: float,
    ) -> "AbstractProgram":
        """Append abstract U3(theta, phi, lambda) on one qubit."""
        self.operations.append(
            {
                "op": "Abstract.U3",
                "qubits": [str(qubit)],
                "theta": _finite(theta, what="theta"),
                "phi": _finite(phi, what="phi"),
                "lambda": _finite(lambda_, what="lambda"),
            }
        )
        return self

    def su2(self, qubit: str, matrix: Any) -> "AbstractProgram":
        """Append an explicit 2x2 SU(2) matrix gate on one qubit."""
        encoded = _encode_matrix(matrix)
        if len(encoded) != 2 or any(len(row) != 2 for row in encoded):
            raise ValueError("SU2 expects a 2x2 matrix")
        self.operations.append(
            {"op": "Abstract.SU2", "qubits": [str(qubit)], "matrix": encoded}
        )
        return self

    def b(self, q0: str, q1: str) -> "AbstractProgram":
        """Append the abstract B gate on an ordered qubit pair."""
        return self.named(q0, q1, "B")

    def named(self, q0: str, q1: str, name: str) -> "AbstractProgram":
        """Append a named two-qubit gate (B, CZ, CNOT, iSWAP, SWAP, or a paper gate).

        Paper Table 1 gates not directly accepted by the suqu-json parser are
        emitted as their canonical ``Abstract.Weil`` coordinates.
        """
        key = name.upper()
        direct = {
            "B": "Abstract.B",
            "CZ": "Abstract.CZ",
            "CNOT": "Abstract.CNOT",
            "CX": "Abstract.CX",
            "ISWAP": "Abstract.iSWAP",
            "SWAP": "Abstract.SWAP",
        }
        if key in direct:
            self.operations.append(
                {"op": direct[key], "qubits": [str(q0), str(q1)]}
            )
            return self
        weyl = {
            "SQRT_ISWAP": (math.pi / 8.0, math.pi / 8.0, 0.0),
            "SQRTISWAP": (math.pi / 8.0, math.pi / 8.0, 0.0),
            "SWAP1_4": (math.pi / 16.0, math.pi / 16.0, math.pi / 16.0),
            "SQRT_SWAP": (math.pi / 8.0, math.pi / 8.0, math.pi / 8.0),
            "CV": (math.pi / 8.0, 0.0, 0.0),
            "ECP_DAG": (math.pi / 4.0, math.pi / 8.0, -math.pi / 8.0),
            "QFT": (math.pi / 4.0, math.pi / 4.0, math.pi / 8.0),
        }
        if key not in weyl:
            raise ValueError(f"unknown abstract two-qubit gate {name!r}")
        a, b, c = weyl[key]
        return self.weil(q0, q1, a, b, c)

    def weil(
        self,
        q0: str,
        q1: str,
        a: float,
        b: float,
        c: float,
    ) -> "AbstractProgram":
        """Append an abstract Weyl canonical gate on two qubits."""
        self.operations.append(
            {
                "op": "Abstract.Weil",
                "qubits": [str(q0), str(q1)],
                "a": _finite(a, what="a"),
                "b": _finite(b, what="b"),
                "c": _finite(c, what="c"),
            }
        )
        return self

    def matrix4(self, q0: str, q1: str, matrix: Any) -> "AbstractProgram":
        """Append an explicit 4x4 abstract SU(4) matrix gate."""
        encoded = _encode_matrix(matrix)
        if len(encoded) != 4 or any(len(row) != 4 for row in encoded):
            raise ValueError("Matrix4 expects a 4x4 matrix")
        self.operations.append(
            {
                "op": "Abstract.Matrix4",
                "qubits": [str(q0), str(q1)],
                "matrix": encoded,
            }
        )
        return self

    def barrier(self, *qubits: str) -> "AbstractProgram":
        """Append a scheduling barrier."""
        if not qubits:
            raise ValueError("barrier needs at least one qubit")
        self.operations.append(
            {"op": "Abstract.Barrier", "qubits": [str(qubit) for qubit in qubits]}
        )
        return self

    def idle(self, qubit: str, duration_ns: float) -> "AbstractProgram":
        """Append an idle of positive duration in ns."""
        duration = _finite(duration_ns, what="duration_ns")
        if duration <= 0.0:
            raise ValueError("duration_ns must be positive")
        self.operations.append(
            {
                "op": "Abstract.Idle",
                "qubits": [str(qubit)],
                "duration_ns": duration,
            }
        )
        return self

    def measure(self, *qubits: str) -> "AbstractProgram":
        """Append a terminal measurement over one or more qubits."""
        if not qubits:
            raise ValueError("measure needs at least one qubit")
        self.operations.append(
            {"op": "Abstract.Measure", "qubits": [str(qubit) for qubit in qubits]}
        )
        return self

    def to_json(self) -> dict[str, Any]:
        """Return the suqu-json document."""
        document: dict[str, Any] = {"version": 1}
        if self.qubits is not None:
            document["qubits"] = list(self.qubits)
        document["operations"] = list(self.operations)
        return document

    def text(self) -> str:
        """Serialize as strict JSON."""
        return json.dumps(self.to_json(), allow_nan=False, indent=2) + "\n"

    def __str__(self) -> str:  # pragma: no cover - convenience
        """Return serialized JSON text."""
        return self.text()


@dataclass
class CompiledProgram:
    """Result of one ``suquc --format ... --target ...`` compilation."""

    format: str
    target: str
    frame: str
    source: str
    calibration: Mapping[str, Any]
    ir: Mapping[str, Any]
    command: tuple[str, ...]
    compile_seconds: float


def infer_format(program: Any, target: str = "ashn") -> str:
    """Infer the program format from a builder, mapping, text, path, or JSON."""
    return _load_program(program, target, None)[0]


def _infer_format(
    program: Any,
    target: str,
    source: str,
    parsed: Any,
) -> str:
    if isinstance(program, AshnProgram):
        return "ashn-json"
    if isinstance(program, AbstractProgram):
        return "suqu-json"
    if isinstance(program, QcisProgram) or isinstance(program, (list, tuple)):
        return "qcis"
    if isinstance(parsed, Mapping):
        operations = parsed.get("operations")
        if isinstance(operations, list):
            names = []
            for operation in operations:
                if isinstance(operation, Mapping):
                    value = operation.get("op", operation.get("name"))
                    if isinstance(value, str):
                        names.append(value)
            if any(name.startswith("Ashn.") for name in names):
                return "ashn-json"
            if any(name.startswith("Abstract.") for name in names):
                return "suqu-json"
        return "suqu-json"
    if isinstance(program, Path) and program.suffix.lower() == ".qcis":
        return "qcis"
    if isinstance(program, Path) and program.suffix.lower() == ".json":
        return "suqu-json"
    if parsed is None:
        return "qcis" if target == "qcis" else "suqu-json"
    return "qcis"


def _load_program(
    program: Any,
    target: str,
    fmt: str | None,
) -> tuple[str, str, Any]:
    parsed: Any = None
    if isinstance(program, AshnProgram):
        source = program.text()
        parsed = program.to_json()
    elif isinstance(program, AbstractProgram):
        source = program.text()
        parsed = program.to_json()
    elif isinstance(program, QcisProgram):
        source = program.text()
    elif isinstance(program, Path):
        source = program.read_text(encoding="utf-8")
        try:
            parsed = json.loads(source)
        except json.JSONDecodeError:
            parsed = None
    elif isinstance(program, Mapping):
        parsed = dict(program)
        source = json.dumps(parsed, allow_nan=False, indent=2) + "\n"
    elif isinstance(program, (list, tuple)):
        source = format_qcis(program)  # type: ignore[arg-type]
    elif isinstance(program, str):
        source = program
        stripped = source.lstrip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(source)
            except json.JSONDecodeError:
                parsed = None
    else:
        raise TypeError(
            "program must be a builder, JSON mapping/text/path, or QCIS text"
        )

    selected = fmt or AUTO
    if selected == AUTO or selected is None:
        selected = _infer_format(program, target, source, parsed)
    selected, target = validate_selection(selected, target)
    return selected, target, source


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def compile_program(
    program: Any,
    *,
    format: str | None = None,
    target: str = "qcis",
    calibration: Mapping[str, Any] | str | Path | None = None,
    devices: Any = None,
    circuit: Mapping[str, Any] | str | Path | None = None,
    frame: str | None = None,
    compiler: str | Path | None = None,
    ashn_options: Mapping[str, Any] | None = None,
) -> CompiledProgram:
    """Compile a program through the selected format and instruction-set target.

    ``devices`` can build a default calibration when ``calibration`` is None:
    QCIS devices use :func:`suqu_experiment.qcis.build_calibration`; AshN
    devices use :func:`build_ashn_calibration` (``ashn_options`` forwards
    options such as ``pairs`` and ``frame``).
    """
    fmt, target, source = _load_program(program, target, format)
    if frame is not None and frame not in ("rotating", "lab"):
        raise ValueError(f"frame must be 'rotating' or 'lab', got {frame!r}")

    if calibration is None:
        if devices is None:
            raise ValueError(
                "compile_program needs calibration=... or devices=... to build one"
            )
        if target == "qcis":
            calibration = build_calibration(devices, frame=frame or "rotating")
        else:
            options = dict(ashn_options or {})
            if frame is not None and "frame" not in options:
                options["frame"] = frame
            calibration = build_ashn_calibration(devices, **options)

    compiler_path = find_compiler(compiler)
    with tempfile.TemporaryDirectory(prefix="suqu-compile-") as tmp:
        directory = Path(tmp)
        program_path = directory / (
            "program.qcis" if fmt == "qcis" else "program.json"
        )
        program_path.write_text(source, encoding="utf-8")
        calibration_path = directory / "calibration.json"
        if isinstance(calibration, Path):
            calibration_doc = json.loads(calibration.read_text(encoding="utf-8"))
            _write_json(calibration_path, calibration_doc)
        elif isinstance(calibration, str):
            calibration_doc = json.loads(calibration)
            _write_json(calibration_path, calibration_doc)
        else:
            calibration_doc = dict(calibration)
            _write_json(calibration_path, calibration_doc)
        circuit_path: Path | None = None
        if circuit is not None:
            circuit_path = directory / "circuit.json"
            if isinstance(circuit, Path):
                circuit_doc = json.loads(circuit.read_text(encoding="utf-8"))
            elif isinstance(circuit, str):
                circuit_doc = json.loads(circuit)
            else:
                circuit_doc = dict(circuit)
            _write_json(circuit_path, circuit_doc)
        output_path = directory / "program.ir.json"

        command: list[str] = [str(compiler_path)]
        if circuit_path is not None:
            command.append(str(circuit_path))
        command += [
            "--format",
            fmt,
            "--target",
            target,
            str(program_path),
            "--calibration",
            str(calibration_path),
            "-o",
            str(output_path),
        ]
        if frame is not None:
            command += ["--frame", frame]
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
        )
        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise SuquCompileError(
                f"suquc failed for format={fmt!r} target={target!r}: {detail}",
                command=command,
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        try:
            ir = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SuquCompileError(
                f"suquc produced an unreadable IR: {exc}", command=command
            ) from exc
    effective_frame = frame or calibration_doc.get("frame", "rotating")
    return CompiledProgram(
        format=fmt,
        target=target,
        frame=effective_frame,
        source=source,
        calibration=calibration_doc,
        ir=ir,
        command=tuple(command),
        compile_seconds=elapsed,
    )


def _decode_result(
    compiled: CompiledProgram,
    result: SuquResult,
) -> QcisResult:
    import numpy as np

    values = result.values
    measurements: dict[str, float] = {}
    measurement_traces: dict[str, list[float]] = {}
    for key, value in values.items():
        if not key.startswith("measurement_"):
            continue
        if isinstance(value, list):
            trace = [_measurement_float(item) for item in value]
            if trace:
                measurement_traces[key] = trace
                measurements[key] = trace[-1]
        else:
            measurements[key] = _measurement_float(value)
    evolution_key: str | None = None
    time_points = None
    states = None
    densities = None
    for key in ("ashn_evolution", "qcis_evolution", "evolution"):
        payload = values.get(key)
        if not isinstance(payload, Mapping):
            continue
        kind = payload.get("kind")
        if kind is not None and kind not in ("evolution", "density_evolution"):
            continue
        points = payload.get("time_points")
        raw_states = payload.get("states")
        if points is not None:
            time_points = np.asarray(points, dtype=float)
        if isinstance(raw_states, list) and raw_states:
            decoded_states = []
            for state in raw_states:
                if isinstance(state, Mapping):
                    decoded_states.append(
                        np.asarray(
                            [_decode_scalar(item) for item in state.get("state", [])],
                            dtype=complex,
                        )
                    )
                else:
                    decoded_states.append(
                        np.asarray(
                            [_decode_scalar(item) for item in state],
                            dtype=complex,
                        )
                    )
            if decoded_states:
                states = np.asarray(decoded_states, dtype=complex)
        if payload.get("densities") is not None:
            density_points, densities = _decode_density_payload(payload)
            if density_points.size:
                time_points = density_points
            elif time_points is not None and time_points.size != densities.shape[0]:
                raise ValueError(
                    "evolution time_points and densities must have the same length"
                )
        evolution_key = key
        break
    final_state = states[-1] if states is not None and len(states) else None
    final_density = (
        densities[-1] if densities is not None and len(densities) else None
    )
    if final_density is not None:
        diagonal = np.real(np.diag(final_density))
        total = float(np.sum(diagonal))
        if total <= 0.0:
            raise ValueError("final density matrix has zero trace")
        populations = diagonal / total
    elif final_state is not None:
        populations = np.abs(final_state) ** 2
    else:
        populations = None
    if densities is not None and compiled.format == "qcis" and compiled.target == "qcis":
        derived_measurements, derived_traces = _density_terminal_measurements(
            compiled.calibration, compiled.source, densities
        )
        for label, value in derived_measurements.items():
            measurements.setdefault(label, value)
        for label, trace in derived_traces.items():
            measurement_traces.setdefault(label, trace.tolist())
    return QcisResult(
        result=result,
        program=compiled.ir,
        calibration=compiled.calibration,
        qcis=compiled.source,
        frame=compiled.frame,
        measurements=measurements,
        measurement_traces=measurement_traces,
        time_points=time_points,
        states=states,
        final_state=final_state,
        populations=populations,
        evolution_key=evolution_key,
        format=compiled.format,
        target=compiled.target,
        densities=densities,
        final_density=final_density,
    )


def run_program(
    program: Any,
    *,
    format: str | None = None,
    target: str = "qcis",
    calibration: Mapping[str, Any] | str | Path | None = None,
    devices: Any = None,
    circuit: Mapping[str, Any] | str | Path | None = None,
    frame: str | None = None,
    engine: str | Path | None = None,
    compiler: str | Path | None = None,
    timeout_s: float = 600.0,
    ashn_options: Mapping[str, Any] | None = None,
) -> QcisResult:
    """Compile and execute one program through the selected format/target.

    This is the generic counterpart of :func:`suqu_experiment.qcis.run_qcis`.
    It preserves the same result class and measurement/trace decoding, while
    recording ``format``, ``target``, and the submitted source text.
    """
    compiled = compile_program(
        program,
        format=format,
        target=target,
        calibration=calibration,
        devices=devices,
        circuit=circuit,
        frame=frame,
        compiler=compiler,
        ashn_options=ashn_options,
    )
    result = Engine(engine, timeout_s=timeout_s).run(compiled.ir)
    return _decode_result(compiled, result)
