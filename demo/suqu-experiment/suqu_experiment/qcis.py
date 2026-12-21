"""QCIS v1 front end: emit QCIS text, build calibration JSON, and run it.

The OCaml ``suquc --qcis --calibration [--frame ...]`` front end lowers the
QCIS v1 subset into one IR v1 program; this module is the thin Python layer
that emits the text and calibration table and decodes the engine result.

The calibration JSON is built from the demo device models (``Transmon`` /
``TwoLevel``): each qubit's ``f01_ghz`` and ``anharmonicity_ghz`` come from the
device eigenenergies, and default ``pi`` / ``pi_half`` envelopes are scaled so
that a resonant drive rotates by a pi / half-pi pulse with the device's
drive-operator coupling.  Couplers carry the explicit qubit pair, target mode
index and flux envelope; the flux amplitude is an ``Ej`` modulation in GHz
(2*pi*GHz inside the compiler).

A caller can also pass an explicit calibration mapping (already in the
schema documented in ``docs/qcis.md``) or a path to a JSON file.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .circuit import CircuitError, find_compiler
from .device import Device
from .ir import decode_complex
from .run import Engine, SuquResult
from .units import Frequency

__all__ = [
    "QCIS_GATES",
    "QcisCoupler",
    "QcisError",
    "QcisFormatError",
    "QcisProgram",
    "QcisResult",
    "build_calibration",
    "envelope_integral",
    "format_qcis",
    "make_envelope",
    "run_qcis",
]

#: Single-qubit gate opcodes accepted by the v1 QCIS subset.
QCIS_GATES = ("X", "Y", "X2P", "X2M", "Y2P", "Y2M")

_WAVEFORM_SHAPES = ("gaussian", "cosine", "square", "triangle")


class QcisError(RuntimeError):
    """Base error for QCIS emission or compilation failures."""


class QcisFormatError(QcisError, ValueError):
    """The program text is not in the supported QCIS v1 subset."""


def _is_qubit(name: str) -> bool:
    """True for a QCIS qubit token (Q followed by digits)."""
    return (
        isinstance(name, str)
        and len(name) >= 2
        and name[0] == "Q"
        and name[1:].isdigit()
    )


def _is_coupler(name: str) -> bool:
    """True for a QCIS coupler token (G followed by digits)."""
    return (
        isinstance(name, str)
        and len(name) >= 2
        and name[0] == "G"
        and name[1:].isdigit()
    )


def _is_readout(name: str) -> bool:
    """True for a QCIS readout-line token (R followed by digits)."""
    return (
        isinstance(name, str)
        and len(name) >= 2
        and name[0] == "R"
        and name[1:].isdigit()
    )


def _validate_qcis_line(line: str, number: int) -> str:
    """Validate one QCIS v1 line and return its stripped form (empty for comments)."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return stripped
    tokens = stripped.split()
    opcode = tokens[0]
    if opcode in QCIS_GATES:
        if len(tokens) != 2 or not _is_qubit(tokens[1]):
            raise QcisFormatError(
                f"QCIS line {number}: {opcode} takes exactly one Q qubit target"
            )
        return stripped
    if opcode == "CZ":
        if len(tokens) != 2 or not _is_coupler(tokens[1]):
            raise QcisFormatError(
                f"QCIS line {number}: CZ takes exactly one G coupler target"
            )
        return stripped
    if opcode == "B":
        if len(tokens) < 2:
            raise QcisFormatError(f"QCIS line {number}: barrier B needs targets")
        for target in tokens[1:]:
            if not (
                _is_qubit(target) or _is_coupler(target) or _is_readout(target)
            ):
                raise QcisFormatError(
                    f"QCIS line {number}: invalid barrier target {target!r}"
                )
        return stripped
    if opcode == "I":
        if len(tokens) != 3 or not _is_qubit(tokens[1]):
            raise QcisFormatError(
                f"QCIS line {number}: idle I takes a Q qubit and a duration"
            )
        try:
            duration = float(tokens[2])
        except ValueError as error:
            raise QcisFormatError(
                f"QCIS line {number}: invalid idle duration {tokens[2]!r}"
            ) from error
        if not math.isfinite(duration) or duration <= 0.0:
            raise QcisFormatError(
                f"QCIS line {number}: idle duration must be positive and finite"
            )
        return stripped
    if opcode == "M":
        if len(tokens) < 2:
            raise QcisFormatError(
                f"QCIS line {number}: measurement M needs at least one qubit"
            )
        seen: set[str] = set()
        for target in tokens[1:]:
            if not _is_qubit(target):
                raise QcisFormatError(
                    f"QCIS line {number}: invalid measurement target {target!r}"
                )
            if target in seen:
                raise QcisFormatError(
                    f"QCIS line {number}: duplicate measurement target {target!r}"
                )
            seen.add(target)
        return stripped
    raise QcisFormatError(
        f"QCIS line {number}: unsupported instruction {opcode!r}"
    )


def format_qcis(program: "QcisProgram | str | Sequence[str]") -> str:
    """Return validated QCIS v1 text (newline-terminated, or ``""`` if empty)."""
    if isinstance(program, QcisProgram):
        lines = list(program.instructions)
    elif isinstance(program, str):
        lines = program.splitlines()
    else:
        lines = list(program)
    validated = []
    for index, line in enumerate(lines, start=1):
        stripped = _validate_qcis_line(str(line), index)
        if stripped:
            validated.append(stripped)
    if not validated:
        return ""
    return "\n".join(validated) + "\n"


@dataclass
class QcisProgram:
    """Small builder for QCIS v1 text."""

    instructions: list[str] = field(default_factory=list)

    def gate(self, name: str, qubit: str) -> "QcisProgram":
        """Append one supported single-qubit native gate on a Qubit token."""
        opcode = name.upper()
        if opcode not in QCIS_GATES:
            raise QcisFormatError(f"unsupported single-qubit gate {name!r}")
        if not _is_qubit(qubit):
            raise QcisFormatError(f"invalid qubit {qubit!r}")
        self.instructions.append(f"{opcode} {qubit}")
        return self

    def cz(self, coupler: str) -> "QcisProgram":
        """Append CZ on a calibrated G coupler."""
        if not _is_coupler(coupler):
            raise QcisFormatError(f"invalid coupler {coupler!r}")
        self.instructions.append(f"CZ {coupler}")
        return self

    def barrier(self, *targets: str) -> "QcisProgram":
        """Append a B barrier separating parallel timing blocks."""
        if not targets:
            raise QcisFormatError("barrier needs at least one target")
        for target in targets:
            if not (
                _is_qubit(target) or _is_coupler(target) or _is_readout(target)
            ):
                raise QcisFormatError(f"invalid barrier target {target!r}")
        self.instructions.append("B " + " ".join(targets))
        return self

    def idle(self, qubit: str, duration_ns: float) -> "QcisProgram":
        """Append an idle I of positive duration on a qubit."""
        if not _is_qubit(qubit):
            raise QcisFormatError(f"invalid qubit {qubit!r}")
        duration = float(duration_ns)
        if not math.isfinite(duration) or duration <= 0.0:
            raise QcisFormatError("idle duration must be positive and finite")
        self.instructions.append(f"I {qubit} {duration_ns}")
        return self

    def measure(self, *qubits: str) -> "QcisProgram":
        """Append the terminal measurement M over one or more qubits."""
        if not qubits:
            raise QcisFormatError("measurement needs at least one qubit")
        self.instructions.append("M " + " ".join(qubits))
        return self

    def comment(self, text: str) -> "QcisProgram":
        """Append a "#" comment line (ignored by the compiler)."""
        self.instructions.append(f"# {text}".rstrip())
        return self

    def text(self) -> str:
        """Render and validate the program as QCIS v1 text."""
        return format_qcis(self)

    def __str__(self) -> str:  # pragma: no cover - convenience
        """Return the validated QCIS text."""
        return self.text()


@dataclass(frozen=True)
class QcisCoupler:
    """Coupler calibration descriptor (pair, target mode, flux envelope)."""

    name: str
    qubits: tuple[str, str]
    target_mode: int
    flux: Mapping[str, Any]


def make_envelope(
    shape: str = "cosine",
    duration_ns: float = 20.0,
    peak_amp: float = 1.0,
    *,
    sigma: float | None = None,
    drag_coeff: float = 0.0,
) -> dict[str, Any]:
    """Build a calibration envelope dictionary."""
    if shape not in _WAVEFORM_SHAPES:
        raise ValueError(
            f"shape must be one of {_WAVEFORM_SHAPES}, got {shape!r}"
        )
    duration = float(duration_ns)
    amplitude = float(peak_amp)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"duration_ns must be positive and finite, got {duration_ns!r}")
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError(f"peak_amp must be positive and finite, got {peak_amp!r}")
    if not math.isfinite(float(drag_coeff)):
        raise ValueError(f"drag_coeff must be finite, got {drag_coeff!r}")
    envelope: dict[str, Any] = {
        "shape": shape,
        "duration_ns": duration,
        "peak_amp": amplitude,
        "drag_coeff": float(drag_coeff),
    }
    if sigma is not None:
        value = float(sigma)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"sigma must be positive and finite, got {sigma!r}")
        envelope["sigma"] = value
    return envelope


def _envelope_dict(value: Any) -> dict[str, Any]:
    """Normalize an envelope override (mapping, calibration dict or demo Envelope)."""
    if isinstance(value, Mapping):
        source = dict(value)
        shape = source.get("shape", "cosine")
        duration = source.get("duration_ns", source.get("duration"))
        amplitude = source.get("peak_amp", source.get("amplitude"))
        sigma = source.get("sigma")
        drag = source.get("drag_coeff", source.get("drag", 0.0))
    else:
        shape = getattr(value, "shape", "cosine")
        duration = getattr(value, "duration_ns", getattr(value, "duration", None))
        amplitude = getattr(
            value, "peak_amp", getattr(value, "amplitude", None)
        )
        sigma = getattr(value, "sigma", None)
        drag = getattr(value, "drag_coeff", getattr(value, "drag", 0.0))
    if shape not in _WAVEFORM_SHAPES:
        raise ValueError(f"unknown envelope shape {shape!r}")
    if duration is None:
        raise ValueError("envelope is missing duration_ns")
    if amplitude is None:
        raise ValueError("envelope is missing peak_amp")
    return make_envelope(
        str(shape),
        float(duration),
        float(amplitude),
        sigma=None if sigma is None else float(sigma),
        drag_coeff=float(drag),
    )


def envelope_integral(envelope: Mapping[str, Any]) -> float:
    """Integral of the normalized baseband pulse shape over ``[0, duration]``."""
    shape = str(envelope["shape"])
    duration = float(envelope["duration_ns"])
    if shape == "square":
        return duration
    if shape == "cosine":
        return 0.5 * duration
    if shape == "triangle":
        return 0.5 * duration
    if shape == "gaussian":
        sigma = float(envelope.get("sigma", duration / 4.0))
        # Integral of exp(-(t-mu)^2/(2 sigma^2)) over [0, T] with mu=T/2.
        return sigma * math.sqrt(2.0 * math.pi) * math.erf(
            duration / (2.0 * math.sqrt(2.0) * sigma)
        )
    raise ValueError(f"unknown envelope shape {shape!r}")


def _coupling(device: Device) -> float:
    """Magnitude of the device's |0> <-> |1> drive coupling in the eigenbasis."""
    drive = np.asarray(device.drive_operator_eigenbasis(), dtype=complex)
    if drive.shape[0] < 2 or drive.shape[1] < 2:
        raise ValueError("device must have at least two levels")
    coupling = float(abs(drive[0, 1]))
    if coupling <= 0.0:
        raise ValueError("device drive operator has zero 0-1 coupling")
    return coupling


def _resolve_devices(
    devices: Device | Mapping[str, Device],
) -> list[tuple[str, Device, int]]:
    """Normalize devices to (qubit_name, device, mode_index) entries."""
    if isinstance(devices, Mapping):
        entries = []
        for index, (name, device) in enumerate(devices.items()):
            if not _is_qubit(name):
                raise ValueError(f"qubit name must match Q\\d+, got {name!r}")
            if not isinstance(device, Device):
                raise TypeError(f"device for {name!r} must be a Device")
            entries.append((name, device, index))
        if not entries:
            raise ValueError("at least one device is required")
        return entries
    if not isinstance(devices, Device):
        raise TypeError("devices must be a Device or a mapping name -> Device")
    return [("Q01", devices, 0)]


def _device_anharmonicity(device: Device, override: float | None) -> float:
    """Use the device's anharmonicity, or a finite default for a 2-level model."""
    if override is not None:
        value = float(override)
        if not math.isfinite(value):
            raise ValueError("anharmonicity_ghz must be finite")
        return value
    try:
        return float(device.anharmonicity.ghz)
    except Exception:
        # An ideal TwoLevel device has no anharmonicity; DRAG is disabled by
        # default, but the compiler's single-mode model needs a finite value.
        return -0.25


def _calibrated_envelope(
    shape: str,
    duration_ns: float,
    coupling: float,
    angle: float,
    *,
    sigma: float | None,
    drag_coeff: float,
    peak_amp: float | None,
) -> dict[str, Any]:
    """Build an envelope and scale its peak so the pulse area gives ``angle``."""
    envelope = make_envelope(
        shape,
        duration_ns,
        peak_amp if peak_amp is not None else 1.0,
        sigma=sigma,
        drag_coeff=drag_coeff,
    )
    if peak_amp is None:
        integral = envelope_integral(envelope)
        if integral <= 0.0:
            raise ValueError("envelope has zero integral")
        envelope["peak_amp"] = angle / (coupling * integral)
    return envelope


def build_calibration(
    devices: Device | Mapping[str, Device],
    *,
    frame: str = "rotating",
    pi: Any | None = None,
    pi_half: Any | None = None,
    envelopes: Mapping[str, Mapping[str, Any]] | None = None,
    couplers: Sequence[QcisCoupler | Mapping[str, Any]] = (),
    readout: Mapping[str, Any] | None = None,
    anharmonicity_ghz: Mapping[str, float] | float | None = None,
    default_shape: str = "cosine",
    default_duration_ns: float = 200.0,
    default_drag_coeff: float = 0.0,
) -> dict[str, Any]:
    """Build the calibration JSON schema from demo devices.

    ``devices`` is either one ``Transmon``/``TwoLevel`` (named ``Q01``) or a
    mapping such as ``{"Q01": d0, "Q02": d1}`` (mapping order defines the mode
    indices 0, 1, ...).  ``pi`` / ``pi_half`` override the default calibrated
    envelopes; when only one is supplied, the other is derived by halving or
    doubling ``peak_amp`` if their shape and duration match.  Per-qubit
    overrides live in ``envelopes[name] = {"pi": ..., "pi_half": ...}``.

    The default calibrated envelope is a 200 ns cosine: for the demo transmon
    that keeps the drive weak compared with the anharmonicity, so a ``pi``
    pulse leaves only ~1e-6 population in the second excited level.  Shorter
    defaults leak strongly into ``|2>`` unless the caller overrides the
    duration or supplies explicit envelopes.
    """
    if frame not in ("rotating", "lab"):
        raise ValueError(f"frame must be 'rotating' or 'lab', got {frame!r}")
    entries = _resolve_devices(devices)
    qubits: dict[str, Any] = {}
    envelopes = envelopes or {}
    anharmonicity_map = (
        dict(anharmonicity_ghz)
        if isinstance(anharmonicity_ghz, Mapping)
        else None
    )
    for name, device, mode in entries:
        coupling = _coupling(device)
        f01_ghz = float(device.f01.ghz)
        if not math.isfinite(f01_ghz) or f01_ghz <= 0.0:
            raise ValueError(f"device {name} has invalid f01 {f01_ghz!r} GHz")
        if anharmonicity_map is not None:
            anharm_override = anharmonicity_map.get(name)
        elif isinstance(anharmonicity_ghz, (int, float)) and not isinstance(
            anharmonicity_ghz, bool
        ):
            anharm_override = float(anharmonicity_ghz)
        else:
            anharm_override = None
        anharmonicity = _device_anharmonicity(device, anharm_override)

        per_qubit = dict(envelopes.get(name, {}))
        pi_override = per_qubit.get("pi", pi)
        half_override = per_qubit.get("pi_half", pi_half)
        if per_qubit:
            shape = str(per_qubit.get("shape", default_shape))
            duration = float(
                per_qubit.get("duration_ns", default_duration_ns)
            )
            sigma = per_qubit.get("sigma")
            drag = float(
                per_qubit.get("drag_coeff", default_drag_coeff)
            )
        else:
            shape = default_shape
            duration = float(default_duration_ns)
            sigma = None
            drag = float(default_drag_coeff)

        pi_env = (
            _envelope_dict(pi_override)
            if pi_override is not None
            else _calibrated_envelope(
                shape,
                duration,
                coupling,
                math.pi,
                sigma=sigma,
                drag_coeff=drag,
                peak_amp=None,
            )
        )
        if half_override is not None:
            half_env = _envelope_dict(half_override)
        else:
            half_env = dict(pi_env)
            half_env["peak_amp"] = 0.5 * float(pi_env["peak_amp"])
            if half_env["peak_amp"] <= 0.0:
                raise ValueError("pi_half peak_amp must be positive")
        if pi_override is None and half_override is not None:
            pi_env = dict(half_env)
            pi_env["peak_amp"] = 2.0 * float(half_env["peak_amp"])

        qubits[name] = {
            "mode": mode,
            "f01_ghz": f01_ghz,
            "anharmonicity_ghz": anharmonicity,
            "pi": pi_env,
            "pi_half": half_env,
        }

    couplers_json: dict[str, Any] = {}
    for coupler in couplers:
        if isinstance(coupler, QcisCoupler):
            name = coupler.name
            pair = list(coupler.qubits)
            target_mode = int(coupler.target_mode)
            flux_value: Any = coupler.flux
        elif isinstance(coupler, Mapping):
            source = dict(coupler)
            name = str(source.get("name", ""))
            raw_pair = source.get("qubits")
            if raw_pair is None and "pair" in source:
                raw_pair = source["pair"]
            if raw_pair is None or len(list(raw_pair)) != 2:
                raise ValueError(
                    f"coupler {name!r} needs a pair of two qubits"
                )
            pair = [str(item) for item in raw_pair]
            if "target_mode" not in source:
                raise ValueError(f"coupler {name!r} is missing target_mode")
            target_mode = int(source["target_mode"])
            if "flux" not in source:
                raise ValueError(f"coupler {name!r} is missing flux envelope")
            flux_value = source["flux"]
        else:
            raise TypeError("coupler must be QcisCoupler or mapping")
        if not _is_coupler(name):
            raise ValueError(f"coupler name must match G\\d+, got {name!r}")
        for endpoint in pair:
            if endpoint not in qubits:
                raise ValueError(
                    f"coupler {name!r} references unknown qubit {endpoint!r}"
                )
        couplers_json[name] = {
            "qubits": pair,
            "target_mode": target_mode,
            "flux": _envelope_dict(flux_value),
        }

    calibration: dict[str, Any] = {
        "frame": frame,
        "qubits": qubits,
    }
    if couplers_json:
        calibration["couplers"] = couplers_json
    if readout is not None:
        calibration["readout"] = dict(readout)
    return calibration


def _decode_scalar(value: Any) -> complex:
    """Decode one engine scalar as a complex number."""
    return decode_complex(value)


def _decode_trace(value: Any) -> np.ndarray:
    """Decode a scalar or list of scalars into a complex numpy array."""
    if isinstance(value, list):
        return np.asarray([_decode_scalar(item) for item in value], dtype=complex)
    return np.asarray([_decode_scalar(value)], dtype=complex)


def _measurement_float(value: Any) -> float:
    """Decode a real measurement probability, discarding tiny imaginary noise."""
    decoded = _decode_scalar(value)
    # Expectation values are real (projector probabilities); discard roundoff
    # imaginary noise but reject something that is genuinely complex.
    if abs(decoded.imag) > 1e-6:
        raise ValueError(
            f"expected a real measurement probability, got {decoded!r}"
        )
    return float(decoded.real)


@dataclass
class QcisResult:
    """Decoded result of one QCIS run."""

    result: SuquResult
    program: Mapping[str, Any]
    calibration: Mapping[str, Any]
    qcis: str
    frame: str
    measurements: dict[str, float]
    measurement_traces: dict[str, np.ndarray]
    time_points: np.ndarray
    states: np.ndarray | None
    final_state: np.ndarray | None
    populations: np.ndarray | None
    evolution_key: str | None = None
    format: str = "qcis"
    target: str = "qcis"

    def measurement(self, label: str) -> float:
        """Final probability stored under a measurement label."""
        return float(self.measurements[label])

    @property
    def source(self) -> str:
        """Submitted source program text (the ``qcis`` field kept for compatibility)."""
        return self.qcis


def run_qcis(
    program: "QcisProgram | str | Sequence[str]",
    *,
    calibration: Mapping[str, Any] | str | Path | None = None,
    devices: Device | Mapping[str, Device] | None = None,
    circuit: Mapping[str, Any] | str | Path | None = None,
    frame: str | None = None,
    engine: Engine | None = None,
    compiler: str | Path | None = None,
) -> QcisResult:
    """Compile a QCIS v1 program with ``suquc --qcis`` and run the engine.

    Either supply ``calibration`` (mapping or JSON path) or ``devices`` (used
    to build a calibration with :func:`build_calibration`).  For multi-mode
    programs with a calibrated ``CZ``, pass the coupled circuit spec as
    ``circuit`` (mapping or path).  ``frame`` overrides the calibration's
    default frame for this run.
    """
    if frame is not None and frame not in ("rotating", "lab"):
        raise ValueError(f"frame must be 'rotating' or 'lab', got {frame!r}")
    if isinstance(program, QcisProgram):
        qcis_text = program.text()
    elif isinstance(program, str):
        qcis_text = program if program.endswith("\n") or not program else program + "\n"
    else:
        qcis_text = format_qcis(list(program))

    if calibration is None:
        if devices is None:
            raise ValueError("either calibration or devices must be supplied")
        calibration_json = build_calibration(devices, frame=frame or "rotating")
    elif isinstance(calibration, (str, Path)):
        calibration_json = json.loads(Path(calibration).read_text(encoding="utf-8"))
    elif isinstance(calibration, Mapping):
        calibration_json = dict(calibration)
    else:
        raise TypeError("calibration must be a mapping or path")
    if not isinstance(calibration_json, Mapping):
        raise ValueError("calibration JSON must be an object")
    effective_frame = str(frame or calibration_json.get("frame", "rotating"))
    if effective_frame not in ("rotating", "lab"):
        raise ValueError(f"invalid frame {effective_frame!r}")

    compiler_binary = find_compiler(compiler)
    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        qcis_path = directory / "program.qcis"
        calibration_path = directory / "calibration.json"
        ir_path = directory / "program.ir.json"
        qcis_path.write_text(qcis_text, encoding="utf-8")
        calibration_path.write_text(
            json.dumps(calibration_json), encoding="utf-8"
        )
        command = [str(compiler_binary)]
        if circuit is not None:
            if isinstance(circuit, (str, Path)):
                command.append(str(circuit))
            elif isinstance(circuit, Mapping):
                circuit_path = directory / "circuit.json"
                circuit_path.write_text(json.dumps(circuit), encoding="utf-8")
                command.append(str(circuit_path))
            else:
                raise TypeError("circuit must be a mapping or path")
        command.extend(
            [
                "--qcis",
                str(qcis_path),
                "--calibration",
                str(calibration_path),
            ]
        )
        if frame is not None:
            command.extend(["--frame", frame])
        command.extend(["-o", str(ir_path)])
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise CircuitError(
                f"suquc failed ({completed.returncode}): {completed.stderr.strip()}"
            )
        program_json = json.loads(ir_path.read_text(encoding="utf-8"))

    runner = engine if engine is not None else Engine()
    result = runner.run(program_json)
    values = result.values

    measurements: dict[str, float] = {}
    measurement_traces: dict[str, np.ndarray] = {}
    for label, value in values.items():
        if not label.startswith("measurement_"):
            continue
        trace = _decode_trace(value)
        measurement_traces[label] = trace
        measurements[label] = _measurement_float(
            value[-1] if isinstance(value, list) else value
        )

    time_points = np.asarray([], dtype=float)
    states: np.ndarray | None = None
    evolution_key: str | None = None
    for key in ("qcis_evolution", "evolution"):
        if key in values:
            payload = values[key]
            if isinstance(payload, Mapping):
                time_points = np.asarray(
                    payload.get("time_points", []), dtype=float
                )
                raw_states = payload.get("states", [])
                decoded_states = []
                for state in raw_states:
                    decoded_states.append(
                        np.asarray(
                            [_decode_scalar(item) for item in state],
                            dtype=complex,
                        )
                    )
                if decoded_states:
                    states = np.asarray(decoded_states, dtype=complex)
                evolution_key = key
            break
    final_state = states[-1] if states is not None and len(states) else None
    populations = (
        np.abs(final_state) ** 2
        if final_state is not None
        else None
    )

    return QcisResult(
        result=result,
        program=program_json,
        calibration=json.loads(json.dumps(calibration_json)),
        qcis=qcis_text,
        frame=effective_frame,
        measurements=measurements,
        measurement_traces=measurement_traces,
        time_points=time_points,
        states=states,
        final_state=final_state,
        populations=populations,
        evolution_key=evolution_key,
    )
