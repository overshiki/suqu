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

import copy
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
from .measure import trace_populations
from .run import Engine, SuquResult
from .units import Frequency

__all__ = [
    "QCIS_DEFERRED_OPCODES",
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
QCIS_GATES = (
    "X",
    "Y",
    "X2P",
    "X2M",
    "Y2P",
    "Y2M",
    "XY",
    "XY2P",
    "XY2M",
    "Z",
    "S",
    "SD",
    "T",
    "TD",
    "RZ",
    "H",
    "RX",
    "RY",
    "RXY",
    "LRU",
    "RST",
    "ERST",
)

#: Opcodes deliberately rejected by the QCIS v1 subset as explicitly deferred.
QCIS_DEFERRED_OPCODES = (
    "SET",
    "CMT",
    "SWP",
    "ISWP",
    "SISWP",
    "FSIM",
    "CP",
    "X12",
    "X23",
    "AXY",
    "DTN",
    "PLS",
    "PLSXY",
    "R",
)

#: Number of trailing radians arguments for each single-qubit gate opcode.
_SINGLE_QUBIT_ARGUMENTS = {
    "X": 0,
    "Y": 0,
    "X2P": 0,
    "X2M": 0,
    "Y2P": 0,
    "Y2M": 0,
    "XY": 1,
    "XY2P": 1,
    "XY2M": 1,
    "Z": 0,
    "S": 0,
    "SD": 0,
    "T": 0,
    "TD": 0,
    "RZ": 1,
    "H": 0,
    "RX": 1,
    "RY": 1,
    "RXY": 2,
    "LRU": 0,
    "RST": 0,
    "ERST": 0,
}

_SCALAR_WAVEFORM_SHAPES = (
    "gaussian",
    "cosine",
    "square",
    "triangle",
    "erf_flat_top",
)
_FLUX_WAVEFORM_SHAPES = ("table", "slepian")
_WAVEFORM_SHAPES = _SCALAR_WAVEFORM_SHAPES + _FLUX_WAVEFORM_SHAPES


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


def _quote(text: str) -> str:
    """Double-quote a token the way the OCaml front end's %S does."""
    return json.dumps(text)


def _line_error(number: int, message: str) -> None:
    raise QcisFormatError(f"QCIS line {number}: {message}")


def _require_qubit(number: int, role: str, token: str) -> None:
    if not _is_qubit(token):
        _line_error(
            number,
            f"invalid {role} {_quote(token)} (expected a Q target followed by digits)",
        )


def _require_coupler(number: int, token: str) -> None:
    if not _is_coupler(token):
        _line_error(
            number,
            f"invalid coupler target {_quote(token)} (expected a G target followed by digits)",
        )


def _parse_idle_duration(number: int, token: str) -> None:
    try:
        value: float | None = float(token)
    except ValueError:
        value = None
    if value is not None and math.isfinite(value) and value > 0.0:
        return
    if value is not None and math.isfinite(value):
        _line_error(number, f"idle duration {token} must be positive")
    _line_error(
        number,
        f"idle duration {_quote(token)} must be a positive finite number of nanoseconds",
    )


def _parse_finite_angle(number: int, what: str, token: str) -> None:
    try:
        value: float | None = float(token)
    except ValueError:
        value = None
    if value is None or not math.isfinite(value):
        _line_error(
            number, f"{what} {_quote(token)} must be a finite number of radians"
        )


def _validate_qcis_line(line: str, number: int) -> str:
    """Validate one QCIS v1 line and return its stripped form (empty for comments)."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return stripped
    tokens = stripped.split()
    opcode = tokens[0]
    if opcode in QCIS_GATES:
        arguments = tokens[1:]
        if opcode in ("XY", "XY2P", "XY2M"):
            if len(arguments) != 2:
                _line_error(
                    number,
                    f"instruction {_quote(opcode)} takes a Q target and an azimuth in radians",
                )
            _require_qubit(number, "qubit target", arguments[0])
            _parse_finite_angle(number, "XY azimuth", arguments[1])
        elif opcode == "RZ":
            if len(arguments) != 2:
                _line_error(
                    number,
                    'instruction "RZ" takes a Q target and an angle in radians',
                )
            _require_qubit(number, "qubit target", arguments[0])
            _parse_finite_angle(number, "RZ angle", arguments[1])
        elif opcode in ("RX", "RY"):
            if len(arguments) != 2:
                _line_error(
                    number,
                    f"instruction {_quote(opcode)} takes a Q target and an angle in radians",
                )
            _require_qubit(number, "qubit target", arguments[0])
            _parse_finite_angle(number, opcode, arguments[1])
        elif opcode == "RXY":
            if len(arguments) != 3:
                _line_error(
                    number,
                    'instruction "RXY" takes a Q target, an azimuth and an angle in radians',
                )
            _require_qubit(number, "qubit target", arguments[0])
            _parse_finite_angle(number, "RXY azimuth", arguments[1])
            _parse_finite_angle(number, "RXY angle", arguments[2])
        else:
            if len(arguments) != 1:
                _line_error(
                    number, f"instruction {_quote(opcode)} takes exactly one Q target"
                )
            _require_qubit(number, "qubit target", arguments[0])
        return stripped
    if opcode == "CZ":
        if len(tokens) != 2:
            _line_error(
                number, 'instruction "CZ" takes exactly one G coupler target'
            )
        _require_coupler(number, tokens[1])
        return stripped
    if opcode == "CNOT":
        if len(tokens) != 3:
            _line_error(
                number,
                'instruction "CNOT" takes two Q targets (control and target)',
            )
        _require_qubit(number, "control qubit target", tokens[1])
        _require_qubit(number, "target qubit target", tokens[2])
        if tokens[1] == tokens[2]:
            _line_error(
                number,
                f"CNOT control and target must be distinct qubits (got {_quote(tokens[1])})",
            )
        return stripped
    if opcode == "B":
        if len(tokens) < 2:
            _line_error(number, "barrier B requires at least one target")
        seen_barrier: set[str] = set()
        for target in tokens[1:]:
            if not (
                _is_qubit(target) or _is_coupler(target) or _is_readout(target)
            ):
                _line_error(
                    number,
                    f"invalid barrier target {_quote(target)} (expected Q, G, or R target)",
                )
            if target in seen_barrier:
                _line_error(number, f"duplicate barrier target {_quote(target)}")
            seen_barrier.add(target)
        return stripped
    if opcode == "I":
        if len(tokens) != 3:
            _line_error(
                number, 'instruction "I" takes a Q target and a duration in ns'
            )
        _require_qubit(number, "qubit target", tokens[1])
        _parse_idle_duration(number, tokens[2])
        return stripped
    if opcode in ("M", "MEASURE"):
        if len(tokens) < 2:
            _line_error(number, "measurement M requires at least one Q target")
        seen: set[str] = set()
        for target in tokens[1:]:
            _require_qubit(number, "qubit target", target)
            if target in seen:
                _line_error(number, f"duplicate measurement target {_quote(target)}")
            seen.add(target)
        return stripped
    if opcode in QCIS_DEFERRED_OPCODES:
        _line_error(
            number,
            f"unsupported QCIS instruction {_quote(opcode)} (not implemented in the QCIS v1 subset)",
        )
    _line_error(number, f"unsupported QCIS instruction {_quote(opcode)}")
    raise AssertionError("unreachable")


def format_qcis(program: "QcisProgram | str | Sequence[str]") -> str:
    """Return validated QCIS v1 text (newline-terminated, or ``""`` if empty)."""
    if isinstance(program, QcisProgram):
        lines = list(program.instructions)
    elif isinstance(program, str):
        lines = program.splitlines()
    else:
        lines = list(program)
    validated = []
    seen_measure = False
    for index, line in enumerate(lines, start=1):
        stripped = _validate_qcis_line(str(line), index)
        if not stripped:
            continue
        opcode = stripped.split()[0]
        if opcode in ("M", "MEASURE"):
            if seen_measure:
                raise QcisFormatError(
                    f"QCIS line {index}: only one terminal measurement M is allowed"
                )
            seen_measure = True
        elif opcode != "B" and seen_measure:
            raise QcisFormatError(
                f"QCIS line {index}: instruction after terminal measurement M"
            )
        validated.append(stripped)
    if not validated:
        return ""
    return "\n".join(validated) + "\n"


@dataclass
class QcisProgram:
    """Small builder for QCIS v1 text."""

    instructions: list[str] = field(default_factory=list)

    def gate(self, name: str, qubit: str, *arguments: float) -> "QcisProgram":
        """Append one supported single-qubit instruction on a Qubit token.

        ``XY``/``XY2P``/``XY2M`` take an azimuth in radians, ``RZ``/``RX``/
        ``RY`` take an angle in radians, and ``RXY`` takes an azimuth and an
        angle; the fixed gates (including ``Z``/``S``/``SD``/``T``/``TD``/
        ``H``) and reset instructions (``LRU``/``RST``/``ERST``) take no
        argument.
        """
        opcode = name.upper()
        if opcode not in QCIS_GATES:
            raise QcisFormatError(f"unsupported single-qubit gate {name!r}")
        if not _is_qubit(qubit):
            raise QcisFormatError(f"invalid qubit {qubit!r}")
        expected = _SINGLE_QUBIT_ARGUMENTS[opcode]
        if len(arguments) != expected:
            if opcode in ("XY", "XY2P", "XY2M"):
                message = (
                    f'instruction "{opcode}" takes a Q target and an azimuth in radians'
                )
            elif opcode == "RZ":
                message = 'instruction "RZ" takes a Q target and an angle in radians'
            elif opcode in ("RX", "RY"):
                message = (
                    f'instruction "{opcode}" takes a Q target and an angle in radians'
                )
            elif opcode == "RXY":
                message = (
                    'instruction "RXY" takes a Q target, an azimuth and an angle in radians'
                )
            else:
                message = f'instruction "{opcode}" takes exactly one Q target'
            raise QcisFormatError(message)
        if opcode in ("XY", "XY2P", "XY2M", "RZ", "RX", "RY", "RXY"):
            labels = {
                "XY": ("XY azimuth",),
                "XY2P": ("XY azimuth",),
                "XY2M": ("XY azimuth",),
                "RZ": ("RZ angle",),
                "RX": ("RX",),
                "RY": ("RY",),
                "RXY": ("RXY azimuth", "RXY angle"),
            }[opcode]
            formatted: list[str] = []
            for label, value in zip(labels, arguments):
                try:
                    number = float(value)
                except (TypeError, ValueError) as error:
                    raise QcisFormatError(
                        f"{label} must be a finite number of radians"
                    ) from error
                if not math.isfinite(number):
                    raise QcisFormatError(
                        f"{label} must be a finite number of radians"
                    )
                formatted.append(repr(number))
            suffix = "".join(f" {text}" for text in formatted)
        else:
            suffix = ""
        self.instructions.append(f"{opcode} {qubit}{suffix}")
        return self

    def lru(self, qubit: str) -> "QcisProgram":
        """Append one f-LRU sideband reset pulse on a calibrated qubit."""
        if not _is_qubit(qubit):
            raise QcisFormatError(f"invalid qubit {qubit!r}")
        self.instructions.append(f"LRU {qubit}")
        return self

    def rst(self, qubit: str) -> "QcisProgram":
        """Append a sequential f-LRU then e-RST reset pulse on a qubit."""
        if not _is_qubit(qubit):
            raise QcisFormatError(f"invalid qubit {qubit!r}")
        self.instructions.append(f"RST {qubit}")
        return self

    def erst(self, qubit: str) -> "QcisProgram":
        """Append one standalone e-RST sideband reset pulse on a qubit."""
        if not _is_qubit(qubit):
            raise QcisFormatError(f"invalid qubit {qubit!r}")
        self.instructions.append(f"ERST {qubit}")
        return self

    def cz(self, coupler: str) -> "QcisProgram":
        """Append CZ on a calibrated G coupler."""
        if not _is_coupler(coupler):
            raise QcisFormatError(f"invalid coupler {coupler!r}")
        self.instructions.append(f"CZ {coupler}")
        return self

    def cnot(self, control: str, target: str) -> "QcisProgram":
        """Append CNOT from a control qubit to a distinct target qubit."""
        if not _is_qubit(control):
            raise QcisFormatError(f"invalid control qubit {control!r}")
        if not _is_qubit(target):
            raise QcisFormatError(f"invalid target qubit {target!r}")
        if control == target:
            raise QcisFormatError(
                f"CNOT control and target must be distinct qubits (got {control!r})"
            )
        self.instructions.append(f"CNOT {control} {target}")
        return self

    def barrier(self, *targets: str) -> "QcisProgram":
        """Append a B barrier separating parallel timing blocks."""
        if not targets:
            raise QcisFormatError("barrier needs at least one target")
        seen: set[str] = set()
        for target in targets:
            if not (
                _is_qubit(target) or _is_coupler(target) or _is_readout(target)
            ):
                raise QcisFormatError(f"invalid barrier target {target!r}")
            if target in seen:
                raise QcisFormatError(f"duplicate barrier target {target!r}")
            seen.add(target)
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

    def measure(self, *qubits: str, opcode: str = "M") -> "QcisProgram":
        """Append the terminal measurement over one or more qubits.

        ``opcode`` defaults to canonical ``M``; ``"MEASURE"`` emits the exact
        textual alias, which compiles to the same IR.
        """
        keyword = opcode.upper()
        if keyword not in ("M", "MEASURE"):
            raise QcisFormatError(f"unsupported measurement opcode {opcode!r}")
        if not qubits:
            raise QcisFormatError("measurement needs at least one qubit")
        seen: set[str] = set()
        for qubit in qubits:
            if not _is_qubit(qubit):
                raise QcisFormatError(f"invalid qubit {qubit!r}")
            if qubit in seen:
                raise QcisFormatError(f"duplicate measurement target {qubit!r}")
            seen.add(qubit)
        self.instructions.append(f"{keyword} " + " ".join(qubits))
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
    """Coupler calibration descriptor (pair, target mode, flux envelope).

    ``qubit_phases_rad`` are optional residual local Z phases (radians,
    ordered like ``qubits``) emitted as virtual-Z after each CZ using this
    coupler; the default ``(0.0, 0.0)`` is omitted from the calibration JSON.
    """

    name: str
    qubits: tuple[str, str]
    target_mode: int
    flux: Mapping[str, Any]
    qubit_phases_rad: tuple[float, float] = (0.0, 0.0)


def _coupler_phase_pair(value: Any, where: str) -> tuple[float, float]:
    try:
        items = list(value)
    except TypeError as error:
        raise ValueError(
            f"{where} must be an array of two finite numbers, got {value!r}"
        ) from error
    if len(items) != 2:
        raise ValueError(
            f"{where} must be an array of two finite numbers, got {value!r}"
        )
    phases: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                f"{where} must be an array of two finite numbers, got {value!r}"
            )
        phase = float(item)
        if not math.isfinite(phase):
            raise ValueError(
                f"{where} must be an array of two finite numbers, got {value!r}"
            )
        phases.append(phase)
    return (phases[0], phases[1])


def make_envelope(
    shape: str = "cosine",
    duration_ns: float = 20.0,
    peak_amp: float = 1.0,
    *,
    sigma: float | None = None,
    drag_coeff: float = 0.0,
    rise_ns: float | None = None,
    points: Sequence[Sequence[float]] | None = None,
    time_bandwidth: float | None = None,
    terms: int | None = None,
) -> dict[str, Any]:
    """Build a calibration envelope dictionary.

    ``table`` and ``slepian`` are flux-only shapes used by coupler CZ drives.
    A ``table`` envelope carries explicit ``[time_ns, amplitude]`` points whose
    times are finite, strictly increasing, and span ``[0, duration_ns]``.  A
    ``slepian`` envelope is parameterized by its length ``terms`` (2..64) and
    time-bandwidth product ``time_bandwidth`` (0 < time_bandwidth < terms / 2),
    and evaluates the peak-normalized first discrete prolate spheroidal
    sequence.  Both scale the normalized shape by ``peak_amp`` and require
    ``drag_coeff == 0``.  ``erf_flat_top`` is the paper's erf flat-top shape,
    parameterized by a positive ``rise_ns`` satisfying
    ``2 * rise_ns < duration_ns``.
    """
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
    drag = float(drag_coeff)
    if not math.isfinite(drag):
        raise ValueError(f"drag_coeff must be finite, got {drag_coeff!r}")
    flux_shape = shape in _FLUX_WAVEFORM_SHAPES
    if flux_shape and drag != 0.0:
        raise ValueError(f"drag_coeff must be 0 for a flux envelope, got {drag_coeff!r}")
    if flux_shape and sigma is not None:
        raise ValueError(f"sigma is not valid for shape {shape!r}")
    envelope: dict[str, Any] = {
        "shape": shape,
        "duration_ns": duration,
        "peak_amp": amplitude,
        "drag_coeff": drag,
    }
    if sigma is not None:
        value = float(sigma)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"sigma must be positive and finite, got {sigma!r}")
        envelope["sigma"] = value
    if shape == "erf_flat_top":
        if rise_ns is None:
            raise ValueError("erf_flat_top envelope requires rise_ns")
        rise = float(rise_ns)
        if not math.isfinite(rise) or rise <= 0.0:
            raise ValueError(f"rise_ns must be positive and finite, got {rise_ns!r}")
        if not (2.0 * rise < duration):
            raise ValueError(
                "erf_flat_top requires 2*rise_ns < duration_ns "
                f"(got rise_ns={rise!r} ns with duration_ns={duration!r} ns)"
            )
        if points is not None or time_bandwidth is not None or terms is not None:
            raise ValueError(
                "points, time_bandwidth and terms are not valid for shape 'erf_flat_top'"
            )
        envelope["rise_ns"] = rise
    elif rise_ns is not None:
        raise ValueError("rise_ns is only valid for shape 'erf_flat_top'")
    if shape == "table":
        if time_bandwidth is not None or terms is not None:
            raise ValueError("time_bandwidth and terms are only valid for shape 'slepian'")
        if points is None:
            raise ValueError("table envelope requires points")
        raw_points = list(points)
        if len(raw_points) < 2:
            raise ValueError(
                f"table envelope points must contain at least two pairs, got {len(raw_points)}"
            )
        cleaned: list[list[float]] = []
        for index, point in enumerate(raw_points):
            try:
                pair = list(point)
            except TypeError as exc:
                raise ValueError(
                    f"table envelope points[{index}] must be a [time_ns, value] pair"
                ) from exc
            if len(pair) != 2:
                raise ValueError(
                    f"table envelope points[{index}] must be a [time_ns, value] pair"
                )
            time_ns = float(pair[0])
            value = float(pair[1])
            if not (math.isfinite(time_ns) and math.isfinite(value)):
                raise ValueError(
                    f"table envelope points[{index}] must contain finite numbers"
                )
            cleaned.append([time_ns, value])
        for index in range(1, len(cleaned)):
            if not cleaned[index][0] > cleaned[index - 1][0]:
                raise ValueError(
                    "table envelope times must be strictly increasing "
                    f"({cleaned[index][0]!r} ns at index {index} follows "
                    f"{cleaned[index - 1][0]!r} ns)"
                )
        tolerance = 1e-9 * max(1.0, duration)
        if abs(cleaned[0][0]) > tolerance:
            raise ValueError(
                f"table envelope must start at 0 ns, got {cleaned[0][0]!r} ns"
            )
        if abs(cleaned[-1][0] - duration) > tolerance:
            raise ValueError(
                "table envelope must end at duration_ns "
                f"{duration!r} ns, got {cleaned[-1][0]!r} ns"
            )
        cleaned[0][0] = 0.0
        cleaned[-1][0] = duration
        envelope["points"] = cleaned
    elif shape == "slepian":
        if points is not None:
            raise ValueError("points is only valid for shape 'table'")
        if time_bandwidth is None or terms is None:
            raise ValueError("slepian envelope requires time_bandwidth and terms")
        if isinstance(terms, bool) or not isinstance(terms, int):
            raise ValueError(f"terms must be an integer, got {terms!r}")
        if terms < 2 or terms > 64:
            raise ValueError(f"terms must be between 2 and 64, got {terms!r}")
        bandwidth = float(time_bandwidth)
        if not math.isfinite(bandwidth):
            raise ValueError(
                f"time_bandwidth must be finite and positive, got {time_bandwidth!r}"
            )
        if not (0.0 < bandwidth < terms / 2.0):
            raise ValueError(
                "time_bandwidth must satisfy 0 < time_bandwidth < terms / 2 "
                f"(got {bandwidth!r} with terms={terms})"
            )
        envelope["time_bandwidth"] = bandwidth
        envelope["terms"] = terms
    elif points is not None or time_bandwidth is not None or terms is not None:
        raise ValueError(
            f"points, time_bandwidth and terms are not valid for shape {shape!r}"
        )
    return envelope


def _envelope_dict(value: Any, *, flux: bool = False) -> dict[str, Any]:
    """Normalize an envelope override (mapping, calibration dict or demo Envelope)."""
    if isinstance(value, Mapping):
        source = dict(value)
        shape = source.get("shape", "cosine")
        duration = source.get("duration_ns", source.get("duration"))
        amplitude = source.get("peak_amp", source.get("amplitude"))
        sigma = source.get("sigma")
        drag = source.get("drag_coeff", source.get("drag", 0.0))
        rise_ns = source.get("rise_ns")
        points = source.get("points")
        time_bandwidth = source.get("time_bandwidth")
        terms = source.get("terms")
    else:
        shape = getattr(value, "shape", "cosine")
        duration = getattr(value, "duration_ns", getattr(value, "duration", None))
        amplitude = getattr(
            value, "peak_amp", getattr(value, "amplitude", None)
        )
        sigma = getattr(value, "sigma", None)
        drag = getattr(value, "drag_coeff", getattr(value, "drag", 0.0))
        rise_ns = getattr(value, "rise_ns", None)
        points = getattr(value, "points", None)
        time_bandwidth = getattr(value, "time_bandwidth", None)
        terms = getattr(value, "terms", None)
    if shape not in _WAVEFORM_SHAPES:
        raise ValueError(f"unknown envelope shape {shape!r}")
    if str(shape) in _FLUX_WAVEFORM_SHAPES and not flux:
        raise ValueError(
            f"envelope shape {shape!r} is only valid for a coupler flux envelope"
        )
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
        rise_ns=None if rise_ns is None else float(rise_ns),
        points=points,
        time_bandwidth=None if time_bandwidth is None else float(time_bandwidth),
        terms=terms,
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
    if shape == "erf_flat_top":
        rise = float(envelope["rise_ns"])
        half_rise = rise / 2.0
        width = 0.2123 * math.sqrt(2.0) * rise
        upper = (duration - half_rise) / width
        lower = half_rise / width
        # Antiderivative of erf(x): x*erf(x) + exp(-x^2)/sqrt(pi).
        return width * (
            upper * math.erf(upper)
            - lower * math.erf(lower)
            + (math.exp(-upper * upper) - math.exp(-lower * lower))
            / math.sqrt(math.pi)
        )
    if shape in _FLUX_WAVEFORM_SHAPES:
        raise ValueError(f"envelope shape {shape!r} is only valid for a flux envelope")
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
    if shape not in _SCALAR_WAVEFORM_SHAPES:
        raise ValueError(
            f"qubit gate envelopes cannot use flux-only shape {shape!r}"
        )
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
    resonators: Mapping[str, Mapping[str, Any]] | None = None,
    lru: Mapping[str, Mapping[str, Any]] | None = None,
    rst: Mapping[str, Mapping[str, Any]] | None = None,
    flux_modulations: Mapping[str, Mapping[str, Any]] | None = None,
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
    Optional ``resonators[name]``, ``lru[name]``, and ``rst[name]`` mappings
    attach reset-sideband calibration metadata to the matching qubit; the
    compiler strictly validates their fields when an ``LRU``/``RST``/``ERST``
    instruction is scheduled (``ERST`` uses ``rst.e_rst``). Optional ``flux_modulations[name]`` selects the
    explicit full flux-modulated transmon-resonator model for that qubit
    instead of the default effective RWA sideband model.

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
            _envelope_dict(pi_override, flux=False)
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
            half_env = _envelope_dict(half_override, flux=False)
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

    for field_name, metadata in (
        ("resonator", resonators),
        ("lru", lru),
        ("rst", rst),
        ("flux_modulation", flux_modulations),
    ):
        if metadata is None:
            continue
        for name, value in metadata.items():
            if name not in qubits:
                raise ValueError(
                    f"{field_name} override references unknown qubit {name!r}"
                )
            qubits[name][field_name] = copy.deepcopy(dict(value))

    couplers_json: dict[str, Any] = {}
    for coupler in couplers:
        if isinstance(coupler, QcisCoupler):
            name = coupler.name
            pair = list(coupler.qubits)
            target_mode = int(coupler.target_mode)
            flux_value: Any = coupler.flux
            phases_value: Any = coupler.qubit_phases_rad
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
            phases_value = source.get("qubit_phases_rad", (0.0, 0.0))
        else:
            raise TypeError("coupler must be QcisCoupler or mapping")
        if not _is_coupler(name):
            raise ValueError(f"coupler name must match G\\d+, got {name!r}")
        for endpoint in pair:
            if endpoint not in qubits:
                raise ValueError(
                    f"coupler {name!r} references unknown qubit {endpoint!r}"
                )
        phases = _coupler_phase_pair(
            phases_value, f"coupler {name!r} qubit_phases_rad"
        )
        entry: dict[str, Any] = {
            "qubits": pair,
            "target_mode": target_mode,
            "flux": _envelope_dict(flux_value, flux=True),
        }
        if phases != (0.0, 0.0):
            entry["qubit_phases_rad"] = [phases[0], phases[1]]
        couplers_json[name] = entry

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


_DENSITY_TOLERANCE = 1e-6


def _decode_density_matrix(label: str, value: Any) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty square matrix")
    rows: list[list[complex]] = []
    width: int | None = None
    for row_index, row in enumerate(value):
        if not isinstance(row, list) or not row:
            raise ValueError(f"{label} row {row_index} must be a non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{label} must be square, got ragged rows")
        decoded: list[complex] = []
        for cell in row:
            try:
                decoded.append(decode_complex(cell))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{label} contains an invalid scalar: {cell!r}"
                ) from exc
        rows.append(decoded)
    if width != len(rows):
        raise ValueError(f"{label} must be square, got shape {(len(rows), width)}")
    matrix = np.asarray(rows, dtype=complex)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} must contain only finite entries")
    if not np.allclose(matrix, matrix.conj().T, rtol=0.0, atol=_DENSITY_TOLERANCE):
        raise ValueError(f"{label} must be Hermitian")
    trace = complex(np.trace(matrix))
    if abs(trace - 1.0) > _DENSITY_TOLERANCE:
        raise ValueError(f"{label} must have trace one, got {trace!r}")
    return matrix


def _decode_densities(raw: Any) -> np.ndarray:
    if not isinstance(raw, list) or not raw:
        raise ValueError("density_evolution payload must contain densities")
    matrices = [
        _decode_density_matrix(f"densities[{index}]", item)
        for index, item in enumerate(raw)
    ]
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("density matrices must all have the same shape")
    return np.asarray(matrices, dtype=complex)


def _decode_density_payload(payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    densities = _decode_densities(payload.get("densities"))
    raw_points = payload.get("time_points")
    if raw_points is None:
        points = np.asarray([], dtype=float)
    elif isinstance(raw_points, list):
        try:
            points = np.asarray(raw_points, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("density_evolution time_points must be numeric") from exc
        if points.size and not np.all(np.isfinite(points)):
            raise ValueError("density_evolution time_points must be finite")
        if points.size != densities.shape[0]:
            raise ValueError(
                "density_evolution time_points and densities must have the same length"
            )
    else:
        raise ValueError("density_evolution time_points must be a list")
    return points, densities


def _terminal_measurement_qubits(qcis_text: str) -> list[str]:
    targets: list[str] | None = None
    for raw_line in qcis_text.splitlines():
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if tokens[0] in ("M", "MEASURE"):
            targets = tokens[1:]
    return list(targets) if targets is not None else []


def _terminal_measurement_qubit(qcis_text: str) -> str | None:
    targets = _terminal_measurement_qubits(qcis_text)
    if len(targets) == 1:
        return targets[0]
    return None


def _reset_qubit_names(qcis_text: str) -> list[str]:
    names: list[str] = []
    for raw_line in qcis_text.splitlines():
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if tokens[0] in ("LRU", "RST", "ERST") and len(tokens) >= 2:
            if tokens[1] not in names:
                names.append(tokens[1])
    return names


def _calibration_qubit_mode(
    calibration: Mapping[str, Any], qubit: str
) -> int:
    qubits = calibration.get("qubits")
    entry = qubits.get(qubit) if isinstance(qubits, Mapping) else None
    if not isinstance(entry, Mapping):
        raise ValueError(f"qubit {qubit!r} is missing from calibration")
    mode = entry.get("mode", 0)
    if isinstance(mode, bool) or not isinstance(mode, int) or mode < 0:
        raise ValueError(f"qubit {qubit!r} mode must be a non-negative integer")
    return int(mode)


def _reset_product_qubits(
    calibration: Mapping[str, Any],
    reset_names: list[str],
) -> list[str]:
    ordered = list(reset_names)
    ordered.sort(key=lambda name: _calibration_qubit_mode(calibration, name))
    modes: dict[int, str] = {}
    for name in ordered:
        mode = _calibration_qubit_mode(calibration, name)
        if mode in modes:
            raise ValueError(
                f"calibration assigns mode {mode} to both {modes[mode]!r} "
                f"and {name!r}"
            )
        modes[mode] = name
    return ordered


def _resonator_levels_for_qubit(
    calibration: Mapping[str, Any], qubit: str
) -> int | None:
    qubits = calibration.get("qubits")
    entry = qubits.get(qubit) if isinstance(qubits, Mapping) else None
    resonator = entry.get("resonator") if isinstance(entry, Mapping) else None
    if isinstance(resonator, Mapping) and "levels" in resonator:
        raw_levels = resonator["levels"]
        if isinstance(raw_levels, bool) or not isinstance(raw_levels, int):
            raise ValueError(f"qubit {qubit!r} resonator.levels must be an integer")
        if raw_levels < 2:
            raise ValueError(
                f"qubit {qubit!r} resonator.levels must be at least 2"
            )
        return int(raw_levels)
    return None


def _resonator_levels(
    calibration: Mapping[str, Any], qubit: str, dimension: int
) -> int:
    levels: int | None = None
    qubits = calibration.get("qubits")
    entry = qubits.get(qubit) if isinstance(qubits, Mapping) else None
    resonator = entry.get("resonator") if isinstance(entry, Mapping) else None
    if isinstance(resonator, Mapping) and "levels" in resonator:
        raw_levels = resonator["levels"]
        if isinstance(raw_levels, bool) or not isinstance(raw_levels, int):
            raise ValueError(f"qubit {qubit!r} resonator.levels must be an integer")
        levels = int(raw_levels)
    if levels is None:
        if dimension % 3 != 0:
            raise ValueError(
                f"product-space density dimension {dimension} is not 3 * resonator levels"
            )
        levels = dimension // 3
    if levels < 2 or 3 * levels != dimension:
        raise ValueError(
            f"density dimension {dimension} does not match 3 * resonator levels "
            f"({levels}) for qubit {qubit!r}"
        )
    return levels


def _density_terminal_measurements(
    calibration: Mapping[str, Any],
    qcis_text: str,
    densities: np.ndarray,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    measured = _terminal_measurement_qubits(qcis_text)
    if not measured:
        return {}, {}
    if len(set(measured)) != len(measured):
        raise ValueError("terminal measurement lists a qubit more than once")
    dimension = int(densities.shape[-1])
    reset_names = _reset_qubit_names(qcis_text)
    if not reset_names:
        if len(measured) == 1:
            reset_names = [measured[0]]
        else:
            raise ValueError(
                "multi-qubit density measurements require LRU/RST/ERST instructions"
            )
    product_qubits = _reset_product_qubits(calibration, reset_names)
    subsystem_dims: list[int] = []
    for qubit in product_qubits:
        levels = _resonator_levels_for_qubit(calibration, qubit)
        if levels is None:
            if len(product_qubits) == 1 and dimension % 3 == 0:
                levels = dimension // 3
            else:
                raise ValueError(
                    f"qubit {qubit!r} requires resonator.levels metadata for "
                    "multi-qubit density decoding"
                )
        if levels < 2:
            raise ValueError(
                f"qubit {qubit!r} resonator.levels must be at least 2"
            )
        subsystem_dims.extend([3, int(levels)])
    expected_dimension = 1
    for size in subsystem_dims:
        expected_dimension *= size
    if expected_dimension != dimension:
        raise ValueError(
            f"density dimension {dimension} does not match the reset product "
            f"space dimension {expected_dimension} for qubits {product_qubits}"
        )
    slots = {name: index for index, name in enumerate(product_qubits)}
    measured_slots = []
    for qubit in measured:
        if qubit not in slots:
            raise ValueError(
                f"measured qubit {qubit!r} is not in the reset qubit set "
                f"{product_qubits}"
            )
        measured_slots.append(slots[qubit])
    qubit_positions = [2 * slot for slot in range(len(product_qubits))]
    digit_table: list[tuple[int, ...]] = []
    for index in range(dimension):
        rest = index
        values = [0] * len(subsystem_dims)
        for position in range(len(subsystem_dims) - 1, -1, -1):
            values[position] = rest % subsystem_dims[position]
            rest //= subsystem_dims[position]
        digit_table.append(tuple(values))
    outcomes = [""]
    for _ in measured:
        outcomes = [
            prefix + bit
            for prefix in outcomes
            for bit in ("0", "1")
        ]
    measurements: dict[str, float] = {}
    traces: dict[str, np.ndarray] = {}
    for outcome in outcomes:
        selected = [
            index
            for index, values in enumerate(digit_table)
            if all(
                values[qubit_positions[slot]] == int(bit)
                for slot, bit in zip(measured_slots, outcome)
            )
        ]
        if len(measured) == 1:
            label = f"measurement_{measured[0]}_{int(outcome)}"
        else:
            label = f"measurement_{'_'.join(measured)}_{outcome}"
        probabilities = np.asarray(
            [
                float(np.sum(np.real(np.diagonal(rho)[selected])))
                for rho in densities
            ],
            dtype=float,
        )
        traces[label] = probabilities
        measurements[label] = float(probabilities[-1])
    return measurements, traces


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
    densities: np.ndarray | None = None
    final_density: np.ndarray | None = None

    def measurement(self, label: str) -> float:
        """Final probability stored under a measurement label."""
        return float(self.measurements[label])

    @property
    def terminal_probabilities(self) -> dict[str, float]:
        """Backward-compatible alias for the decoded terminal probabilities."""
        return dict(self.measurements)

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
    densities: np.ndarray | None = None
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
                if payload.get("densities") is not None:
                    density_points, densities = _decode_density_payload(payload)
                    if density_points.size:
                        time_points = density_points
                    elif time_points.size and time_points.size != densities.shape[0]:
                        raise ValueError(
                            "qcis evolution time_points and densities must have "
                            "the same length"
                        )
                evolution_key = key
            break
    final_state = states[-1] if states is not None and len(states) else None
    final_density = (
        densities[-1] if densities is not None and len(densities) else None
    )
    if final_density is not None:
        populations: np.ndarray | None = trace_populations(final_density)
    elif final_state is not None:
        populations = np.abs(final_state) ** 2
    else:
        populations = None
    if densities is not None:
        derived_measurements, derived_traces = _density_terminal_measurements(
            calibration_json, qcis_text, densities
        )
        for label, value in derived_measurements.items():
            measurements.setdefault(label, value)
        for label, trace in derived_traces.items():
            measurement_traces.setdefault(label, trace)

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
        densities=densities,
        final_density=final_density,
    )
