"""AshN-native program and calibration helpers for the Python demo.

AshN is a separate physical instruction set in Suqu (see ``docs/ashn.md``):
its programs use physical ``Ashn.*`` operations and its calibration table is
independent of the QCIS calibration schema.  This module only builds JSON
inputs for ``suquc --format ashn-json --target ashn`` and compact calibration
mappings from the demo ``Transmon``/``TwoLevel`` devices.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .device import Device
from .qcis import make_envelope

__all__ = [
    "AshnError",
    "AshnFormatError",
    "AshnProgram",
    "AshnPulse",
    "AshnCoupler",
    "build_ashn_calibration",
]

_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


class AshnError(ValueError):
    """Base error for AshN program/calibration construction."""


class AshnFormatError(AshnError, ValueError):
    """Invalid AshN qubit name, operation, phase, or duration."""


def _check_target(name: str, *, kind: str = "qubit") -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise AshnFormatError(
            f"invalid AshN {kind} name {name!r}; expected [A-Za-z0-9_]+"
        )
    return name


def _finite(value: Any, *, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AshnFormatError(f"{what} must be a real number, got {value!r}")
    number = float(value)
    if not abs(number) < float("inf"):
        raise AshnFormatError(f"{what} must be finite, got {value!r}")
    return number


def _positive(value: Any, *, what: str) -> float:
    number = _finite(value, what=what)
    if number <= 0.0:
        raise AshnFormatError(f"{what} must be positive, got {value!r}")
    return number


@dataclass
class AshnPulse:
    """Calibrated AshN pulse controls in cyclic 2*pi*GHz / ns units."""

    omega1_over_2pi_ghz: float
    omega2_over_2pi_ghz: float = 0.0
    detuning_over_2pi_ghz: float = 0.0
    duration_ns: float = 40.0

    def __post_init__(self) -> None:
        self.omega1_over_2pi_ghz = _finite(
            self.omega1_over_2pi_ghz, what="omega1_over_2pi_ghz"
        )
        self.omega2_over_2pi_ghz = _finite(
            self.omega2_over_2pi_ghz, what="omega2_over_2pi_ghz"
        )
        self.detuning_over_2pi_ghz = _finite(
            self.detuning_over_2pi_ghz, what="detuning_over_2pi_ghz"
        )
        self.duration_ns = _positive(self.duration_ns, what="duration_ns")

    def to_json(self) -> dict[str, float]:
        """Return the strict JSON object used in calibrations and programs."""
        return {
            "omega1_over_2pi_ghz": float(self.omega1_over_2pi_ghz),
            "omega2_over_2pi_ghz": float(self.omega2_over_2pi_ghz),
            "detuning_over_2pi_ghz": float(self.detuning_over_2pi_ghz),
            "duration_ns": float(self.duration_ns),
        }


@dataclass
class AshnCoupler:
    """AshN pair calibration descriptor (exchange, B pulse, optional AshN)."""

    name: str
    qubits: tuple[str, str]
    exchange_over_2pi_ghz: float = 6.25e-3
    resonance_ghz: float | None = None
    b: AshnPulse | Mapping[str, Any] | None = None
    ashn: AshnPulse | Mapping[str, Any] | None = None
    b_ratio: float = 2.238

    def __post_init__(self) -> None:
        _check_target(self.name, kind="pair")
        q0, q1 = self.qubits
        _check_target(q0)
        _check_target(q1)
        if q0 == q1:
            raise AshnFormatError("AshN pair requires two distinct qubits")
        self.qubits = (q0, q1)
        self.exchange_over_2pi_ghz = _positive(
            self.exchange_over_2pi_ghz, what="exchange_over_2pi_ghz"
        )
        if self.resonance_ghz is not None:
            self.resonance_ghz = _positive(
                self.resonance_ghz, what="resonance_ghz"
            )
        if self.b is None:
            self.b = AshnPulse(
                omega1_over_2pi_ghz=self.b_ratio * self.exchange_over_2pi_ghz,
                duration_ns=40.0,
            )
        if self.ashn is not None and isinstance(self.ashn, Mapping):
            self.ashn = AshnPulse(**dict(self.ashn))

    def b_pulse(self) -> AshnPulse:
        """Return the pair's B pulse record."""
        if isinstance(self.b, AshnPulse):
            return self.b
        assert self.b is not None
        return AshnPulse(**dict(self.b))

    def ashn_pulse(self) -> AshnPulse | None:
        """Return the optional calibrated default AshN pulse."""
        if self.ashn is None or isinstance(self.ashn, AshnPulse):
            return self.ashn
        return AshnPulse(**dict(self.ashn))


@dataclass
class AshnProgram:
    """Builder for AshN-native JSON programs (``ashn-json`` format v1)."""

    instructions: list[dict[str, Any]] = field(default_factory=list)

    def b(self, q0: str, q1: str) -> "AshnProgram":
        """Append a calibrated B gate on an ordered qubit pair."""
        _check_target(q0)
        _check_target(q1)
        if q0 == q1:
            raise AshnFormatError("Ashn.B needs two distinct qubits")
        self.instructions.append({"op": "Ashn.B", "qubits": [q0, q1]})
        return self

    def ashn(
        self,
        q0: str,
        q1: str,
        *,
        omega1_over_2pi_ghz: float,
        omega2_over_2pi_ghz: float = 0.0,
        detuning_over_2pi_ghz: float = 0.0,
        duration_ns: float,
    ) -> "AshnProgram":
        """Append an explicitly parameterized physical AshN pulse."""
        _check_target(q0)
        _check_target(q1)
        if q0 == q1:
            raise AshnFormatError("Ashn.AshN needs two distinct qubits")
        pulse = AshnPulse(
            omega1_over_2pi_ghz=omega1_over_2pi_ghz,
            omega2_over_2pi_ghz=omega2_over_2pi_ghz,
            detuning_over_2pi_ghz=detuning_over_2pi_ghz,
            duration_ns=duration_ns,
        )
        self.instructions.append(
            {
                "op": "Ashn.AshN",
                "qubits": [q0, q1],
                **pulse.to_json(),
            }
        )
        return self

    def pi_half(self, qubit: str, phase_rad: float = 0.0) -> "AshnProgram":
        """Append a physical pi/2 pulse with an optional drive phase."""
        _check_target(qubit)
        phase = _finite(phase_rad, what="phase_rad")
        self.instructions.append(
            {
                "op": "Ashn.PiHalf",
                "qubits": [qubit],
                "phase_rad": phase,
            }
        )
        return self

    def pi(self, qubit: str, phase_rad: float = 0.0) -> "AshnProgram":
        """Append a physical pi pulse with an optional drive phase."""
        _check_target(qubit)
        phase = _finite(phase_rad, what="phase_rad")
        self.instructions.append(
            {"op": "Ashn.Pi", "qubits": [qubit], "phase_rad": phase}
        )
        return self

    def idle(self, qubit: str, duration_ns: float) -> "AshnProgram":
        """Append an idle on one qubit for a positive duration in ns."""
        _check_target(qubit)
        duration = _positive(duration_ns, what="duration_ns")
        self.instructions.append(
            {"op": "Ashn.Idle", "qubits": [qubit], "duration_ns": duration}
        )
        return self

    def barrier(self, *targets: str) -> "AshnProgram":
        """Append a barrier separating timing blocks."""
        if not targets:
            raise AshnFormatError("AshN barrier needs at least one target")
        names = [_check_target(name) for name in targets]
        self.instructions.append({"op": "Ashn.Barrier", "qubits": names})
        return self

    def measure(self, *qubits: str) -> "AshnProgram":
        """Append the terminal computational-basis measurement."""
        if not qubits:
            raise AshnFormatError("measurement needs at least one qubit")
        names = [_check_target(qubit) for qubit in qubits]
        self.instructions.append({"op": "Ashn.Measure", "qubits": names})
        return self

    def to_json(self) -> dict[str, Any]:
        """Return the AshN JSON document."""
        return {"version": 1, "operations": list(self.instructions)}

    def text(self) -> str:
        """Serialize the AshN program as strict JSON."""
        return json.dumps(self.to_json(), allow_nan=False, indent=2) + "\n"

    def __str__(self) -> str:  # pragma: no cover - convenience
        """Return the serialized JSON text."""
        return self.text()


def _device_frequency_ghz(device: Device, name: str) -> float:
    if hasattr(device, "f01"):
        frequency = device.f01
    elif hasattr(device, "frequency"):
        frequency = device.frequency
    else:  # pragma: no cover - defensive for custom devices
        raise AshnError(
            f"device {name!r} has no f01 or frequency attribute to build AshN calibration"
        )
    return float(frequency.ghz)


def _resolve_devices(
    devices: Device | Mapping[str, Device] | Sequence[tuple[str, Device]],
) -> list[tuple[str, Device]]:
    if isinstance(devices, Device):
        return [("Q01", devices)]
    if isinstance(devices, Mapping):
        entries = [(str(name), device) for name, device in devices.items()]
    else:
        entries = [(str(name), device) for name, device in devices]
    if not entries:
        raise AshnError("AshN calibration needs at least one qubit")
    for name, device in entries:
        _check_target(name)
        if not isinstance(device, Device):
            raise AshnError(f"devices[{name!r}] is not a Device")
    return entries


def build_ashn_calibration(
    devices: Device | Mapping[str, Device] | Sequence[tuple[str, Device]],
    *,
    frame: str = "rotating",
    pairs: Mapping[str, AshnCoupler | tuple[str, str] | Sequence[str]]
    | Sequence[AshnCoupler | tuple[str, str]]
    | None = None,
    exchange_over_2pi_ghz: float = 6.25e-3,
    b_ratio: float = 2.238,
    b_duration_ns: float = 40.0,
    pi_half: Mapping[str, Any] | None = None,
    pi: Mapping[str, Any] | None = None,
    peak_amp: float = 0.025,
    pi_half_duration_ns: float = 20.0,
    pi_duration_ns: float = 40.0,
) -> dict[str, Any]:
    """Build a strict AshN calibration JSON mapping from demo devices.

    The default calibrated single-qubit envelopes are cosine pulses whose
    areas realize ideal pi/2 and pi rotations in the AshN rotating-frame
    convention (20 ns and 40 ns at ``peak_amp = 0.025``).  Pairs default to the
    AshN B point ``omega1 / exchange = 2.238`` with ``g * tau = pi/2`` for the
    default exchange coupling.  All AshN programs in one lowering use one
    calibrated pair; the calibration schema nevertheless allows several pairs
    for multi-program workflows.
    """
    if frame not in ("rotating", "lab"):
        raise ValueError(f"frame must be 'rotating' or 'lab', got {frame!r}")
    entries = _resolve_devices(devices)
    qubits: dict[str, Any] = {}
    for mode, (name, device) in enumerate(entries):
        frequency = _device_frequency_ghz(device, name)
        qubits[name] = {
            "mode": mode,
            "frequency_ghz": frequency,
            "pi_half": dict(
                pi_half
                if pi_half is not None
                else make_envelope("cosine", pi_half_duration_ns, peak_amp)
            ),
            "pi": dict(
                pi
                if pi is not None
                else make_envelope("cosine", pi_duration_ns, peak_amp)
            ),
        }

    pair_records: list[tuple[str, AshnCoupler]] = []
    if pairs is None:
        if len(entries) >= 2:
            pair_records.append(
                (
                    "P01",
                    AshnCoupler(
                        "P01",
                        (entries[0][0], entries[1][0]),
                        exchange_over_2pi_ghz=exchange_over_2pi_ghz,
                        b_ratio=b_ratio,
                    ),
                )
            )
    elif isinstance(pairs, Mapping):
        for pair_name, value in pairs.items():
            if isinstance(value, AshnCoupler):
                if value.name != pair_name:
                    value = AshnCoupler(
                        pair_name,
                        value.qubits,
                        exchange_over_2pi_ghz=value.exchange_over_2pi_ghz,
                        resonance_ghz=value.resonance_ghz,
                        b=value.b,
                        ashn=value.ashn,
                        b_ratio=value.b_ratio,
                    )
                pair_records.append((pair_name, value))
            elif isinstance(value, Mapping):
                spec = dict(value)
                qubit_pair = spec.pop("qubits")
                if len(qubit_pair) != 2:
                    raise AshnFormatError(
                        f"pair {pair_name!r} needs exactly two qubits"
                    )
                pair_records.append(
                    (
                        pair_name,
                        AshnCoupler(
                            pair_name,
                            (qubit_pair[0], qubit_pair[1]),
                            exchange_over_2pi_ghz=spec.pop(
                                "exchange_over_2pi_ghz", exchange_over_2pi_ghz
                            ),
                            resonance_ghz=spec.pop("resonance_ghz", None),
                            b=spec.pop("b", None),
                            ashn=spec.pop("ashn", None),
                            b_ratio=b_ratio,
                        ),
                    )
                )
            else:
                q0, q1 = value
                pair_records.append(
                    (
                        pair_name,
                        AshnCoupler(
                            pair_name,
                            (q0, q1),
                            exchange_over_2pi_ghz=exchange_over_2pi_ghz,
                            b_ratio=b_ratio,
                        ),
                    )
                )
    else:
        for index, value in enumerate(pairs):
            if isinstance(value, AshnCoupler):
                pair_records.append((value.name, value))
            else:
                q0, q1 = value
                name = f"P{index + 1:02d}"
                pair_records.append(
                    (
                        name,
                        AshnCoupler(
                            name,
                            (q0, q1),
                            exchange_over_2pi_ghz=exchange_over_2pi_ghz,
                            b_ratio=b_ratio,
                        ),
                    )
                )

    pair_json: dict[str, Any] = {}
    for pair_name, coupler in pair_records:
        q0, q1 = coupler.qubits
        if q0 not in qubits or q1 not in qubits:
            raise AshnFormatError(
                f"pair {pair_name!r} references unknown qubit(s) {q0!r}, {q1!r}"
            )
        f0 = float(qubits[q0]["frequency_ghz"])
        f1 = float(qubits[q1]["frequency_ghz"])
        if abs(f0 - f1) > 1.0e-9:
            raise AshnError(
                f"pair {pair_name!r} qubits have unequal frequencies "
                f"({f0} vs {f1} GHz); AshN v1 requires equal resonance frequencies"
            )
        resonance = (
            float(coupler.resonance_ghz)
            if coupler.resonance_ghz is not None
            else f0
        )
        b_pulse = coupler.b_pulse()
        # Apply the global B duration unless the caller provided an explicit
        # per-pair pulse (whose duration is already part of the object).
        if isinstance(coupler.b, AshnPulse) and coupler.b.duration_ns == 40.0:
            b_pulse = AshnPulse(
                omega1_over_2pi_ghz=coupler.b.omega1_over_2pi_ghz,
                omega2_over_2pi_ghz=coupler.b.omega2_over_2pi_ghz,
                detuning_over_2pi_ghz=coupler.b.detuning_over_2pi_ghz,
                duration_ns=b_duration_ns,
            )
        record: dict[str, Any] = {
            "qubits": [q0, q1],
            "resonance_ghz": resonance,
            "exchange_over_2pi_ghz": float(coupler.exchange_over_2pi_ghz),
            "b": b_pulse.to_json(),
        }
        ashn_pulse = coupler.ashn_pulse()
        if ashn_pulse is not None:
            record["ashn"] = ashn_pulse.to_json()
        pair_json[pair_name] = record

    return {
        "frame": frame,
        "levels": [2, 2],
        "qubits": qubits,
        "pairs": pair_json,
    }
