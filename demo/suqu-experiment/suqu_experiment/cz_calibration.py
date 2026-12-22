"""Offline CZ calibration and verification for QCIS couplers.

The helper compiles a single ``CZ Gnnnn`` QCIS instruction with a candidate
coupler flux envelope, runs the four computational input states through the
existing Suqu engine, and extracts the diagonal computational-subspace
unitary of the pulse:

* ``conditional_phase_rad = arg(a_11) - arg(a_01) - arg(a_10) + arg(a_00)``
* local Z phases ``qubit_phases_rad`` in coupler ``qubits`` order
* ``|2>``/higher-level leakage ``1 - sum_{p,q in {0,1}} |a_pq|^2`` maximized
  over the four computational inputs.

All coupler numbers (flux shape, ``peak_amp`` in GHz of ``Ej`` modulation,
``duration_ns``, and the emitted residual local Z phases) are user inputs.
The helper carries no hidden calibration defaults and makes no claim about the
fidelity of any particular processor, including Zuchongzhi.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .ir import decode_complex
from .qcis import _envelope_dict
from .run import Engine
from .suqu import compile_program

__all__ = [
    "CzCalibrationPoint",
    "CzCalibrationResult",
    "build_cz_coupler_entry",
    "circular_distance",
    "extract_cz_metrics",
    "measure_cz_pulse",
    "select_cz_calibration_point",
    "sweep_cz_calibration",
    "verify_cz_calibration",
]

_BASIS_STATES = ("00", "01", "10", "11")


def _wrap_rad(angle: float) -> float:
    """Wrap an angle to (-pi, pi] (pi stays +pi)."""
    return math.atan2(math.sin(angle), math.cos(angle))


def circular_distance(left: float, right: float) -> float:
    """Shortest angular distance between two angles in radians."""
    return abs(math.atan2(math.sin(left - right), math.cos(left - right)))


@dataclass(frozen=True)
class CzCalibrationPoint:
    """Measured diagonal CZ pulse metrics at one ``(peak_amp, duration)``."""

    peak_amp: float
    duration_ns: float
    conditional_phase_rad: float
    leakage: float
    qubit_phases_rad: tuple[float, float]
    state_phases_rad: tuple[float, float, float, float]
    diagonal_probabilities: tuple[float, float, float, float]
    state_leakages: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation with the documented metric names."""
        return {
            "peak_amp": self.peak_amp,
            "duration_ns": self.duration_ns,
            "conditional_phase_rad": self.conditional_phase_rad,
            "leakage": self.leakage,
            "qubit_phases_rad": list(self.qubit_phases_rad),
            "state_phases_rad": list(self.state_phases_rad),
            "diagonal_probabilities": list(self.diagonal_probabilities),
            "state_leakages": list(self.state_leakages),
        }


@dataclass(frozen=True)
class CzCalibrationResult:
    """A sweep result, its selected point, and the emitted coupler entry."""

    coupler: str
    points: tuple[CzCalibrationPoint, ...]
    selected: CzCalibrationPoint
    coupler_entry: dict[str, Any]
    target_phase_rad: float
    max_leakage: float | None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready sweep report including the emitted calibration entry."""
        return {
            "schema": "suqu-qcis-cz-calibration-v1",
            "coupler": self.coupler,
            "target_phase_rad": self.target_phase_rad,
            "max_leakage": self.max_leakage,
            "points": [point.to_dict() for point in self.points],
            "selected": self.selected.to_dict(),
            "coupler_entry": copy.deepcopy(self.coupler_entry),
            "note": (
                "All coupler numbers are user-supplied calibration inputs; "
                "no hardware fidelity, including Zuchongzhi, is claimed."
            ),
        }


def _coupler_entry(calibration: Mapping[str, Any], coupler: str) -> Mapping[str, Any]:
    couplers = calibration.get("couplers")
    if isinstance(couplers, Mapping):
        entry = couplers.get(coupler)
    elif isinstance(couplers, list):
        entry = next(
            (
                item
                for item in couplers
                if isinstance(item, Mapping) and item.get("name") == coupler
            ),
            None,
        )
    else:
        entry = None
    if not isinstance(entry, Mapping):
        raise ValueError(f"calibration has no coupler {coupler!r}")
    return entry


def _qubit_modes(
    calibration: Mapping[str, Any], coupler_entry: Mapping[str, Any], coupler: str
) -> tuple[int, int]:
    qubits = coupler_entry.get("qubits")
    if (
        isinstance(qubits, str)
        or not isinstance(qubits, Sequence)
        or len(qubits) != 2
    ):
        raise ValueError(f"coupler {coupler!r} must name exactly two qubits")
    qubit_table = calibration.get("qubits")
    if not isinstance(qubit_table, Mapping):
        raise ValueError("calibration has no qubits table")
    modes: list[int] = []
    for name in qubits:
        qubit = qubit_table.get(name)
        if not isinstance(qubit, Mapping) or "mode" not in qubit:
            raise ValueError(f"calibration has no mode for qubit {name!r}")
        modes.append(int(qubit["mode"]))
    if modes[0] == modes[1]:
        raise ValueError(f"coupler {coupler!r} uses the same mode for both qubits")
    return modes[0], modes[1]


def _state_indices(
    nlevels: Sequence[int], modes: tuple[int, int]
) -> dict[str, int]:
    levels = [int(value) for value in nlevels]
    if len(levels) < max(modes) + 1:
        raise ValueError("circuit trunc_ener_level does not cover the coupler modes")
    if any(value < 2 for value in levels):
        raise ValueError("CZ calibration requires at least two levels per mode")
    strides = [1] * len(levels)
    for index in range(len(levels) - 2, -1, -1):
        strides[index] = strides[index + 1] * levels[index + 1]

    def index_for(left: int, right: int) -> int:
        return left * strides[modes[0]] + right * strides[modes[1]]

    return {
        "00": index_for(0, 0),
        "01": index_for(0, 1),
        "10": index_for(1, 0),
        "11": index_for(1, 1),
    }


def _dimension(nlevels: Sequence[int]) -> int:
    size = 1
    for value in nlevels:
        size *= int(value)
    return size


def extract_cz_metrics(
    final_states: Mapping[str, Sequence[complex]],
    *,
    nlevels: Sequence[int],
    modes: tuple[int, int],
) -> CzCalibrationPoint:
    """Extract phases and leakage from the four final basis states.

    ``final_states`` maps ``"00"``, ``"01"``, ``"10"`` and ``"11"`` (coupler
    qubit order) to the final state vector after a candidate CZ pulse.  The
    state vectors must be in the eigenbasis used by the compiled IR for the
    addressed modes; other modes are assumed to start and remain in level 0.
    """
    indices = _state_indices(nlevels, modes)
    dimension = _dimension(nlevels)
    computational_indices = list(indices.values())
    phases: list[float] = []
    diagonal_probabilities: list[float] = []
    leakages: list[float] = []
    for label in _BASIS_STATES:
        if label not in final_states:
            raise ValueError(f"missing final state {label!r}")
        vector = list(final_states[label])
        if len(vector) != dimension:
            raise ValueError(
                f"final state {label!r} has length {len(vector)}, expected {dimension}"
            )
        amplitude = vector[indices[label]]
        phases.append(_wrap_rad(math.atan2(amplitude.imag, amplitude.real)))
        diagonal_probabilities.append(abs(amplitude) ** 2)
        computational = sum(abs(vector[index]) ** 2 for index in computational_indices)
        leakages.append(max(0.0, min(1.0, 1.0 - computational)))
    p00, p01, p10, p11 = phases
    conditional = _wrap_rad(p11 - p10 - p01 + p00)
    left = _wrap_rad(p10 - p00)
    right = _wrap_rad(p01 - p00)
    return CzCalibrationPoint(
        peak_amp=0.0,
        duration_ns=0.0,
        conditional_phase_rad=conditional,
        leakage=max(leakages),
        qubit_phases_rad=(left, right),
        state_phases_rad=(p00, p01, p10, p11),
        diagonal_probabilities=tuple(diagonal_probabilities),
        state_leakages=tuple(leakages),
    )


def _scaled_flux(
    envelope: Mapping[str, Any], *, peak_amp: float, duration_ns: float
) -> dict[str, Any]:
    if not math.isfinite(peak_amp) or peak_amp <= 0.0:
        raise ValueError(f"peak_amp must be positive and finite, got {peak_amp!r}")
    if not math.isfinite(duration_ns) or duration_ns <= 0.0:
        raise ValueError(
            f"duration_ns must be positive and finite, got {duration_ns!r}"
        )
    flux = copy.deepcopy(dict(envelope))
    old_duration = float(flux.get("duration_ns", 0.0))
    if old_duration <= 0.0:
        raise ValueError("base coupler envelope needs a positive duration_ns")
    ratio = duration_ns / old_duration
    flux["peak_amp"] = float(peak_amp)
    flux["duration_ns"] = float(duration_ns)
    if flux.get("sigma") is not None:
        flux["sigma"] = float(flux["sigma"]) * ratio
    if flux.get("shape") == "table":
        points = flux.get("points")
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError("table flux envelope needs at least two points")
        flux["points"] = [
            [float(point[0]) * ratio, float(point[1])] for point in points
        ]
    return flux


def _calibration_with_flux(
    calibration: Mapping[str, Any], coupler: str, flux: Mapping[str, Any]
) -> dict[str, Any]:
    document = copy.deepcopy(dict(calibration))
    couplers = document.get("couplers")
    entry = copy.deepcopy(dict(_coupler_entry(calibration, coupler)))
    entry["flux"] = copy.deepcopy(dict(flux))
    entry.pop("qubit_phases_rad", None)
    if isinstance(couplers, Mapping):
        document["couplers"][coupler] = entry
    elif isinstance(couplers, list):
        for index, item in enumerate(couplers):
            if isinstance(item, Mapping) and item.get("name") == coupler:
                replacement = dict(entry)
                replacement["name"] = coupler
                document["couplers"][index] = replacement
                break
    else:
        raise ValueError("calibration must contain a couplers mapping or list")
    return document


def _evolve_with_basis_states(
    ir: Mapping[str, Any], indices: Mapping[str, int], dimension: int
) -> dict[str, Any]:
    document = copy.deepcopy(dict(ir))
    operations = document.get("operations")
    if not isinstance(operations, list):
        raise ValueError("compiled IR has no operations list")
    evolve = None
    for operation in operations:
        if isinstance(operation, Mapping) and operation.get("op") == "evolve":
            evolve = operation
            break
    if evolve is None:
        raise ValueError("compiled IR has no evolve operation")
    original_index = evolve.get("index")
    store = None
    for operation in operations:
        if (
            isinstance(operation, Mapping)
            and operation.get("op") == "store_result"
            and operation.get("operand") == original_index
        ):
            store = operation
            break
    if store is None:
        raise ValueError("compiled IR has no store_result for the CZ evolution")
    next_index = max(
        int(operation.get("index", -1))
        for operation in operations
        if isinstance(operation, Mapping)
    ) + 1

    def literal(index: int) -> list[float]:
        return [1.0 if position == index else 0.0 for position in range(dimension)]

    template = copy.deepcopy(dict(evolve))
    for label in _BASIS_STATES:
        if label == "00":
            operation = evolve
            store["label"] = f"cz_calibration_{label}"
        else:
            operation = copy.deepcopy(template)
            operation["index"] = next_index
            next_index += 1
            operations.append(operation)
            operations.append(
                {
                    "op": "store_result",
                    "index": next_index,
                    "label": f"cz_calibration_{label}",
                    "operand": operation["index"],
                }
            )
            next_index += 1
        operation["initial_state"] = literal(indices[label])
        operation["initial_state_operand"] = None
    return document


def _decode_final_states(
    values: Mapping[str, Any], dimension: int
) -> dict[str, list[complex]]:
    states: dict[str, list[complex]] = {}
    for label in _BASIS_STATES:
        key = f"cz_calibration_{label}"
        if key not in values:
            raise ValueError(f"engine result is missing {key!r}")
        payload = values[key]
        if isinstance(payload, Mapping):
            iterations = payload.get("states", [])
            if not isinstance(iterations, list) or not iterations:
                raise ValueError(f"engine result {key!r} has no states")
            raw = iterations[-1]
        elif isinstance(payload, list) and payload:
            raw = payload[-1] if isinstance(payload[-1], list) else payload
        else:
            raise ValueError(f"engine result {key!r} has an unexpected shape")
        vector = [decode_complex(item) for item in raw]
        if len(vector) != dimension:
            raise ValueError(
                f"engine result {key!r} has length {len(vector)}, expected {dimension}"
            )
        states[label] = vector
    return states


def _engine_handle(engine: Engine | str | Path | None) -> Engine:
    if isinstance(engine, Engine):
        return engine
    return Engine(engine)


def measure_cz_pulse(
    coupler: str,
    calibration: Mapping[str, Any],
    circuit: Mapping[str, Any],
    *,
    envelope: Mapping[str, Any] | None = None,
    frame: str | None = None,
    compiler: str | Path | None = None,
    engine: Engine | str | Path | None = None,
) -> CzCalibrationPoint:
    """Measure one coupler flux envelope's conditional phase and leakage."""
    entry = _coupler_entry(calibration, coupler)
    modes = _qubit_modes(calibration, entry, coupler)
    nlevels_raw = circuit.get("trunc_ener_level")
    if not isinstance(nlevels_raw, Sequence) or not nlevels_raw:
        raise ValueError("circuit needs a non-empty trunc_ener_level list")
    nlevels = [int(value) for value in nlevels_raw]
    indices = _state_indices(nlevels, modes)
    dimension = _dimension(nlevels)
    effective_flux = (
        copy.deepcopy(dict(entry.get("flux", {})))
        if envelope is None
        else copy.deepcopy(dict(envelope))
    )
    if not effective_flux:
        raise ValueError(f"coupler {coupler!r} has no flux envelope")
    _envelope_dict(effective_flux, flux=True)
    relevant = _calibration_with_flux(calibration, coupler, effective_flux)
    compiled = compile_program(
        f"CZ {coupler}\n",
        format="qcis",
        target="qcis",
        calibration=relevant,
        circuit=circuit,
        frame=frame,
        compiler=compiler,
    )
    program = _evolve_with_basis_states(compiled.ir, indices, dimension)
    result = _engine_handle(engine).run(program)
    final_states = _decode_final_states(result.values, dimension)
    metrics = extract_cz_metrics(final_states, nlevels=nlevels, modes=modes)
    return CzCalibrationPoint(
        peak_amp=float(effective_flux["peak_amp"]),
        duration_ns=float(effective_flux["duration_ns"]),
        conditional_phase_rad=metrics.conditional_phase_rad,
        leakage=metrics.leakage,
        qubit_phases_rad=metrics.qubit_phases_rad,
        state_phases_rad=metrics.state_phases_rad,
        diagonal_probabilities=metrics.diagonal_probabilities,
        state_leakages=metrics.state_leakages,
    )


def select_cz_calibration_point(
    points: Sequence[CzCalibrationPoint],
    *,
    target_phase_rad: float = math.pi,
    max_leakage: float | None = None,
) -> CzCalibrationPoint:
    """Pick the point closest to ``target_phase_rad`` under leakage threshold."""
    if not points:
        raise ValueError("no CZ calibration points to select from")
    feasible = [
        point
        for point in points
        if max_leakage is None or point.leakage <= max_leakage
    ]
    if not feasible:
        best = min(point.leakage for point in points)
        raise ValueError(
            "no CZ calibration point satisfies "
            f"leakage <= {max_leakage!r} (minimum measured leakage {best!r})"
        )
    return min(
        feasible,
        key=lambda point: (
            circular_distance(point.conditional_phase_rad, target_phase_rad),
            point.leakage,
            point.duration_ns,
            point.peak_amp,
        ),
    )


def build_cz_coupler_entry(
    coupler: str,
    calibration: Mapping[str, Any],
    selected: CzCalibrationPoint,
    *,
    base_envelope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a calibration coupler entry with selected flux and residual Z."""
    entry = copy.deepcopy(dict(_coupler_entry(calibration, coupler)))
    if base_envelope is None:
        envelope = entry.get("flux")
        if not isinstance(envelope, Mapping):
            raise ValueError(f"coupler {coupler!r} has no flux envelope")
    else:
        envelope = base_envelope
    entry["flux"] = _scaled_flux(
        envelope,
        peak_amp=selected.peak_amp,
        duration_ns=selected.duration_ns,
    )
    entry["qubit_phases_rad"] = [
        selected.qubit_phases_rad[0],
        selected.qubit_phases_rad[1],
    ]
    return entry


def sweep_cz_calibration(
    coupler: str,
    calibration: Mapping[str, Any],
    circuit: Mapping[str, Any],
    *,
    peak_amps: Sequence[float],
    durations_ns: Sequence[float],
    target_phase_rad: float = math.pi,
    max_leakage: float | None = None,
    frame: str | None = None,
    compiler: str | Path | None = None,
    engine: Engine | str | Path | None = None,
) -> CzCalibrationResult:
    """Sweep coupler ``peak_amp`` and ``duration_ns`` and emit an entry.

    Every envelope is obtained by stretching the base coupler flux envelope to
    ``duration_ns`` and scaling its amplitude to ``peak_amp``.  A single engine
    handle is reused for all points.
    """
    if not peak_amps or not durations_ns:
        raise ValueError("peak_amps and durations_ns must be non-empty")
    peaks = [float(value) for value in peak_amps]
    durations = [float(value) for value in durations_ns]
    for value in peaks:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"peak_amps must be positive and finite, got {value!r}")
    for value in durations:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"durations_ns must be positive and finite, got {value!r}")
    entry = _coupler_entry(calibration, coupler)
    base_envelope = entry.get("flux")
    if not isinstance(base_envelope, Mapping):
        raise ValueError(f"coupler {coupler!r} has no flux envelope")
    runner = _engine_handle(engine)
    points: list[CzCalibrationPoint] = []
    for duration in durations:
        for peak in peaks:
            flux = _scaled_flux(
                base_envelope, peak_amp=peak, duration_ns=duration
            )
            points.append(
                measure_cz_pulse(
                    coupler,
                    calibration,
                    circuit,
                    envelope=flux,
                    frame=frame,
                    compiler=compiler,
                    engine=runner,
                )
            )
    selected = select_cz_calibration_point(
        points,
        target_phase_rad=target_phase_rad,
        max_leakage=max_leakage,
    )
    coupler_entry = build_cz_coupler_entry(
        coupler, calibration, selected, base_envelope=base_envelope
    )
    return CzCalibrationResult(
        coupler=coupler,
        points=tuple(points),
        selected=selected,
        coupler_entry=coupler_entry,
        target_phase_rad=target_phase_rad,
        max_leakage=max_leakage,
    )


def verify_cz_calibration(
    coupler: str,
    calibration: Mapping[str, Any],
    circuit: Mapping[str, Any],
    *,
    frame: str | None = None,
    compiler: str | Path | None = None,
    engine: Engine | str | Path | None = None,
) -> CzCalibrationPoint:
    """Measure an existing coupler calibration entry without sweeping."""
    return measure_cz_pulse(
        coupler,
        calibration,
        circuit,
        frame=frame,
        compiler=compiler,
        engine=engine,
    )
