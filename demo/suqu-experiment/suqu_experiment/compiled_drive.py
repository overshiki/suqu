"""Run a single driven pulse through the ``suquc --drive`` compiler path.

The compiler front end now understands the RF carrier and the frame choice
(``carrier_ghz``, ``phase`` and ``frame = "lab" | "rotating"``).  This module
exposes that path to Python with one keyword argument so a caller does not
have to hand-build the rotating-frame program with ``Program``/``Envelope``.

``frame="lab"`` asks the compiler to sample the real carrier into the drive
table; ``frame="rotating"`` asks it to emit the rotating-wave (RWA) program
built from the Hamiltonian eigenbasis.  As in the compiler, the lab program
evolves the Fock-basis Hamiltonian and returns Fock-basis states, while the
rotating program evolves the eigenbasis Hamiltonian and returns eigenbasis
amplitudes.  Populations in either case are in the basis the program used.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .circuit import CircuitError, circuit_from_terms, find_compiler
from .device import Device, Transmon
from .ir import decode_complex
from .run import Engine, SuquResult
from .units import Frequency

#: The compiler's lab-frame sampling minimum (matches frontend.ml).
MIN_SAMPLES_PER_PERIOD = 20.0


def build_drive_spec(
    *,
    duration: float,
    sample_dt: float,
    shape: str = "cosine",
    peak_amp: float = 1.0,
    sigma: float | None = None,
    drag_coeff: float = 0.0,
    carrier_ghz: float = 0.0,
    phase: float = 0.0,
    frame: str = "rotating",
    observable: str = "number",
) -> dict[str, Any]:
    """Return the JSON object accepted by ``suquc --drive``.

    ``carrier_ghz`` is a cyclic frequency in GHz and ``phase`` is in radians;
    ``frame`` is ``"lab"`` or ``"rotating"``.
    """
    if frame not in ("lab", "rotating"):
        raise ValueError(f"frame must be 'lab' or 'rotating', got {frame!r}")
    if not math.isfinite(carrier_ghz) or carrier_ghz < 0.0:
        raise ValueError(f"carrier_ghz must be finite and nonnegative, got {carrier_ghz!r}")
    if not math.isfinite(phase):
        raise ValueError(f"phase must be finite, got {phase!r}")
    drive: dict[str, Any] = {
        "duration": float(duration),
        "sample_dt": float(sample_dt),
        "shape": shape,
        "peak_amp": float(peak_amp),
        "drag_coeff": float(drag_coeff),
        "observable": observable,
        "carrier_ghz": float(carrier_ghz),
        "phase": float(phase),
        "frame": frame,
    }
    if sigma is not None:
        drive["sigma"] = float(sigma)
    return drive


def _carrier_ghz_for(
    source: Device | Mapping[str, Any],
    carrier_ghz: float | Frequency | None,
    detuning_ghz: float,
) -> float:
    """Resolve the drive carrier in cyclic GHz: an explicit Frequency/float
    (plus detuning) or the device's f01 transition."""
    if carrier_ghz is not None:
        if isinstance(carrier_ghz, Frequency):
            return carrier_ghz.ghz
        return float(carrier_ghz) + float(detuning_ghz)
    f01 = getattr(source, "f01", None)
    if f01 is None:
        raise ValueError(
            "carrier_ghz is required when the source has no f01 transition (pass a "
            "Transmon/Device with f01 or give carrier_ghz explicitly)"
        )
    return float(f01.ghz) + float(detuning_ghz)


def _circuit_for(
    source: Device | Mapping[str, Any], levels: int | None
) -> dict[str, Any]:
    """Convert a device or circuit mapping to the circuit JSON suquc expects."""
    if isinstance(source, Mapping):
        circuit = copy.deepcopy(dict(source))
        if levels is not None:
            circuit["trunc_ener_level"] = [int(levels)]
        return circuit
    if isinstance(source, Transmon):
        if source.ng != 0.0:
            raise ValueError("compiler drive path does not support Transmon.ng; pass a circuit dict")
        if source.el is None:
            raise ValueError(
                "compiler drive path needs a positive Transmon.el; pass a circuit dict"
            )
        circuit = circuit_from_terms(
            source.ec.value_2pi_ghz,
            source.ej.value_2pi_ghz,
            source.el.value_2pi_ghz,
        )
        circuit["flux"] = [[float(source.flux)]]
        circuit["junc_ratio"] = [[float(source.junc_ratio)]]
        circuit["trunc_ener_level"] = [int(levels if levels is not None else source.levels)]
        return circuit
    raise TypeError(
        f"expected a Transmon or a circuit mapping, got {type(source).__name__}"
    )


def _default_sample_dt(duration: float, carrier_ghz: float, frame: str) -> float:
    """Pick a grid spacing that evenly lands on ``duration`` and, for a lab
    carrier, satisfies the compiler's 20-samples-per-period requirement."""
    target = 0.1
    if frame == "lab" and carrier_ghz > 0.0:
        target = min(target, 1.0 / (MIN_SAMPLES_PER_PERIOD * carrier_ghz))
    intervals = max(1, int(math.ceil(duration / target - 1.0e-12)))
    return duration / intervals


def _decode_evolution(payload: Any) -> tuple[np.ndarray, np.ndarray]:
    """Decode the engine's evolution envelope into (time_points, states)."""
    if not isinstance(payload, Mapping):
        raise CircuitError("compiled drive result has no driven_evolution envelope")
    kind = payload.get("kind")
    if kind != "evolution":
        raise CircuitError(f"unexpected driven_evolution result kind {kind!r}")
    times = np.asarray(payload.get("time_points", []), dtype=float)
    raw_states = payload.get("states", [])
    states = np.array(
        [[decode_complex(entry) for entry in state] for state in raw_states],
        dtype=complex,
    )
    if states.ndim != 2:
        raise CircuitError(f"unexpected driven_evolution states shape {states.shape}")
    return times, states


def _decode_observable(payload: Any) -> np.ndarray:
    """Decode a scalar/time-series observable result into a complex array."""
    if isinstance(payload, Mapping):
        raise CircuitError("unexpected object-valued observable result")
    values = payload if isinstance(payload, list) else [payload]
    return np.array([decode_complex(value) for value in values], dtype=complex)


@dataclass
class CompiledDriveResult:
    """Result of :func:`run_compiled_drive`."""

    result: SuquResult
    program: dict[str, Any]
    drive: dict[str, Any]
    circuit: dict[str, Any]
    frame: str
    time_points: np.ndarray
    states: np.ndarray
    observable: np.ndarray

    @property
    def populations(self) -> np.ndarray:
        """``|amplitude|**2`` in the basis used by the emitted program."""
        return np.abs(self.states) ** 2

    @property
    def final_state(self) -> np.ndarray:
        """State vector at the last time point (in the program's basis)."""
        return self.states[-1]

    @property
    def final_populations(self) -> np.ndarray:
        """Level populations at the final time point."""
        return self.populations[-1]

    @property
    def final_observable(self) -> complex:
        """Final expectation value of the requested observable."""
        return complex(self.observable[-1])


def run_compiled_drive(
    source: Device | Mapping[str, Any],
    *,
    frame: str = "rotating",
    duration: float = 20.0,
    sample_dt: float | None = None,
    shape: str = "cosine",
    peak_amp: float = 1.0,
    sigma: float | None = None,
    drag_coeff: float = 0.0,
    phase: float = 0.0,
    carrier_ghz: float | Frequency | None = None,
    detuning_ghz: float = 0.0,
    observable: str = "number",
    levels: int | None = None,
    engine: Engine | None = None,
    compiler: str | Path | None = None,
) -> CompiledDriveResult:
    """Compile one pulse with ``suquc --drive`` and execute the emitted IR.

    ``frame`` is the single frame choice: ``"rotating"`` (default) or
    ``"lab"``.  ``carrier_ghz`` defaults to the device's ``f01`` plus
    ``detuning_ghz``; pass a float (cyclic GHz) or :class:`Frequency` to
    override.  When ``sample_dt`` is omitted the helper picks a grid that
    lands on ``duration`` and respects the compiler's 20-samples-per-period
    rule for a lab carrier.
    """
    carrier = _carrier_ghz_for(source, carrier_ghz, detuning_ghz)
    circuit = _circuit_for(source, levels)
    dt = (
        float(sample_dt)
        if sample_dt is not None
        else _default_sample_dt(float(duration), carrier, frame)
    )
    drive = build_drive_spec(
        duration=duration,
        sample_dt=dt,
        shape=shape,
        peak_amp=peak_amp,
        sigma=sigma,
        drag_coeff=drag_coeff,
        carrier_ghz=carrier,
        phase=phase,
        frame=frame,
        observable=observable,
    )
    executable = find_compiler(compiler)
    with tempfile.TemporaryDirectory() as directory:
        directory_path = Path(directory)
        circuit_path = directory_path / "circuit.json"
        drive_path = directory_path / "drive.json"
        ir_path = directory_path / "program.ir.json"
        circuit_path.write_text(json.dumps(circuit), encoding="utf-8")
        drive_path.write_text(json.dumps(drive), encoding="utf-8")
        completed = subprocess.run(
            [
                str(executable),
                str(circuit_path),
                "--drive",
                str(drive_path),
                "-o",
                str(ir_path),
            ],
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise CircuitError(
                f"suquc failed ({completed.returncode}): {completed.stderr.strip()}"
            )
        program = json.loads(ir_path.read_text(encoding="utf-8"))
    runner = engine if engine is not None else Engine()
    result = runner.run(program)
    times, states = _decode_evolution(result.values.get("driven_evolution"))
    observable_values = _decode_observable(result.values.get("observable"))
    return CompiledDriveResult(
        result=result,
        program=program,
        drive=drive,
        circuit=circuit,
        frame=frame,
        time_points=times,
        states=states,
        observable=observable_values,
    )
