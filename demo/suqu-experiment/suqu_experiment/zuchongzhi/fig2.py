"""Zuchongzhi Fig. 2 f-LRU and e-RST spectroscopy library.

The experiment profile is entirely caller supplied: no Zuchongzhi chip
constants live in this module.  Each sweep point builds a calibration with
the opt-in flux-modulated transmon model, compiles ``LRU Qnn`` (panel a) or
``ERST Qnn`` (panel b), patches the compiled ``evolve`` operation initial
state to ``|f, 0>`` or ``|e, 0>``, runs the engine and sums the final density
diagonal into the qutrit populations ``P_g``, ``P_e`` and ``P_f``.

The ordered product index is the QCIS reset convention
``qutrit_level * resonator_levels + resonator_level`` (qutrit levels 0, 1, 2
for g, e, f).  Panel (a) uses ``P_f`` depletion as its signal; panel (b) uses
``P_e`` residual as its signal.  Both expose all three populations.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..qcis import QcisResult, make_envelope
from ..run import Engine
from ..suqu import CompiledProgram, _decode_result, compile_program

PANEL_F_LRU = "f_lru"
PANEL_E_RST = "e_rst"
PANELS = (PANEL_F_LRU, PANEL_E_RST)

_PANEL_ALIASES = {
    "a": PANEL_F_LRU,
    "f_lru": PANEL_F_LRU,
    "lru": PANEL_F_LRU,
    "b": PANEL_E_RST,
    "e_rst": PANEL_E_RST,
    "erst": PANEL_E_RST,
}

_GATE_SHAPES = ("gaussian", "cosine", "square", "triangle", "erf_flat_top")
_SIDEBAND_SHAPES = ("erf_flat_top", "table")
_QUTRIT_LEVELS = 3


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return result


def _positive_float(value: Any, label: str) -> float:
    result = _finite_float(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive and finite, got {value!r}")
    return result


def _nonnegative_float(value: Any, label: str) -> float:
    result = _finite_float(value, label)
    if result < 0.0:
        raise ValueError(f"{label} must be non-negative and finite, got {value!r}")
    return result


def _integer_at_least(value: Any, minimum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value!r}")
    return value


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a JSON object")
    return value


def _require_keys(
    document: Mapping[str, Any], required: Sequence[str], allowed: Sequence[str], path: str
) -> None:
    for key in document:
        if key not in allowed:
            raise ValueError(f"unknown key {path}.{key}" if path else f"unknown key {key}")
    missing = [key for key in required if key not in document]
    if missing:
        missing_path = ", ".join(f"{path}.{key}" if path else key for key in missing)
        raise ValueError(f"missing required key(s) {missing_path}")


def _normalise_points(
    points: Any, active_duration_ns: float, label: str
) -> tuple[tuple[float, float], ...]:
    if not isinstance(points, (list, tuple)):
        raise ValueError(f"{label} must be an array of [time_ns, value] pairs")
    if len(points) < 2:
        raise ValueError(f"{label} must contain at least two [time_ns, value] pairs")
    cleaned: list[tuple[float, float]] = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(
                f"{label}[{index}] must be a [time_ns, value] pair"
            )
        time_ns = _finite_float(point[0], f"{label}[{index}][0]")
        value = _finite_float(point[1], f"{label}[{index}][1]")
        cleaned.append((time_ns, value))
    for index in range(1, len(cleaned)):
        if cleaned[index][0] <= cleaned[index - 1][0]:
            raise ValueError(
                f"{label} times must be strictly increasing "
                f"({cleaned[index][0]} ns at index {index} follows "
                f"{cleaned[index - 1][0]} ns)"
            )
    tolerance = 1e-9 * max(1.0, active_duration_ns)
    if abs(cleaned[0][0]) > tolerance:
        raise ValueError(f"{label} must start at 0 ns, got {cleaned[0][0]} ns")
    if abs(cleaned[-1][0] - active_duration_ns) > tolerance:
        raise ValueError(
            f"{label} must end at active duration {active_duration_ns} ns, "
            f"got {cleaned[-1][0]} ns"
        )
    cleaned[0] = (0.0, cleaned[0][1])
    cleaned[-1] = (active_duration_ns, cleaned[-1][1])
    return tuple(cleaned)


@dataclass(frozen=True)
class FluxTransmonProfile:
    """Explicit transmon parameters used by both calibration and models."""

    ec_ghz: float
    ej0_ghz: float
    f01_ghz: float
    anharmonicity_ghz: float

    def __post_init__(self) -> None:
        _positive_float(self.ec_ghz, "transmon.ec_ghz")
        _positive_float(self.ej0_ghz, "transmon.ej0_ghz")
        _positive_float(self.f01_ghz, "transmon.f01_ghz")
        anharmonicity = _finite_float(
            self.anharmonicity_ghz, "transmon.anharmonicity_ghz"
        )
        if anharmonicity == 0.0:
            raise ValueError("transmon.anharmonicity_ghz must be non-zero")

    def to_json(self) -> dict[str, Any]:
        return {
            "ec_ghz": self.ec_ghz,
            "ej0_ghz": self.ej0_ghz,
            "f01_ghz": self.f01_ghz,
            "anharmonicity_ghz": self.anharmonicity_ghz,
        }

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str = "transmon") -> "FluxTransmonProfile":
        data = _mapping(document, path)
        allowed = ("ec_ghz", "ej0_ghz", "f01_ghz", "anharmonicity_ghz")
        _require_keys(data, allowed, allowed, path)
        return cls(
            ec_ghz=_positive_float(data["ec_ghz"], f"{path}.ec_ghz"),
            ej0_ghz=_positive_float(data["ej0_ghz"], f"{path}.ej0_ghz"),
            f01_ghz=_positive_float(data["f01_ghz"], f"{path}.f01_ghz"),
            anharmonicity_ghz=_finite_float(
                data["anharmonicity_ghz"], f"{path}.anharmonicity_ghz"
            ),
        )


@dataclass(frozen=True)
class ResonatorProfile:
    """Explicit resonator readout/bus parameters."""

    frequency_ghz: float
    kappa_per_ns: float
    coupling_ghz: float
    levels: int

    def __post_init__(self) -> None:
        _positive_float(self.frequency_ghz, "resonator.frequency_ghz")
        _positive_float(self.kappa_per_ns, "resonator.kappa_per_ns")
        _positive_float(self.coupling_ghz, "resonator.coupling_ghz")
        _integer_at_least(self.levels, 2, "resonator.levels")

    def to_json(self) -> dict[str, Any]:
        return {
            "frequency_ghz": self.frequency_ghz,
            "kappa_per_ns": self.kappa_per_ns,
            "coupling_ghz": self.coupling_ghz,
            "levels": self.levels,
        }

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str = "resonator") -> "ResonatorProfile":
        data = _mapping(document, path)
        allowed = ("frequency_ghz", "kappa_per_ns", "coupling_ghz", "levels")
        _require_keys(data, allowed, allowed, path)
        return cls(
            frequency_ghz=_positive_float(data["frequency_ghz"], f"{path}.frequency_ghz"),
            kappa_per_ns=_positive_float(data["kappa_per_ns"], f"{path}.kappa_per_ns"),
            coupling_ghz=_positive_float(data["coupling_ghz"], f"{path}.coupling_ghz"),
            levels=_integer_at_least(data["levels"], 2, f"{path}.levels"),
        )


@dataclass(frozen=True)
class GateEnvelopeProfile:
    """Explicit pi/pi_half calibration envelope; no hidden defaults."""

    shape: str
    duration_ns: float
    peak_amp: float
    drag_coeff: float = 0.0
    sigma: float | None = None
    rise_ns: float | None = None

    def __post_init__(self) -> None:
        if self.shape not in _GATE_SHAPES:
            raise ValueError(
                f"gate envelope shape must be one of {_GATE_SHAPES}, got {self.shape!r}"
            )
        _positive_float(self.duration_ns, "gate envelope duration_ns")
        _positive_float(self.peak_amp, "gate envelope peak_amp")
        _finite_float(self.drag_coeff, "gate envelope drag_coeff")
        self.to_envelope_json()

    def to_envelope_json(self) -> dict[str, Any]:
        return make_envelope(
            self.shape,
            self.duration_ns,
            self.peak_amp,
            sigma=self.sigma,
            drag_coeff=self.drag_coeff,
            rise_ns=self.rise_ns,
        )

    def to_json(self) -> dict[str, Any]:
        data = self.to_envelope_json()
        for key in ("sigma", "rise_ns"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str) -> "GateEnvelopeProfile":
        data = _mapping(document, path)
        allowed = ("shape", "duration_ns", "peak_amp", "drag_coeff", "sigma", "rise_ns")
        _require_keys(data, ("shape", "duration_ns", "peak_amp"), allowed, path)
        return cls(
            shape=str(data["shape"]),
            duration_ns=_positive_float(data["duration_ns"], f"{path}.duration_ns"),
            peak_amp=_positive_float(data["peak_amp"], f"{path}.peak_amp"),
            drag_coeff=_finite_float(data.get("drag_coeff", 0.0), f"{path}.drag_coeff"),
            sigma=None
            if data.get("sigma") is None
            else _positive_float(data["sigma"], f"{path}.sigma"),
            rise_ns=None
            if data.get("rise_ns") is None
            else _positive_float(data["rise_ns"], f"{path}.rise_ns"),
        )


@dataclass(frozen=True)
class SidebandProfile:
    """Calibrated sideband descriptor for f-LRU or e-RST."""

    frequency_ghz: float
    effective_coupling_ghz: float
    duration_ns: float
    padding_ns: float
    shape: str
    rise_ns: float | None = None
    points: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        _positive_float(self.frequency_ghz, "sideband.frequency_ghz")
        _positive_float(self.effective_coupling_ghz, "sideband.effective_coupling_ghz")
        _positive_float(self.duration_ns, "sideband.duration_ns")
        _nonnegative_float(self.padding_ns, "sideband.padding_ns")
        active = self.duration_ns - 2.0 * self.padding_ns
        if active <= 0.0:
            raise ValueError(
                "sideband must satisfy 2*padding_ns < duration_ns "
                f"(got padding_ns={self.padding_ns!r}, duration_ns={self.duration_ns!r})"
            )
        if self.shape not in _SIDEBAND_SHAPES:
            raise ValueError(
                f"sideband shape must be 'erf_flat_top' or 'table', got {self.shape!r}"
            )
        if self.shape == "erf_flat_top":
            if self.points is not None:
                raise ValueError("sideband points is only valid for shape 'table'")
            if self.rise_ns is None:
                raise ValueError("sideband erf_flat_top requires rise_ns")
            rise = _positive_float(self.rise_ns, "sideband.rise_ns")
            if not (2.0 * rise < active):
                raise ValueError(
                    "sideband erf_flat_top requires 2*rise_ns < duration_ns - 2*padding_ns "
                    f"(active={active!r} ns, rise_ns={rise!r} ns)"
                )
        else:
            if self.rise_ns is not None:
                raise ValueError("sideband rise_ns is only valid for shape 'erf_flat_top'")
            if self.points is None:
                raise ValueError("sideband table requires points")
            normalised = _normalise_points(self.points, active, "sideband.points")
            object.__setattr__(self, "points", normalised)

    def to_descriptor(self, *, frequency_ghz: float | None = None) -> dict[str, Any]:
        frequency = (
            self.frequency_ghz
            if frequency_ghz is None
            else _positive_float(frequency_ghz, "sideband.frequency_ghz")
        )
        descriptor: dict[str, Any] = {
            "frequency_ghz": frequency,
            "effective_coupling_ghz": self.effective_coupling_ghz,
            "duration_ns": self.duration_ns,
            "padding_ns": self.padding_ns,
            "shape": self.shape,
        }
        if self.shape == "erf_flat_top":
            descriptor["rise_ns"] = self.rise_ns
        else:
            assert self.points is not None
            descriptor["points"] = [[time_ns, value] for time_ns, value in self.points]
        return descriptor

    def to_json(self) -> dict[str, Any]:
        return self.to_descriptor()

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str) -> "SidebandProfile":
        data = _mapping(document, path)
        allowed = (
            "frequency_ghz",
            "effective_coupling_ghz",
            "duration_ns",
            "padding_ns",
            "shape",
            "rise_ns",
            "points",
        )
        _require_keys(
            data,
            ("frequency_ghz", "effective_coupling_ghz", "duration_ns", "padding_ns", "shape"),
            allowed,
            path,
        )
        raw_shape = str(data["shape"])
        rise_ns = data.get("rise_ns")
        points = data.get("points")
        if raw_shape == "erf_flat_top":
            if rise_ns is None:
                raise ValueError(f"missing required key {path}.rise_ns")
            if points is not None:
                raise ValueError(f"{path}.points is only valid for shape 'table'")
            parsed_points = None
        elif raw_shape == "table":
            if rise_ns is not None:
                raise ValueError(f"{path}.rise_ns is only valid for shape 'erf_flat_top'")
            if points is None:
                raise ValueError(f"missing required key {path}.points")
            parsed_points = points
        else:
            raise ValueError(
                f"{path}.shape has unknown shape {raw_shape!r} "
                "(expected erf_flat_top or table)"
            )
        duration_ns = _positive_float(data["duration_ns"], f"{path}.duration_ns")
        padding_ns = _nonnegative_float(data["padding_ns"], f"{path}.padding_ns")
        active = duration_ns - 2.0 * padding_ns
        if active <= 0.0:
            raise ValueError(
                f"{path} must satisfy 2*padding_ns < duration_ns "
                f"(got padding_ns={padding_ns!r}, duration_ns={duration_ns!r})"
            )
        normalised_points = None
        if raw_shape == "table":
            normalised_points = _normalise_points(points, active, f"{path}.points")
        return cls(
            frequency_ghz=_positive_float(data["frequency_ghz"], f"{path}.frequency_ghz"),
            effective_coupling_ghz=_positive_float(
                data["effective_coupling_ghz"], f"{path}.effective_coupling_ghz"
            ),
            duration_ns=duration_ns,
            padding_ns=padding_ns,
            shape=raw_shape,
            rise_ns=None
            if rise_ns is None
            else _positive_float(rise_ns, f"{path}.rise_ns"),
            points=normalised_points,
        )


@dataclass(frozen=True)
class SweepGrid:
    """Inclusive linear sweep grid with an explicit count."""

    start: float
    stop: float
    count: int

    def __post_init__(self) -> None:
        start = _finite_float(self.start, "grid.start")
        stop = _finite_float(self.stop, "grid.stop")
        count = _integer_at_least(self.count, 1, "grid.count")
        if stop < start:
            raise ValueError(f"grid.stop must be >= grid.start (got {start!r}..{stop!r})")
        if count == 1 and start != stop:
            raise ValueError("grid.count == 1 requires grid.start == grid.stop")
        if count > 1 and not (stop > start):
            raise ValueError("grid.count > 1 requires grid.stop > grid.start")

    def values(self) -> tuple[float, ...]:
        if self.count == 1:
            return (float(self.start),)
        return tuple(
            float(value)
            for value in np.linspace(self.start, self.stop, self.count, dtype=float)
        )

    def to_json(self) -> dict[str, Any]:
        return {"start": self.start, "stop": self.stop, "count": self.count}

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str) -> "SweepGrid":
        data = _mapping(document, path)
        allowed = ("start", "stop", "count")
        _require_keys(data, allowed, allowed, path)
        return cls(
            start=_finite_float(data["start"], f"{path}.start"),
            stop=_finite_float(data["stop"], f"{path}.stop"),
            count=_integer_at_least(data["count"], 1, f"{path}.count"),
        )


@dataclass(frozen=True)
class PanelProfile:
    """Explicit coarse and fine grids for one Fig. 2 panel."""

    coarse_frequencies_ghz: SweepGrid
    coarse_amplitudes_phi0: SweepGrid
    fine_amplitudes_phi0: SweepGrid

    def __post_init__(self) -> None:
        if not isinstance(self.coarse_frequencies_ghz, SweepGrid):
            raise ValueError("panel.coarse_frequencies_ghz must be a SweepGrid")
        if not isinstance(self.coarse_amplitudes_phi0, SweepGrid):
            raise ValueError("panel.coarse_amplitudes_phi0 must be a SweepGrid")
        if not isinstance(self.fine_amplitudes_phi0, SweepGrid):
            raise ValueError("panel.fine_amplitudes_phi0 must be a SweepGrid")
        for label, grid in (
            ("coarse_frequencies_ghz", self.coarse_frequencies_ghz),
            ("coarse_amplitudes_phi0", self.coarse_amplitudes_phi0),
            ("fine_amplitudes_phi0", self.fine_amplitudes_phi0),
        ):
            for value in grid.values():
                _positive_float(value, f"panel.{label} value")

    def to_json(self) -> dict[str, Any]:
        return {
            "coarse_frequencies_ghz": self.coarse_frequencies_ghz.to_json(),
            "coarse_amplitudes_phi0": self.coarse_amplitudes_phi0.to_json(),
            "fine_amplitudes_phi0": self.fine_amplitudes_phi0.to_json(),
        }

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str) -> "PanelProfile":
        data = _mapping(document, path)
        allowed = (
            "coarse_frequencies_ghz",
            "coarse_amplitudes_phi0",
            "fine_amplitudes_phi0",
        )
        _require_keys(data, allowed, allowed, path)
        return cls(
            coarse_frequencies_ghz=SweepGrid.from_json(
                data["coarse_frequencies_ghz"], f"{path}.coarse_frequencies_ghz"
            ),
            coarse_amplitudes_phi0=SweepGrid.from_json(
                data["coarse_amplitudes_phi0"], f"{path}.coarse_amplitudes_phi0"
            ),
            fine_amplitudes_phi0=SweepGrid.from_json(
                data["fine_amplitudes_phi0"], f"{path}.fine_amplitudes_phi0"
            ),
        )


def _has_josephson_node(flux_bias_phi0: float, amplitude_phi0: float) -> bool:
    low = flux_bias_phi0 - amplitude_phi0
    high = flux_bias_phi0 + amplitude_phi0
    first_integer = math.ceil(low - 0.5)
    last_integer = math.floor(high - 0.5)
    return first_integer <= last_integer


def _panel_max_amplitude(profile: "Fig2Profile", panel: str) -> float:
    panel_profile = profile.panel_a if panel == PANEL_F_LRU else profile.panel_b
    values = (
        panel_profile.coarse_amplitudes_phi0.values()
        + panel_profile.fine_amplitudes_phi0.values()
    )
    return max(values)


@dataclass(frozen=True)
class Fig2Profile:
    """Explicit experiment profile for both Zuchongzhi Fig. 2 panels."""

    qubit: str
    transmon: FluxTransmonProfile
    resonator: ResonatorProfile
    pi: GateEnvelopeProfile
    pi_half: GateEnvelopeProfile
    f_lru: SidebandProfile
    e_rst: SidebandProfile
    flux_bias_phi0: float
    panel_a: PanelProfile
    panel_b: PanelProfile
    ancilla_f_lru: SidebandProfile | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.qubit, str) or not self.qubit.startswith("Q") or not self.qubit[1:].isdigit():
            raise ValueError(f"profile.qubit must look like Q<digits>, got {self.qubit!r}")
        if not isinstance(self.transmon, FluxTransmonProfile):
            raise ValueError("profile.transmon must be a FluxTransmonProfile")
        if not isinstance(self.resonator, ResonatorProfile):
            raise ValueError("profile.resonator must be a ResonatorProfile")
        if not isinstance(self.pi, GateEnvelopeProfile) or not isinstance(
            self.pi_half, GateEnvelopeProfile
        ):
            raise ValueError("profile.pi and profile.pi_half must be GateEnvelopeProfile")
        if not isinstance(self.f_lru, SidebandProfile) or not isinstance(
            self.e_rst, SidebandProfile
        ):
            raise ValueError("profile.f_lru and profile.e_rst must be SidebandProfile")
        if self.ancilla_f_lru is not None and not isinstance(
            self.ancilla_f_lru, SidebandProfile
        ):
            raise ValueError("profile.ancilla_f_lru must be a SidebandProfile")
        if not isinstance(self.panel_a, PanelProfile) or not isinstance(
            self.panel_b, PanelProfile
        ):
            raise ValueError("profile.panel_a and profile.panel_b must be PanelProfile")
        bias = _finite_float(self.flux_bias_phi0, "profile.flux_bias_phi0")
        for panel in PANELS:
            max_amplitude = _panel_max_amplitude(self, panel)
            if _has_josephson_node(bias, max_amplitude):
                raise ValueError(
                    f"profile flux range [{bias - max_amplitude}, "
                    f"{bias + max_amplitude}] phi0 for panel {panel!r} contains a "
                    "Josephson node (0.5 + integer)"
                )

    def panel_for(self, panel: str) -> PanelProfile:
        canonical = normalise_panel(panel)
        return self.panel_a if canonical == PANEL_F_LRU else self.panel_b

    def to_json(self) -> dict[str, Any]:
        document = {
            "qubit": self.qubit,
            "transmon": self.transmon.to_json(),
            "resonator": self.resonator.to_json(),
            "pi": self.pi.to_json(),
            "pi_half": self.pi_half.to_json(),
            "f_lru": self.f_lru.to_json(),
            "e_rst": self.e_rst.to_json(),
            "flux_bias_phi0": self.flux_bias_phi0,
            "panel_a": self.panel_a.to_json(),
            "panel_b": self.panel_b.to_json(),
        }
        if self.ancilla_f_lru is not None:
            document["ancilla_f_lru"] = self.ancilla_f_lru.to_json()
        return document

    def to_json_text(self) -> str:
        return json.dumps(self.to_json(), indent=2, sort_keys=True, allow_nan=False) + "\n"

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json_text(), encoding="utf-8")
        return destination

    @classmethod
    def from_json(cls, document: Mapping[str, Any], path: str = "profile") -> "Fig2Profile":
        data = _mapping(document, path)
        allowed = (
            "qubit",
            "transmon",
            "resonator",
            "pi",
            "pi_half",
            "f_lru",
            "e_rst",
            "flux_bias_phi0",
            "panel_a",
            "panel_b",
        )
        allowed_with_ancilla = allowed + ("ancilla_f_lru",)
        _require_keys(data, allowed, allowed_with_ancilla, path)
        return cls(
            qubit=str(data["qubit"]),
            transmon=FluxTransmonProfile.from_json(data["transmon"], f"{path}.transmon"),
            resonator=ResonatorProfile.from_json(data["resonator"], f"{path}.resonator"),
            pi=GateEnvelopeProfile.from_json(data["pi"], f"{path}.pi"),
            pi_half=GateEnvelopeProfile.from_json(data["pi_half"], f"{path}.pi_half"),
            f_lru=SidebandProfile.from_json(data["f_lru"], f"{path}.f_lru"),
            e_rst=SidebandProfile.from_json(data["e_rst"], f"{path}.e_rst"),
            flux_bias_phi0=_finite_float(data["flux_bias_phi0"], f"{path}.flux_bias_phi0"),
            panel_a=PanelProfile.from_json(data["panel_a"], f"{path}.panel_a"),
            panel_b=PanelProfile.from_json(data["panel_b"], f"{path}.panel_b"),
            ancilla_f_lru=None
            if "ancilla_f_lru" not in data
            else SidebandProfile.from_json(
                data["ancilla_f_lru"], f"{path}.ancilla_f_lru"
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Fig2Profile":
        source = Path(path)
        return cls.from_json(json.loads(source.read_text(encoding="utf-8")), str(source))


def normalise_panel(panel: str) -> str:
    if not isinstance(panel, str) or panel.lower() not in _PANEL_ALIASES:
        raise ValueError(
            f"panel must be one of {PANELS} (or aliases a/b), got {panel!r}"
        )
    return _PANEL_ALIASES[panel.lower()]


def program_text(profile: Fig2Profile, panel: str) -> str:
    canonical = normalise_panel(panel)
    instruction = "LRU" if canonical == PANEL_F_LRU else "ERST"
    return f"{instruction} {profile.qubit}\n"


def calibration_for_point(
    profile: Fig2Profile,
    panel: str,
    *,
    frequency_ghz: float,
    modulation_amplitude_phi0: float,
) -> dict[str, Any]:
    """Build one calibration JSON dictionary for a sweep point."""
    canonical = normalise_panel(panel)
    frequency = _positive_float(frequency_ghz, "frequency_ghz")
    amplitude = _positive_float(
        modulation_amplitude_phi0, "modulation_amplitude_phi0"
    )
    bias = _finite_float(profile.flux_bias_phi0, "profile.flux_bias_phi0")
    if _has_josephson_node(bias, amplitude):
        raise ValueError(
            f"point flux range [{bias - amplitude}, {bias + amplitude}] phi0 "
            "contains a Josephson node (0.5 + integer)"
        )
    f_lru_frequency = frequency if canonical == PANEL_F_LRU else profile.f_lru.frequency_ghz
    e_rst_frequency = frequency if canonical == PANEL_E_RST else profile.e_rst.frequency_ghz
    f_lru_descriptor = profile.f_lru.to_descriptor(frequency_ghz=f_lru_frequency)
    if profile.ancilla_f_lru is None:
        rst_f_lru_descriptor = copy.deepcopy(f_lru_descriptor)
    else:
        rst_f_lru_descriptor = profile.ancilla_f_lru.to_descriptor()
    e_rst_descriptor = profile.e_rst.to_descriptor(frequency_ghz=e_rst_frequency)
    qubit_entry = {
        "mode": 0,
        "f01_ghz": profile.transmon.f01_ghz,
        "anharmonicity_ghz": profile.transmon.anharmonicity_ghz,
        "pi": profile.pi.to_envelope_json(),
        "pi_half": profile.pi_half.to_envelope_json(),
        "resonator": {
            "frequency_ghz": profile.resonator.frequency_ghz,
            "kappa_per_ns": profile.resonator.kappa_per_ns,
            "coupling_ghz": profile.resonator.coupling_ghz,
            "levels": profile.resonator.levels,
        },
        "lru": copy.deepcopy(f_lru_descriptor),
        "rst": {
            "f_lru": rst_f_lru_descriptor,
            "e_rst": copy.deepcopy(e_rst_descriptor),
        },
        "flux_modulation": {
            "ec_ghz": profile.transmon.ec_ghz,
            "ej0_ghz": profile.transmon.ej0_ghz,
            "flux_bias_phi0": bias,
            "modulation_amplitude_phi0": amplitude,
        },
    }
    return {
        "frame": "rotating",
        "qubits": {profile.qubit: qubit_entry},
    }


@dataclass(frozen=True)
class SweepPoint:
    """One complete QCIS experiment point."""

    panel: str
    pulse: str
    frequency_ghz: float
    modulation_amplitude_phi0: float
    qcis: str


def make_sweep_point(
    profile: Fig2Profile,
    panel: str,
    *,
    frequency_ghz: float,
    modulation_amplitude_phi0: float,
) -> SweepPoint:
    canonical = normalise_panel(panel)
    frequency = _positive_float(frequency_ghz, "frequency_ghz")
    amplitude = _positive_float(
        modulation_amplitude_phi0, "modulation_amplitude_phi0"
    )
    bias = _finite_float(profile.flux_bias_phi0, "profile.flux_bias_phi0")
    if _has_josephson_node(bias, amplitude):
        raise ValueError(
            f"point flux range [{bias - amplitude}, {bias + amplitude}] phi0 "
            "contains a Josephson node (0.5 + integer)"
        )
    pulse = "LRU" if canonical == PANEL_F_LRU else "ERST"
    return SweepPoint(
        panel=canonical,
        pulse=pulse,
        frequency_ghz=frequency,
        modulation_amplitude_phi0=amplitude,
        qcis=program_text(profile, canonical),
    )


def coarse_axes(
    profile: Fig2Profile, panel: str
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    panel_profile = profile.panel_for(panel)
    return (
        panel_profile.coarse_frequencies_ghz.values(),
        panel_profile.coarse_amplitudes_phi0.values(),
    )


def coarse_points(profile: Fig2Profile, panel: str) -> tuple[SweepPoint, ...]:
    canonical = normalise_panel(panel)
    frequencies, amplitudes = coarse_axes(profile, canonical)
    return tuple(
        make_sweep_point(
            profile,
            canonical,
            frequency_ghz=frequency,
            modulation_amplitude_phi0=amplitude,
        )
        for amplitude in amplitudes
        for frequency in frequencies
    )


@dataclass(frozen=True)
class LevelPopulations:
    """Qutrit level populations summed over resonator levels."""

    p_g: float
    p_e: float
    p_f: float

    @property
    def total(self) -> float:
        return self.p_g + self.p_e + self.p_f

    def as_dict(self) -> dict[str, float]:
        return {"p_g": self.p_g, "p_e": self.p_e, "p_f": self.p_f}


def basis_index(level: int, resonator_levels: int) -> int:
    """Product-space basis index for qutrit level and resonator state 0."""
    if isinstance(level, bool) or not isinstance(level, int) or not (0 <= level < _QUTRIT_LEVELS):
        raise ValueError(f"qutrit level must be 0, 1, or 2, got {level!r}")
    levels = _integer_at_least(resonator_levels, 2, "resonator_levels")
    return level * levels


def panel_signal(panel: str, populations: LevelPopulations) -> float:
    canonical = normalise_panel(panel)
    return populations.p_f if canonical == PANEL_F_LRU else populations.p_e


def level_populations(
    density: Any, resonator_levels: int
) -> LevelPopulations:
    """Sum the diagonal over resonator levels for qutrit levels g, e, f."""
    levels = _integer_at_least(resonator_levels, 2, "resonator_levels")
    matrix = np.asarray(density, dtype=complex)
    expected = _QUTRIT_LEVELS * levels
    if matrix.shape != (expected, expected):
        raise ValueError(
            f"density matrix must have shape ({expected}, {expected}), got {matrix.shape}"
        )
    diagonal = np.diag(matrix).real
    if not np.all(np.isfinite(diagonal)):
        raise ValueError("density matrix diagonal contains non-finite values")
    populations = []
    for level in range(_QUTRIT_LEVELS):
        start = level * levels
        populations.append(float(np.sum(diagonal[start : start + levels])))
    return LevelPopulations(p_g=populations[0], p_e=populations[1], p_f=populations[2])


def prepare_initial_state(
    compiled: CompiledProgram | Mapping[str, Any],
    *,
    resonator_levels: int,
    level: int,
) -> dict[str, Any]:
    """Return a deep-copied IR document with the evolve initial state patched."""
    levels = _integer_at_least(resonator_levels, 2, "resonator_levels")
    index = basis_index(level, levels)
    document = compiled.ir if isinstance(compiled, CompiledProgram) else compiled
    patched = copy.deepcopy(dict(document))
    operations = patched.get("operations")
    if not isinstance(operations, list):
        raise ValueError("compiled IR must contain an operations array")
    evolve_indices = [
        position
        for position, operation in enumerate(operations)
        if isinstance(operation, Mapping) and operation.get("op") == "evolve"
    ]
    if len(evolve_indices) != 1:
        raise ValueError(
            f"expected exactly one evolve operation, found {len(evolve_indices)}"
        )
    evolve = operations[evolve_indices[0]]
    if not isinstance(evolve, dict):
        evolve = dict(evolve)
        operations[evolve_indices[0]] = evolve
    initial_state = evolve.get("initial_state")
    dimensions = (
        len(initial_state)
        if isinstance(initial_state, list)
        else _dimension_from_evolve(evolve)
    )
    expected = _QUTRIT_LEVELS * levels
    if dimensions != expected:
        raise ValueError(
            f"compiled evolution dimension {dimensions} does not match "
            f"3 * resonator_levels = {expected}"
        )
    if index >= dimensions:
        raise ValueError(
            f"basis index {index} is outside evolution dimension {dimensions}"
        )
    vector = [0.0] * dimensions
    vector[index] = 1.0
    evolve["initial_state"] = vector
    if "initial_state_operand" in evolve:
        evolve["initial_state_operand"] = None
    return patched


def _dimension_from_evolve(evolve: Mapping[str, Any]) -> int:
    initial_state_operand = evolve.get("initial_state_operand")
    if isinstance(initial_state_operand, Mapping):
        for key in ("dim", "dimension", "size"):
            value = initial_state_operand.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    raise ValueError("evolve operation is missing a literal initial_state vector")


@dataclass
class PointResult:
    """Engine result and summed qutrit populations for one sweep point."""

    point: SweepPoint
    initial_level: int
    populations: LevelPopulations
    signal: float
    final_density: np.ndarray
    densities: np.ndarray | None
    time_points: Any
    result: QcisResult


def _engine_handle(engine: Engine | str | Path | None) -> Engine:
    if isinstance(engine, Engine):
        return engine
    return Engine(engine)


def run_point(
    profile: Fig2Profile,
    panel: str,
    *,
    frequency_ghz: float,
    modulation_amplitude_phi0: float,
    initial_level: int | None = None,
    compiler: str | Path | None = None,
    engine: Engine | str | Path | None = None,
) -> PointResult:
    """Compile and run one sweep point with its panel basis state."""
    canonical = normalise_panel(panel)
    level = (2 if canonical == PANEL_F_LRU else 1) if initial_level is None else initial_level
    point = make_sweep_point(
        profile,
        canonical,
        frequency_ghz=frequency_ghz,
        modulation_amplitude_phi0=modulation_amplitude_phi0,
    )
    calibration = calibration_for_point(
        profile,
        canonical,
        frequency_ghz=point.frequency_ghz,
        modulation_amplitude_phi0=point.modulation_amplitude_phi0,
    )
    compiled = compile_program(
        point.qcis,
        format="qcis",
        target="qcis",
        calibration=calibration,
        compiler=compiler,
    )
    patched_ir = prepare_initial_state(
        compiled,
        resonator_levels=profile.resonator.levels,
        level=level,
    )
    patched_compiled = replace(compiled, ir=patched_ir)
    raw = _engine_handle(engine).run(patched_ir)
    result = _decode_result(patched_compiled, raw)
    if result.final_density is None:
        raise ValueError("engine result did not contain a final density matrix")
    density = np.asarray(result.final_density, dtype=complex)
    populations = level_populations(density, profile.resonator.levels)
    return PointResult(
        point=point,
        initial_level=level,
        populations=populations,
        signal=panel_signal(canonical, populations),
        final_density=density,
        densities=result.densities,
        time_points=result.time_points,
        result=result,
    )


@dataclass(frozen=True)
class ResonanceEstimate:
    """Minimum-signal resonance extraction on one frequency row."""

    frequency_ghz: float
    index: int
    min_signal: float
    out_of_window: bool
    ambiguous: bool
    tied_indices: tuple[int, ...]


def _signal_values(signals: Iterable[float], label: str) -> list[float]:
    values = [_finite_float(value, label) for value in signals]
    if not values:
        raise ValueError(f"{label} must not be empty")
    return values


def _strictly_increasing(values: Sequence[float], label: str) -> list[float]:
    parsed = [_finite_float(value, label) for value in values]
    if not parsed:
        raise ValueError(f"{label} must not be empty")
    for index in range(1, len(parsed)):
        if parsed[index] <= parsed[index - 1]:
            raise ValueError(
                f"{label} must be strictly increasing "
                f"({parsed[index]} at index {index} follows {parsed[index - 1]})"
            )
    return parsed


def find_resonance(
    frequencies_ghz: Sequence[float],
    signals: Sequence[float],
    *,
    tie_tol: float = 1e-12,
) -> ResonanceEstimate:
    """Find the minimum signal with deterministic tie-break and edge flag."""
    frequencies = _strictly_increasing(frequencies_ghz, "frequencies_ghz")
    values = _signal_values(signals, "signals")
    if len(frequencies) != len(values):
        raise ValueError(
            f"frequencies_ghz and signals must have the same length "
            f"(got {len(frequencies)} and {len(values)})"
        )
    tolerance = _nonnegative_float(tie_tol, "tie_tol")
    minimum = min(values)
    tied = tuple(
        index for index, value in enumerate(values) if abs(value - minimum) <= tolerance
    )
    index = tied[0]
    return ResonanceEstimate(
        frequency_ghz=frequencies[index],
        index=index,
        min_signal=minimum,
        out_of_window=len(values) == 1 or index == 0 or index == len(values) - 1,
        ambiguous=len(tied) > 1,
        tied_indices=tied,
    )


def extract_resonances(
    frequencies_ghz: Sequence[float],
    amplitudes_phi0: Sequence[float],
    signals: Any,
    *,
    tie_tol: float = 1e-12,
) -> tuple[ResonanceEstimate, ...]:
    """Extract one resonance per amplitude from a (amplitudes, frequencies) map."""
    frequencies = _strictly_increasing(frequencies_ghz, "frequencies_ghz")
    amplitudes = [_positive_float(value, "amplitudes_phi0") for value in amplitudes_phi0]
    if not amplitudes:
        raise ValueError("amplitudes_phi0 must not be empty")
    matrix = np.asarray(signals, dtype=float)
    expected = (len(amplitudes), len(frequencies))
    if matrix.shape != expected:
        raise ValueError(f"signals must have shape {expected}, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("signals must contain only finite values")
    return tuple(
        find_resonance(frequencies, matrix[row], tie_tol=tie_tol)
        for row in range(len(amplitudes))
    )


@dataclass(frozen=True)
class AcStarkFit:
    """Least-squares fit of omega*(A) = omega0 + c * A^2."""

    omega0_ghz: float
    c_ghz_per_phi0_sq: float
    amplitudes_phi0: tuple[float, ...]
    resonance_frequencies_ghz: tuple[float, ...]
    fitted_frequencies_ghz: tuple[float, ...]
    residuals_ghz: tuple[float, ...]
    rms_residual_ghz: float

    def frequency_at(self, amplitude_phi0: float) -> float:
        amplitude = _positive_float(amplitude_phi0, "amplitude_phi0")
        return self.omega0_ghz + self.c_ghz_per_phi0_sq * amplitude * amplitude


def fit_ac_stark(
    amplitudes_phi0: Sequence[float],
    resonance_frequencies_ghz: Sequence[float],
) -> AcStarkFit:
    """Least-squares quadratic fit through resonance points."""
    amplitudes = tuple(
        _positive_float(value, "amplitudes_phi0") for value in amplitudes_phi0
    )
    frequencies = tuple(
        _finite_float(value, "resonance_frequencies_ghz")
        for value in resonance_frequencies_ghz
    )
    if len(amplitudes) != len(frequencies):
        raise ValueError(
            "amplitudes_phi0 and resonance_frequencies_ghz must have the same length"
        )
    if len(amplitudes) < 2:
        raise ValueError("fit_ac_stark needs at least two resonance points")
    if len(set(amplitudes)) < 2:
        raise ValueError("fit_ac_stark needs at least two distinct amplitudes")
    amplitude_array = np.asarray(amplitudes, dtype=float)
    frequency_array = np.asarray(frequencies, dtype=float)
    design = np.column_stack(
        (np.ones_like(amplitude_array), amplitude_array * amplitude_array)
    )
    coefficients, _residuals, _rank, _singular_values = np.linalg.lstsq(
        design, frequency_array, rcond=None
    )
    omega0 = float(coefficients[0])
    coefficient = float(coefficients[1])
    fitted = omega0 + coefficient * amplitude_array * amplitude_array
    residuals = frequency_array - fitted
    rms = float(np.sqrt(np.mean(residuals * residuals)))
    return AcStarkFit(
        omega0_ghz=omega0,
        c_ghz_per_phi0_sq=coefficient,
        amplitudes_phi0=amplitudes,
        resonance_frequencies_ghz=frequencies,
        fitted_frequencies_ghz=tuple(float(value) for value in fitted),
        residuals_ghz=tuple(float(value) for value in residuals),
        rms_residual_ghz=rms,
    )


def fine_sweep_points(
    profile: Fig2Profile,
    panel: str,
    fit: AcStarkFit,
) -> tuple[SweepPoint, ...]:
    """Fine 1D amplitude sweep following the fitted resonance curve."""
    canonical = normalise_panel(panel)
    panel_profile = profile.panel_for(canonical)
    points = []
    for amplitude in panel_profile.fine_amplitudes_phi0.values():
        frequency = fit.frequency_at(amplitude)
        if frequency <= 0.0:
            raise ValueError(
                f"fitted resonance frequency at amplitude {amplitude} phi0 "
                f"is not positive (got {frequency} GHz)"
            )
        points.append(
            make_sweep_point(
                profile,
                canonical,
                frequency_ghz=frequency,
                modulation_amplitude_phi0=amplitude,
            )
        )
    return tuple(points)
