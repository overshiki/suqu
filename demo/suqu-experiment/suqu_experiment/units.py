# Canonical units for suqu-experiment.
#
# The Suqu compiler emits Hamiltonians in units of 2*pi*GHz and the engine
# integrates ``d|psi>/dt = -i H |psi>`` where ``H`` is measured in that unit.
# Consistency therefore requires **time in nanoseconds**: the phase
# ``H * t`` is then ``2*pi * (GHz) * (ns)``, which is dimensionless because
# ``1e9 Hz * 1e-9 s = 1``.
#
# Getting this pairing wrong is silent -- the simulation still runs, it just
# produces a nearly static state.  Every quantity crossing the IR boundary
# must therefore be expressed with the helpers in this module, never with
# bare floats.
"""Unit handling for suqu-experiment.

Canonical internal system
-------------------------
* frequency / energy: **2*pi*GHz** (angular frequency in gigahertz)
* time: **nanoseconds**

These two are consistent with Suqu's IR contract.  Convert at the edges
(user input, plotting, fitting) and keep the interior unit-typed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TWO_PI = 2.0 * math.pi


class UnitMismatch(TypeError):
    """Raised when a value carries the wrong physical dimension.

    Subclasses :class:`TypeError` so a caller can catch either the specific
    error or the generic one.  This is the mechanism that makes the
    ``2*pi*GHz`` / ``ns`` convention enforceable rather than merely documented.
    """


__all__ = [
    "TWO_PI",
    "Frequency",
    "Time",
    "UnitMismatch",
    "check_seconds_used_by_mistake",
    "require_2pi_ghz",
    "require_ns",
    "ns_per_period",
    "ghz",
    "mhz",
    "hz",
    "ns",
    "to_ns",
    "to_2pi_ghz",
    "us",
    "s",
    "angular_ghz_to_hz",
    "period_ns",
]


@dataclass(frozen=True)
class Frequency:
    """A frequency stored as an angular frequency in GHz (2*pi*GHz)."""

    value_2pi_ghz: float

    # -- constructors -----------------------------------------------------
    @classmethod
    def from_ghz(cls, value: float) -> "Frequency":
        """Ordinary (cyclic) frequency in GHz -> angular GHz."""
        return cls(TWO_PI * value)

    @classmethod
    def from_mhz(cls, value: float) -> "Frequency":
        """Cyclic frequency in MHz -> angular GHz."""
        return cls(TWO_PI * value * 1e-3)

    @classmethod
    def from_hz(cls, value: float) -> "Frequency":
        """Cyclic frequency in Hz -> angular GHz."""
        return cls(TWO_PI * value * 1e-9)

    @classmethod
    def from_angular_ghz(cls, value: float) -> "Frequency":
        """Already in 2*pi*GHz (the internal representation)."""
        return cls(value)

    # -- conversions back to human units ----------------------------------
    @property
    def ghz(self) -> float:
        """Cyclic frequency in GHz."""
        return self.value_2pi_ghz / TWO_PI

    @property
    def mhz(self) -> float:
        """Cyclic frequency in MHz."""
        return self.ghz * 1e3

    @property
    def hz(self) -> float:
        """Cyclic frequency in Hz."""
        return self.ghz * 1e9

    def __mul__(self, factor: float) -> "Frequency":
        """Scale an angular frequency by a dimensionless factor."""
        return Frequency(self.value_2pi_ghz * factor)

    def __add__(self, other: "Frequency") -> "Frequency":
        """Add two frequencies (used for detuning offsets)."""
        return Frequency(self.value_2pi_ghz + other.value_2pi_ghz)

    def __str__(self) -> str:  # pragma: no cover - display helper
        """Human-readable cyclic GHz representation."""
        return f"{self.ghz:g} GHz"


@dataclass(frozen=True)
class Time:
    """A time stored in nanoseconds."""

    ns: float

    @classmethod
    def from_ns(cls, value: float) -> "Time":
        """Build a time from nanoseconds."""
        return cls(float(value))

    @classmethod
    def from_us(cls, value: float) -> "Time":
        """Build a time from microseconds."""
        return cls(float(value) * 1e3)

    @classmethod
    def from_s(cls, value: float) -> "Time":
        """Build a time from seconds."""
        return cls(float(value) * 1e9)

    @property
    def us(self) -> float:
        """Duration in microseconds."""
        return self.ns * 1e-3

    @property
    def seconds(self) -> float:
        """Duration in seconds."""
        return self.ns * 1e-9

    def __str__(self) -> str:  # pragma: no cover - display helper
        """Human-readable nanosecond representation."""
        return f"{self.ns:g} ns"


def ghz(value: float) -> Frequency:
    """Construct a cyclic frequency from GHz."""
    return Frequency.from_ghz(value)


def mhz(value: float) -> Frequency:
    """Construct a cyclic frequency from MHz."""
    return Frequency.from_mhz(value)


def hz(value: float) -> Frequency:
    """Construct a cyclic frequency from Hz."""
    return Frequency.from_hz(value)


def ns(value: float) -> Time:
    """Construct a duration from nanoseconds."""
    return Time.from_ns(value)


def to_ns(value: "float | Time") -> float:
    """Coerce a duration to nanoseconds (floats are taken as ns).

    Raises :class:`UnitMismatch` when a :class:`Frequency` is supplied: that is
    the exact mistake this module exists to catch, because a frequency is not a
    duration and the failure is otherwise silent.
    """
    if isinstance(value, Time):
        return value.ns
    if isinstance(value, Frequency):
        raise UnitMismatch(
            f"expected a duration, got Frequency({value.ghz:g} GHz); "
            "wrap durations with units.ns()/us()/s()"
        )
    return require_plausible_ns(float(value))


def to_2pi_ghz(value: "float | Frequency") -> float:
    """Coerce an angular frequency to 2*pi*GHz (floats are taken as 2*pi*GHz).

    Raises :class:`UnitMismatch` when a :class:`Time` is supplied.
    """
    if isinstance(value, Frequency):
        return value.value_2pi_ghz
    if isinstance(value, Time):
        raise UnitMismatch(
            f"expected a frequency, got Time({value.ns:g} ns); "
            "wrap frequencies with units.ghz()/mhz()/hz()"
        )
    return float(value)


def ns_per_period(frequency: "float | Frequency") -> float:
    """Duration of one cycle, in ns, given a cyclic frequency.

    ``f_ghz * T_ns = 1`` with ``f_ghz`` in ordinary (cyclic) GHz, so
    ``T_ns = 1 / f_ghz``.  Remember ``period_ns`` returns the same number for a
    :class:`Frequency`.
    """
    f_ghz = to_2pi_ghz(frequency) / TWO_PI
    if f_ghz <= 0.0:
        raise ValueError("ns_per_period requires a positive frequency")
    return 1.0 / f_ghz


def require_ns(value: "float | Time", *, whats: str) -> float:
    """Like :func:`to_ns` but with a message naming the offending field."""
    try:
        return to_ns(value)
    except UnitMismatch as exc:  # re-raise with context
        raise UnitMismatch(f"{whats}: {exc}") from exc


def require_2pi_ghz(value: "float | Frequency", *, whats: str) -> float:
    """Like :func:`to_2pi_ghz` but with a message naming the offending field."""
    try:
        return to_2pi_ghz(value)
    except UnitMismatch as exc:  # re-raise with context
        raise UnitMismatch(f"{whats}: {exc}") from exc


def require_plausible_ns(value: float, *, whats: str = "duration") -> float:
    """Reject a bare float that is certainly *seconds* handed to a ns API.

    A driven transmon pulse or delay is always at least a picosecond, so a bare
    float below ``1e-3`` ns (a femtosecond) means the caller forgot to convert
    seconds.  Real nanosecond values, including sub-ns ones, pass through.
    """
    if not math.isfinite(value):
        raise UnitMismatch(f"{whats}: expected a finite duration, got {value!r}")
    if value < 0.0:
        raise UnitMismatch(f"{whats}: duration must be non-negative, got {value!r} ns")
    if 0.0 < value < 1e-3:
        raise UnitMismatch(
            f"{whats}: {value!r} is far too small to be a duration in ns "
            "(did you pass seconds? use units.s(...) or units.ns(...))"
        )
    return value


def check_seconds_used_by_mistake(value: float, *, duration_ns: float) -> None:
    """Guard against passing **seconds** where **nanoseconds** are required.

    Suqu pairs ``2*pi*GHz`` with ``ns``.  Code that computes ``duration =
    seconds`` and forgets the ``1e9`` factor is off by nine orders of magnitude
    and the simulation simply looks frozen.  A duration whose magnitude is
    plausible seconds (``< 1e-3``) but tiny next to a nanosecond-scale pulse is
    almost certainly seconds; this raises instead of running.
    """
    if 0.0 < value < 1e-3 and duration_ns > 1.0:
        raise UnitMismatch(
            f"{value:g} looks like seconds, not nanoseconds "
            f"(a {duration_ns:g} ns pulse was expected); use units.s()/us()"
        )


def us(value: float) -> Time:
    """Construct a duration from microseconds."""
    return Time.from_us(value)


def s(value: float) -> Time:
    """Construct a duration from seconds."""
    return Time.from_s(value)


def angular_ghz_to_hz(value_2pi_ghz: float) -> float:
    """2*pi*GHz -> Hz (cyclic).  Used when a library wants cycles/second."""
    return value_2pi_ghz / TWO_PI * 1e9


def period_ns(frequency: Frequency) -> float:
    """Period of a cyclic oscillation, in ns.

    ``f [GHz] * T [ns] = 1e9 Hz * T ns = 1e-9 s * T ns``; solving
    ``f_ghz * T_ns = 1`` gives ``T = 1 / f_ghz``.
    """
    if frequency.ghz <= 0.0:
        raise ValueError("period_ns requires a positive frequency")
    return 1.0 / frequency.ghz


def check_consistent(frequency: Frequency, time: Time, *, label: str = "") -> float:
    """Return the dimensionless phase ``H * t`` for a detuning, as a sanity check.

    This exists to make unit mistakes loud: if someone passes seconds into a
    nanosecond slot the returned phase is 1e-9 off and can be asserted against.
    """
    return frequency.value_2pi_ghz * time.ns
