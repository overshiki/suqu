"""Unit-convention tests.

Suqu's IR pairs angular frequency in ``2*pi*GHz`` with time in ``ns``.  These
tests pin *both* conventions that the demo interacts with and prove that mixing
them fails loudly instead of silently producing a frozen simulation.
"""

from __future__ import annotations

import math

import pytest

import suqu_experiment as sx


# --------------------------------------------------------------------------
# 1. Both conventions are pinned numerically.
# --------------------------------------------------------------------------
def test_angular_and_cyclic_agree_through_two_pi() -> None:
    """2*pi*GHz and GHz differ by exactly 2*pi, in both directions."""
    angular = sx.ghz(5.0).value_2pi_ghz
    assert angular == pytest.approx(2.0 * math.pi * 5.0)
    assert sx.angular_ghz_to_hz(angular) == pytest.approx(5e9)
    assert sx.ghz(5.0).ghz == pytest.approx(5.0)


def test_period_complements_frequency_in_ns() -> None:
    """``f [GHz] * T [ns] == 1`` is the relation the IR relies on."""
    for f_ghz in (1.0, 4.762644, 6.5):
        period = sx.ns_per_period(sx.ghz(f_ghz))
        assert f_ghz * period == pytest.approx(1.0, rel=1e-12)
        # period_ns takes a Frequency and must agree with ns_per_period.
        assert sx.period_ns(sx.ghz(f_ghz)) == pytest.approx(period, rel=1e-12)


def test_phase_through_ir_convention_is_dimensionless_and_correct() -> None:
    """A 1 GHz detuning over 1 ns is 2*pi of phase (one full cycle)."""
    phase = sx.ghz(1.0).value_2pi_ghz * sx.ns(1.0).ns
    assert phase == pytest.approx(2.0 * math.pi, rel=1e-12)
    # ... and half the duration is half the phase.
    assert sx.check_consistent(sx.ghz(1.0), sx.ns(0.5)) == pytest.approx(math.pi)


def test_time_constructors_round_trip() -> None:
    assert sx.ns(20.0).ns == pytest.approx(20.0)
    assert sx.us(1.0).ns == pytest.approx(1000.0)
    assert sx.s(1.0).ns == pytest.approx(1e9)
    assert sx.Time.from_ns(500.0).us == pytest.approx(0.5)
    assert sx.Time.from_ns(500.0).seconds == pytest.approx(5e-7)


def test_frequency_constructors_round_trip() -> None:
    assert sx.mhz(500.0).ghz == pytest.approx(0.5)
    assert sx.hz(5e9).ghz == pytest.approx(5.0)
    assert sx.ghz(0.5).mhz == pytest.approx(500.0)
    assert sx.ghz(5.0).hz == pytest.approx(5e9)


# --------------------------------------------------------------------------
# 2. Mixed use is rejected, not silently accepted.
# --------------------------------------------------------------------------
def test_duration_slot_rejects_a_frequency() -> None:
    with pytest.raises(sx.UnitMismatch) as info:
        sx.to_ns(sx.ghz(5.0))
    assert "expected a duration" in str(info.value)
    assert "Frequency" in str(info.value)


def test_frequency_slot_rejects_a_time() -> None:
    with pytest.raises(sx.UnitMismatch) as info:
        sx.to_2pi_ghz(sx.ns(20.0))
    assert "expected a frequency" in str(info.value)
    assert "Time" in str(info.value)


def test_unit_mismatch_is_a_type_error() -> None:
    """Catching ``TypeError`` must also work, so callers get one obvious base."""
    with pytest.raises(TypeError):
        sx.to_ns(sx.ghz(5.0))


def test_require_helpers_name_the_offending_field() -> None:
    with pytest.raises(sx.UnitMismatch) as info:
        sx.require_ns(sx.ghz(5.0), whats="duration")
    assert str(info.value).startswith("duration:")

    with pytest.raises(sx.UnitMismatch) as info:
        sx.require_2pi_ghz(sx.ns(1.0), whats="ec")
    assert str(info.value).startswith("ec:")


def test_bare_float_is_still_accepted_as_the_documented_unadorned_unit() -> None:
    """Raw floats keep the documented meaning, so numpy arrays keep working."""
    assert sx.to_ns(20.0) == pytest.approx(20.0)
    assert sx.to_2pi_ghz(2.0) == pytest.approx(2.0)


def test_seconds_mistake_is_caught() -> None:
    """A duration of ``2e-8`` is seconds, not ns, for a 20 ns pulse."""
    with pytest.raises(sx.UnitMismatch):
        sx.check_seconds_used_by_mistake(2e-8, duration_ns=20.0)
    # A genuine nanosecond duration is fine.
    sx.check_seconds_used_by_mistake(20.0, duration_ns=20.0)
    # A long pulse in ns (>1e-3 ns) is fine too.
    sx.check_seconds_used_by_mistake(5e3, duration_ns=5e3)


def test_period_rejects_nonpositive_frequency() -> None:
    with pytest.raises(ValueError):
        sx.ns_per_period(sx.ghz(0.0))
    with pytest.raises(ValueError):
        sx.period_ns(sx.ghz(-1.0))


# --------------------------------------------------------------------------
# 3. The experiments reject mixed units end to end.
# --------------------------------------------------------------------------
def test_rabi_rejects_a_frequency_as_duration(transmon: sx.Transmon) -> None:
    with pytest.raises(sx.UnitMismatch):
        sx.Rabi(transmon, amplitudes=[0.1], duration=sx.ghz(1.0))


def test_rabi_accepts_ns_duration_and_matches_bare_float(transmon: sx.Transmon) -> None:
    """``duration=ns(100)`` and ``duration=100.0`` describe the same run."""
    with_ns = sx.Rabi(transmon, amplitudes=[0.1, 0.2, 0.3, 0.4], duration=sx.ns(100.0)).run()
    with_float = sx.Rabi(transmon, amplitudes=[0.1, 0.2, 0.3, 0.4], duration=100.0).run()
    assert with_ns.populations == pytest.approx(with_float.populations)


# --------------------------------------------------------------------------
# 4. A bare float that is certainly seconds is rejected at the ns boundary.
# --------------------------------------------------------------------------
def test_seconds_scale_float_is_rejected() -> None:
    """duration=2e-8 is 20 ns in seconds; a ns API must not accept it silently."""
    with pytest.raises(sx.UnitMismatch, match="did you pass seconds"):
        sx.require_plausible_ns(2e-8)
    with pytest.raises(sx.UnitMismatch):
        sx.to_ns(2e-8)


def test_rabi_rejects_seconds_scale_duration(transmon: sx.Transmon) -> None:
    with pytest.raises(sx.UnitMismatch, match="did you pass seconds"):
        sx.Rabi(transmon, amplitudes=[0.1], duration=1e-7)


def test_negative_and_nonfinite_durations_are_rejected() -> None:
    with pytest.raises(sx.UnitMismatch):
        sx.require_plausible_ns(-5.0)
    with pytest.raises(sx.UnitMismatch):
        sx.require_plausible_ns(float("nan"))


def test_sub_nanosecond_values_are_still_allowed() -> None:
    """0.5 ns is a legitimate (fast) pulse duration and must pass."""
    assert sx.require_plausible_ns(0.5) == pytest.approx(0.5)
    assert sx.to_ns(0.5) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# 5. Package exports stay consistent (a name in __all__ must be importable).
# --------------------------------------------------------------------------
def test_all_names_are_exported() -> None:
    missing = [name for name in sx.__all__ if not hasattr(sx, name)]
    assert missing == []
