"""Unit tests for the units layer: the convention that everything else assumes."""

from __future__ import annotations

import math

import pytest

import suqu_experiment as sx
from suqu_experiment.units import Frequency, Time, to_2pi_ghz, to_ns


def test_two_pi_constant_matches_stdlib() -> None:
    assert sx.TWO_PI == pytest.approx(2.0 * math.pi, rel=0, abs=0)


def test_frequency_round_trip() -> None:
    f = sx.ghz(5.0)
    assert f.ghz == pytest.approx(5.0)
    assert f.mhz == pytest.approx(5e3)
    assert f.hz == pytest.approx(5e9)
    # 2*pi*GHz is the IR's native angular unit.
    assert f.value_2pi_ghz == pytest.approx(2.0 * math.pi * 5.0)


def test_frequency_constructors_agree() -> None:
    assert sx.ghz(5.0).value_2pi_ghz == pytest.approx(Frequency(value_2pi_ghz=2 * math.pi * 5.0).value_2pi_ghz)


def test_frequency_rejects_two_conventions() -> None:
    with pytest.raises(TypeError):
        Frequency(value_2pi_ghz=1.0, hz=1.0)  # type: ignore[call-arg]


def test_time_round_trip() -> None:
    t = sx.ns(20.0)
    assert t.ns == pytest.approx(20.0)
    assert t.seconds == pytest.approx(20e-9)
    assert Time.from_us(0.02).ns == pytest.approx(20.0)


def test_coercers_default_to_ir_units() -> None:
    """Bare floats must be read as 2*pi*GHz and ns, the IR's native units."""
    assert to_ns(20.0) == pytest.approx(20.0)
    assert to_ns(sx.ns(20.0)) == pytest.approx(20.0)
    assert to_2pi_ghz(1.0) == pytest.approx(1.0)
    assert to_2pi_ghz(sx.ghz(1.0)) == pytest.approx(2.0 * math.pi)
