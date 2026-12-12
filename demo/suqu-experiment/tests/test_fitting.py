"""Fitting helpers validated on synthetic data with known parameters.

These tests do not touch the engine: the fitter is exercised against analytic
curves so a failure points at the fitter rather than at the simulator.
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx


def test_fit_rabi_period_recovers_a_known_period() -> None:
    period, offset, amplitude, phase = 0.0628, 0.5, 0.5, 0.0
    x = np.linspace(0.0, 0.30, 60)
    y = offset + amplitude * np.sin(2.0 * np.pi * x / period + phase)

    fit = sx.fit_rabi_period(x, y)

    assert fit["quantity"] == "rabi_period"
    # curve_fit solves to ~1e-9 relative on noise-free data; that is the
    # numerical limit, not a property of the model.
    assert fit["period"] == pytest.approx(period, rel=1e-7)
    assert fit["frequency"] == pytest.approx(1.0 / period, rel=1e-7)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-12)


def test_fit_rabi_period_tolerates_noise() -> None:
    period = 0.08
    x = np.linspace(0.0, 0.4, 80)
    rng = np.random.default_rng(0)
    y = 0.5 - 0.5 * np.cos(2.0 * np.pi * x / period) + rng.normal(0, 0.01, x.size)

    fit = sx.fit_rabi_period(x, y)

    assert fit["period"] == pytest.approx(period, rel=5e-3)
    assert fit["r_squared"] > 0.99


def test_fit_ramsey_frequency_recovers_the_detuning() -> None:
    detuning, period = 0.002, 500.0
    x = np.linspace(0.0, 2000.0, 121)
    # Two pi/2 pulses: P(|1>) = cos^2(pi * detuning * tau)
    y = np.cos(np.pi * detuning * x) ** 2

    fit = sx.fit_ramsey_frequency(x, y)

    assert fit["quantity"] == "ramsey_frequency"
    assert fit["frequency"] == pytest.approx(detuning, rel=1e-7)
    assert fit["detuning"] == pytest.approx(detuning, rel=1e-7)
    assert fit["period"] == pytest.approx(1.0 / detuning, rel=1e-7)


def test_fit_ramsey_frequency_uses_the_guess() -> None:
    detuning = 0.004
    x = np.linspace(0.0, 1000.0, 101)
    y = np.cos(np.pi * detuning * x) ** 2

    fit = sx.fit_ramsey_frequency(x, y, detuning_guess=0.0035)

    assert fit["frequency"] == pytest.approx(detuning, rel=1e-6)


def test_fit_t2_envelope_recovers_t2_and_period() -> None:
    t2, period = 800.0, 200.0
    x = np.linspace(0.0, 3000.0, 200)
    y = 0.5 + 0.5 * np.exp(-x / t2) * np.cos(2.0 * np.pi * x / period)

    fit = sx.fit_t2_envelope(x, y, fringe_period=period, t2_guess=t2)

    assert fit["quantity"] == "t2_envelope"
    assert fit["t2"] == pytest.approx(t2, rel=1e-6)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-10)


def test_fit_t2_envelope_is_robust_to_the_guess() -> None:
    t2, period = 500.0, 150.0
    x = np.linspace(0.0, 2500.0, 250)
    rng = np.random.default_rng(1)
    y = 0.5 + 0.5 * np.exp(-x / t2) * np.cos(2.0 * np.pi * x / period)
    y = y + rng.normal(0, 0.005, x.size)

    fit = sx.fit_t2_envelope(x, y, fringe_period=period)

    assert fit["t2"] == pytest.approx(t2, rel=0.05)


def test_fit_t2_envelope_needs_enough_points() -> None:
    with pytest.raises(ValueError):
        sx.fit_t2_envelope(np.linspace(0, 5, 4), np.ones(4), fringe_period=1.0)


def test_fit_t2_envelope_rejects_zero_period() -> None:
    x = np.linspace(0.0, 10.0, 20)
    with pytest.raises(ValueError):
        sx.fit_t2_envelope(x, np.ones(20), fringe_period=0.0)


def test_fit_sinusoid_rejects_tiny_input() -> None:
    with pytest.raises(ValueError):
        sx.fit_sinusoid(np.arange(3.0), np.zeros(3))
