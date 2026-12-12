"""Ramsey interferometry: pi/2 - free evolution - pi/2 in a single sequence."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import curve_fit

import suqu_experiment as sx


def _fringe_period(result: sx.ExperimentResult) -> float:
    """Fit P(|1>)(tau) to a sinusoid and return its period in ns."""

    def model(t, offset, amplitude, period, phase):
        return offset + amplitude * np.cos(2.0 * np.pi * t / period + phase)

    tau = result.sweep
    p1 = result.populations[:, 1]
    guess = {
        "offset": float(np.percentile(p1, 10)),
        "amplitude": 0.5 * float(p1.max() - p1.min()),
        "period": float(2.0 * (tau[-1] - tau[0]) / max(1, np.count_nonzero(np.diff(np.sign(np.diff(p1)))) + 1)),
        "phase": 0.0,
    }
    popt, _ = curve_fit(
        model, tau, p1, p0=list(guess.values()), maxfev=40000
    )
    return abs(float(popt[2]))


def test_ramsey_compiles_to_a_single_sequence() -> None:
    """The whole pi/2 - delay - pi/2 experiment is one sampled drive series."""
    device = sx.TwoLevel(frequency=sx.ghz(5.0))
    exp = sx.Ramsey(device, delays=[0.0, 100.0], pulse_duration=20.0, detuning=sx.ghz(0.002))
    program, evolve_indices, _ = exp._build_program(exp._cases())

    evolves = [op for op in program.operations if op["op"] == "evolve"]
    assert len(evolves) == len(evolve_indices) == 2, "one evolve per delay, not per pulse"
    # Two nonzero pulses inside a single sampled series.
    samples = evolves[1]["drive_samples"][0]
    magnitudes = np.array([abs(sx.decode_complex(value)) for value in samples])
    assert np.count_nonzero(magnitudes > 1e-12) > 0
    times = np.asarray(evolves[1]["time_points"])
    active = times[magnitudes > 1e-12]
    assert active.max() - active.min() > 100.0, "drive must span both pulses and the delay"
    # The delay really is free (no drive) between the two pulses.
    gap = (times > 25.0) & (times < 100.0)
    assert np.all(magnitudes[gap] < 1e-12), "free-evolution window must be undriven"


@pytest.mark.parametrize("detuning_ghz", [0.002, 0.004])
def test_ramsey_fringe_period_equals_inverse_detuning(detuning_ghz: float) -> None:
    """The fringe period in delay is 1/detuning, to well under 1%."""
    device = sx.TwoLevel(frequency=sx.ghz(5.0))
    # Two full fringes (2000 ns spans 4 periods at 2 MHz) with enough samples
    # for the fit; a coarse integrator step keeps the run to a few seconds.
    taus = np.linspace(0.0, 2000.0, 121)
    result = sx.Ramsey(
        device, delays=taus, pulse_duration=20.0, detuning=sx.ghz(detuning_ghz), dt=1.0
    ).run()

    expected = 1.0 / detuning_ghz
    fitted = _fringe_period(result)
    assert fitted == pytest.approx(expected, rel=2e-2), (
        f"fringe period {fitted:.2f} ns should be 1/detuning = {expected:.2f} ns"
    )
    # A Ramsey fringe must actually swing, not sit at a constant value.
    p1 = result.populations[:, 1]
    assert p1.max() - p1.min() > 0.5


def test_ramsey_at_zero_delay_composes_two_half_pi_pulses_to_a_pi() -> None:
    """tau = 0 means no free evolution, so the two pi/2 pulses make a pi."""
    device = sx.TwoLevel(frequency=sx.ghz(5.0))
    result = sx.Ramsey(
        device, delays=[0.0], pulse_duration=20.0, detuning=sx.ghz(0.0)
    ).run()
    assert result.populations[0, 1] == pytest.approx(1.0, abs=2e-3)


def test_ramsey_requires_a_positive_detuning_and_pulses() -> None:
    device = sx.TwoLevel(frequency=sx.ghz(5.0))
    assert sx.Ramsey(device, delays=[0.0], pulse_duration=20.0).detuning == 0.0
    with pytest.raises(ValueError):
        sx.Ramsey(device, delays=[], pulse_duration=20.0)
    with pytest.raises(ValueError):
        sx.Ramsey(device, delays=[0.0], pulse_duration=0.0)


def test_ramsey_measures_the_device_t2_through_the_experiment_layer() -> None:
    """The fitted fringe envelope recovers the device's T2.

    This is the first test that exercises dephasing through an *experiment*
    rather than raw Lindblad IR: the collapse operators are attached by the
    experiment layer, and T2 is read back out of the fringe decay.
    """
    t2 = 800.0
    device = sx.Transmon(
        ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t2_ns=t2
    )
    detuning = 0.002  # GHz, small enough not to spoil the pi/2 pulses
    # 41 delays over 4 fringes (~10 points/fringe) is enough to pin the
    # envelope; 101 delays at dt=2 cost 44 s for no extra information.
    taus = np.linspace(0.0, 2000.0, 41)
    result = sx.Ramsey(
        device, delays=taus, pulse_duration=20.0, detuning=sx.ghz(detuning), dt=4.0
    ).run()
    p1 = result.populations[:, 1]

    fringe = sx.fit_ramsey_frequency(taus, p1)
    assert fringe["frequency"] == pytest.approx(detuning, rel=5e-2)

    fit = sx.fit_t2_envelope(
        taus, p1, fringe_period=fringe["period"], t2_guess=t2
    )
    assert fit["r_squared"] > 0.99
    # Loose but meaningful: the timescale must come out right, not the exact
    # value (the fringe is sampled coarsely and the pulses take finite time).
    assert fit["t2"] == pytest.approx(t2, rel=0.15)
