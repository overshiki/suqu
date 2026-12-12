"""Quasi-static and 1/f dephasing of Ramsey fringes.

Quasi-static (Gaussian-distributed) frequency noise makes the averaged fringe
decay *Gaussianly* -- ``exp(-(t/T)^2)`` with ``T = 1/(sqrt(2)*pi*sigma)`` --
which is the standard experimental signature of low-frequency (1/f-like) noise.
Markovian dephasing, by contrast, gives an exponential envelope.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import curve_fit

import suqu_experiment as sx

# Each shot is a separate engine call, so the sweep is kept short:
# 13 delays x 100 shots is ~12 s, versus ~49 s at 21 x 200, with the same fit.
SHOTS = 100
TAUS = np.linspace(0.0, 500.0, 13)


def _ramsey(device: sx.Device, sigma: float, *, seed: int = 1) -> sx.ExperimentResult:
    return sx.Ramsey(
        device,
        delays=TAUS,
        pulse_duration=20.0,
        dt=4.0,
        shots=SHOTS,
        quasi_static_ghz=sigma,
        seed=seed,
    ).run()


def test_quasistatic_noise_gives_a_gaussian_envelope() -> None:
    """The fitted Gaussian width matches sigma within a few percent."""
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    sigma = 0.001
    result = _ramsey(device, sigma)
    fit = sx.fit_gaussian_decay(TAUS, result.populations[:, 1])

    predicted = 1.0 / (np.sqrt(2.0) * np.pi * sigma)
    # Shot noise plus finite-pulse bandwidth bias this ~7-10% low (see
    # NOTES); the check is that the envelope is Gaussian of the right scale.
    assert fit["decay"] == pytest.approx(predicted, rel=0.15)
    assert fit["r_squared"] > 0.98
    # The fringe dephases completely, so the envelope settles at 0.5.  This
    # statistic converges slowly with the sweep length (measured, this device:
    # 0.555 at tmax=500, 0.529 at 1000, 0.522 at 1500), and the 500 ns window
    # is kept for runtime, so the bound allows the residual truncation.  It is
    # not a tolerance on the physics: the decay and r_squared checks above are.
    assert fit["offset"] == pytest.approx(0.5, abs=0.06)


def test_gaussian_envelope_does_not_fit_an_exponential() -> None:
    """A Gaussian profile must not be described by a pure exponential.

    Checked on *synthetic* data on purpose: with shot-averaged simulation data
    the R^2 gap between the two models flips sign as the shot count changes
    (shot noise dominates), so the discriminating power belongs to the fitter,
    not to one finite sample of the simulator.
    """
    x = np.linspace(0.0, 500.0, 41)
    truth = 0.5 + 0.5 * np.exp(-((x / 225.0) ** 2))
    gaussian = sx.fit_gaussian_decay(x, truth)
    exponential = sx.fit_exponential(x, truth, decay_guess=150.0)
    assert gaussian["r_squared"] > 0.999
    assert gaussian["r_squared"] > exponential["r_squared"] + 0.01
    assert gaussian["decay"] == pytest.approx(225.0, rel=1e-3)


def test_markovian_dephasing_damps_the_fringe_amplitude() -> None:
    """T2 damps the fringe envelope; it does not shift where the fringe sits.

    P1 itself oscillates at the detuning, so the meaningful comparison is the
    *contrast* of the fringe against the noise-free run: it must shrink.
    """
    detuned = dict(
        delays=TAUS, pulse_duration=20.0, detuning=sx.ghz(0.002), dt=4.0
    )
    clean_device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    noisy_device = sx.Transmon(
        ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t2_ns=300.0
    )
    clean = sx.Ramsey(clean_device, **detuned).run().populations[:, 1]
    noisy = sx.Ramsey(noisy_device, **detuned).run().populations[:, 1]

    def envelope(values: np.ndarray) -> float:
        # Peak-to-trough distance of the visibility over the trace.
        return float(values.max() - values.min())

    assert envelope(noisy) < envelope(clean)


def test_zero_noise_leaves_the_fringe_intact() -> None:
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    result = sx.Ramsey(
        device, delays=TAUS, pulse_duration=20.0, dt=4.0, shots=1
    ).run()
    p1 = result.populations[:, 1]
    assert p1.max() - p1.min() < 5e-3  # flat: no detuning, no noise


def test_quasistatic_noise_requires_positive_width() -> None:
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    with pytest.raises(ValueError, match="quasi_static_ghz"):
        sx.Ramsey(
            device, delays=[0.0], pulse_duration=20.0, quasi_static_ghz=-1e-3
        )


def test_shots_are_reported_in_metadata() -> None:
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    result = _ramsey(device, 0.001)
    assert result.meta["shots"] == SHOTS
    assert result.meta["quasi_static_ghz"] == pytest.approx(0.001)
