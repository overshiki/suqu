"""T1 relaxation: the Lindblad decay measured through the experiment layer."""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx


def test_t1_decay_matches_the_configured_relaxation_time(relaxing_transmon: sx.Transmon) -> None:
    taus = np.linspace(0.0, 4000.0, 41)
    result = sx.T1(relaxing_transmon, delays=taus, dt=4.0).run()
    for tau in (0.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0):
        index = int(np.argmin(np.abs(taus - tau)))
        expected = np.exp(-tau / relaxing_transmon.t1_ns)
        assert result.populations[index, 1] == pytest.approx(expected, abs=2e-5)


def test_fit_exponential_recovers_t1_from_an_engine_run(relaxing_transmon: sx.Transmon) -> None:
    taus = np.linspace(0.0, 4000.0, 41)
    result = sx.T1(relaxing_transmon, delays=taus, dt=4.0).run()
    fit = sx.fit_exponential(
        taus, result.populations[:, 1], decay_guess=relaxing_transmon.t1_ns
    )
    assert fit["decay"] == pytest.approx(relaxing_transmon.t1_ns, rel=1e-3)
    assert fit["r_squared"] > 0.999
    # All population must return to the ground state, not a lower plateau.
    assert fit["offset"] == pytest.approx(0.0, abs=1e-4)


def test_t1_requires_a_relaxing_device() -> None:
    ideal = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    with pytest.raises(ValueError, match="t1_ns"):
        sx.T1(ideal, delays=[0.0, 100.0])


def test_t1_rejects_negative_delays(relaxing_transmon: sx.Transmon) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        sx.T1(relaxing_transmon, delays=[0.0, -5.0])


def test_t1_doubles_as_population_leaves_the_ground_state(relaxing_transmon: sx.Transmon) -> None:
    """Total population stays normalised while |1> decays into |0>."""
    result = sx.T1(relaxing_transmon, delays=np.linspace(0.0, 2000.0, 9)).run()
    np.testing.assert_allclose(result.populations.sum(axis=1), 1.0, atol=1e-9)
    assert result.populations[0, 1] > 0.99
    assert result.populations[-1, 1] < 0.2
    assert result.populations[-1, 0] > 0.8
