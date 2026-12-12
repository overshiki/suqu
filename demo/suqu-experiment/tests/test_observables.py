"""Open-system observables: Tr(O rho) and its closed-system limit."""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx

Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)


def ket(theta: float) -> np.ndarray:
    return np.array([np.cos(theta / 2.0), np.sin(theta / 2.0)], dtype=complex)


def test_expectation_matches_ket_and_density_forms() -> None:
    """<psi|O|psi> == Tr(O |psi><psi|) for every state and observable."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        for op in (Z, X, rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))):
            from_ket = sx.expectation(op, psi)
            from_rho = sx.expectation(op, np.outer(psi, psi.conj()))
            assert from_ket == pytest.approx(from_rho, abs=1e-12)


def test_expectation_of_z_on_a_pure_state_is_cos_theta() -> None:
    for theta in (0.0, np.pi / 3, np.pi / 2, np.pi):
        psi = ket(theta)
        assert sx.expectation(Z, psi).real == pytest.approx(np.cos(theta), abs=1e-12)


def test_expectation_of_a_mixed_state_is_zero() -> None:
    """The maximally mixed state has <Z> = 0, as a trace against 0.5*I."""
    assert sx.expectation(Z, 0.5 * np.eye(2)).real == pytest.approx(0.0, abs=1e-15)


def test_expectation_rejects_dimension_mismatch() -> None:
    with pytest.raises(sx.MeasurementError):
        sx.expectation(np.eye(3, dtype=complex), ket(0.0))


def test_expectation_accepts_engine_json_kets_and_densities() -> None:
    """Engine output uses {"re","im"} scalars; the helper must decode them."""
    json_ket = [{"re": 1.0, "im": 0.0}, {"re": 0.0, "im": 0.0}]
    assert sx.expectation(Z, json_ket).real == pytest.approx(1.0)
    json_rho = [[{"re": 1.0, "im": 0.0}, {"re": 0.0, "im": 0.0}],
                [{"re": 0.0, "im": 0.0}, {"re": 0.0, "im": 0.0}]]
    assert sx.expectation(Z, json_rho).real == pytest.approx(1.0)


def test_closed_system_run_exposes_a_pure_density_matrix() -> None:
    """Without collapse operators the run returns kets; densities are |psi><psi|."""
    device = sx.TwoLevel(frequency=sx.ghz(5.0))
    result = sx.Rabi(device, amplitudes=[np.pi / 40.0], duration=20.0).run()
    assert result.densities is not None
    rho = result.densities[0]
    assert np.real(np.trace(rho)) == pytest.approx(1.0, abs=1e-10)
    # A pure state: rho^2 == rho
    np.testing.assert_allclose(rho @ rho, rho, atol=1e-10)
    # Excited population 0.5 for a half-pi pulse
    assert np.real(rho[1, 1]) == pytest.approx(0.5, abs=1e-6)


def test_open_system_observable_decays_as_the_population() -> None:
    """Tr(O rho) from a Lindblad run tracks the excited population."""
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=1000.0)
    delays = np.array([0.0, 1000.0, 2000.0])
    result = sx.T1(device, delays=delays, dt=5.0).run()
    assert result.densities is not None
    excited = np.array([np.real(rho[1, 1]) for rho in result.densities])
    np.testing.assert_allclose(excited, np.exp(-delays / 1000.0), atol=2e-3)
    np.testing.assert_allclose(excited, result.populations[:, 1], atol=1e-12)


def test_closed_limit_matches_the_embedded_observable() -> None:
    """With no decay, Tr(O rho) equals the closed-system expectation.

    The 3-level Z operator is embedded so the trace can be taken against the
    device's own density matrix, and the result must match the population
    difference computed directly from that same run.
    """
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    result = sx.Rabi(device, amplitudes=[np.pi / 40.0], duration=20.0).run()
    rho = result.densities[0]

    embedded = np.diag([1.0, -1.0, 0.0]).astype(complex)
    from_trace = sx.expectation(embedded, rho).real
    from_populations = result.populations[0, 0] - result.populations[0, 1]
    assert from_trace == pytest.approx(from_populations, abs=1e-10)

    # Adding a third level's weight must not change the |0>-|1> difference.
    weight2 = np.real(rho[2, 2])
    assert weight2 >= 0.0
    assert from_trace == pytest.approx(
        np.real(rho[0, 0]) - np.real(rho[1, 1]), abs=1e-12
    )
