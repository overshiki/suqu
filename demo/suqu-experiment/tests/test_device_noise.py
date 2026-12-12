"""T1/T2 collapse operators and Z-basis measurement, checked against analytics.

The engine integrates

    d(rho)/dt = -i[H, rho] + sum_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho})

so these tests pin the *conventions* of the collapse operators rather than
trusting that a plausible-looking operator gives a plausible-looking decay.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment.ir import Program, decode_matrix


def _decay_trace(device: sx.Transmon, *, start: int, times: list[float]) -> np.ndarray:
    """Evolve under H=0 from one basis level and return rho_start,start(t)."""
    program = Program()
    zero = program.literal_matrix(np.zeros((device.levels, device.levels)))
    initial = np.zeros(device.levels, dtype=complex)
    initial[start] = 1.0
    program.evolve(
        static_hamiltonian_operand=zero,
        collapse_operators=device.collapse_operators(),
        time_points=times,
        initial_state=initial,
    )
    program.store("rho", program.last_index)
    densities = sx.Engine().run(program).values["rho"]["densities"]
    return np.array(
        [np.real(decode_matrix(rho)[start, start]) for rho in densities]
    )


def test_t1_operator_decays_the_qubit_transition_at_one_over_t1() -> None:
    """L = sqrt(gamma)|0><1| must give rho_11 = exp(-t/T1), not exp(-2t/T1).

    Using the full lowering operator sqrt(gamma)*a gives L^dag L =
    gamma*diag(0,1,2), which decays |1> at 2*gamma. This test would fail.
    """
    t1 = 1000.0
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=t1)
    times = [0.0, 250.0, 500.0, 1000.0]
    measured = _decay_trace(device, start=1, times=times)
    expected = np.exp(-np.array(times) / t1)
    np.testing.assert_allclose(measured, expected, atol=2e-3)


def test_t1_operator_does_not_decay_the_ground_state() -> None:
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=500.0)
    measured = _decay_trace(device, start=0, times=[0.0, 500.0, 1000.0])
    np.testing.assert_allclose(measured, np.ones(3), atol=1e-6)


def test_pure_t2_operator_halves_the_coherence_rate() -> None:
    """L = sqrt(g)*n_hat decays coherence at g/2, so the device must use g=2/T2."""
    t2 = 500.0
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t2_ns=t2)
    program = Program()
    zero = program.literal_matrix(np.zeros((3, 3)))
    plus = np.array([1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    times = [0.0, 200.0, 400.0, 800.0]
    program.evolve(
        static_hamiltonian_operand=zero,
        collapse_operators=device.collapse_operators(),
        time_points=times,
        initial_state=plus,
    )
    program.store("rho", program.last_index)
    densities = sx.Engine().run(program).values["rho"]["densities"]
    coherence = np.array(
        [abs(decode_matrix(rho)[0, 1]) for rho in densities]
    )
    # |+> has rho_01 = 1/2, decaying as exp(-t/T2).
    expected = 0.5 * np.exp(-np.array(times) / t2)
    np.testing.assert_allclose(coherence, expected, atol=2e-3)


def test_combined_t1_and_t2_give_the_requested_t2() -> None:
    """Tphi must be 1/T2 - 1/(2 T1) so the total coherence decay is exp(-t/T2)."""
    t1, t2 = 1000.0, 400.0
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=t1, t2_ns=t2)
    program = Program()
    zero = program.literal_matrix(np.zeros((3, 3)))
    plus = np.array([1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    times = [0.0, 100.0, 200.0, 400.0]
    program.evolve(
        static_hamiltonian_operand=zero,
        collapse_operators=device.collapse_operators(),
        time_points=times,
        initial_state=plus,
    )
    program.store("rho", program.last_index)
    densities = sx.Engine().run(program).values["rho"]["densities"]
    coherence = np.array([abs(decode_matrix(rho)[0, 1]) for rho in densities])
    np.testing.assert_allclose(coherence, 0.5 * np.exp(-np.array(times) / t2), atol=2e-3)


def test_collapse_operators_reject_nonpositive_lifetimes() -> None:
    with pytest.raises(Exception):
        sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=0.0).collapse_operators()
    with pytest.raises(Exception):
        sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t2_ns=-1.0).collapse_operators()


# -- Z-basis measurement ----------------------------------------------------
def test_populations_of_a_superposition() -> None:
    psi = np.array([1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    np.testing.assert_allclose(sx.populations(psi), [0.5, 0.5, 0.0], atol=1e-12)
    assert sx.expectation_z(psi) == pytest.approx(0.0, abs=1e-12)


def test_populations_accept_json_shaped_scalars() -> None:
    """Engine results encode complex numbers as {re, im} objects."""
    ket = [1.0, {"re": 0.0, "im": 1.0}, 0.0]
    np.testing.assert_allclose(sx.populations(ket), [0.5, 0.5, 0.0], atol=1e-12)


def test_trace_populations_uses_the_matrix_diagonal() -> None:
    rho = np.diag([0.7, 0.2, 0.1]).astype(complex)
    np.testing.assert_allclose(sx.trace_populations(rho), [0.7, 0.2, 0.1], atol=1e-12)
    assert sx.expectation_z(rho) == pytest.approx(0.5, abs=1e-12)


def test_measurement_helpers_reject_the_wrong_state_shape() -> None:
    with pytest.raises(sx.MeasurementError):
        sx.populations([[1.0, 0.0], [0.0, 1.0]])  # a matrix, not a ket
    with pytest.raises(sx.MeasurementError):
        sx.trace_populations([1.0, 0.0])  # a ket, not a matrix


def test_zero_norm_state_is_rejected() -> None:
    with pytest.raises(sx.MeasurementError):
        sx.populations(np.zeros(3, dtype=complex))
