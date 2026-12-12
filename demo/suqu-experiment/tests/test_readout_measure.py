"""Tests for IQ sampling (`suqu_experiment.readout.measure`).

These pin the exact sampling rule, including the two consequences that follow
from the data model: per-quadrature (not complex) noise, and ensemble rather
than sampled-outcome backaction.
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment.readout as R
from suqu_experiment.readout import (
    ReadoutError,
    ReadoutModel,
    confused_probabilities,
    measure,
    measure_record,
    post_measurement_density,
)

CENTRES = [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]


def _model(widths=(0.1, 0.1, 0.1), confusion=None) -> ReadoutModel:
    return ReadoutModel(CENTRES, list(widths), np.eye(3) if confusion is None else confusion)


def test_returned_iq_has_one_complex_value_per_shot() -> None:
    rho = np.diag([1.0, 0.0, 0.0]).astype(complex)
    for shots in (1, 7, 100):
        iq = measure(rho, _model(), shots=shots, rng=np.random.default_rng(1))
        assert iq.shape == (shots,)
        assert np.iscomplexobj(iq)


def test_zero_width_returns_the_centre_exactly() -> None:
    model = _model(widths=(0.0, 0.0, 0.0))
    rho = np.diag([0.0, 1.0, 0.0]).astype(complex)
    iq = measure(rho, model, shots=8, rng=np.random.default_rng(2))
    assert np.allclose(iq, 10.0 + 0.0j)


def test_noise_is_per_quadrature_not_complex() -> None:
    """Var(Re) and Var(Im) are each width**2, not 2*width**2."""
    width = 0.5
    model = _model(widths=(width, width, width))
    rho = np.diag([1.0, 0.0, 0.0]).astype(complex)
    iq = measure(rho, model, shots=40000, rng=np.random.default_rng(3))
    residual = iq - 0.0
    assert np.var(residual.real) == pytest.approx(width**2, rel=0.05)
    assert np.var(residual.imag) == pytest.approx(width**2, rel=0.05)
    # A single complex normal of width `width` would give 2*width**2 here.
    assert np.var(residual.real) < 1.4 * width**2


def test_zero_width_reproduces_the_configured_confusion() -> None:
    confusion = np.array(
        [[0.8, 0.2, 0.0], [0.1, 0.8, 0.1], [0.0, 0.2, 0.8]]
    )
    model = _model(widths=(0.0, 0.0, 0.0), confusion=confusion)
    rho = np.diag([1.0, 0.0, 0.0]).astype(complex)
    record = measure_record(rho, model, shots=20000, rng=np.random.default_rng(4))
    frequencies = np.bincount(record.outcomes, minlength=3) / record.shots
    assert np.allclose(frequencies, confusion[0], atol=0.015)


def test_large_separation_drives_error_to_zero() -> None:
    model = ReadoutModel([[0, 0], [100.0, 0], [200.0, 0]], [1, 1, 1], np.eye(3))
    rho = np.diag([0.0, 1.0, 0.0]).astype(complex)
    record = measure_record(rho, model, shots=2000, rng=np.random.default_rng(5))
    assert np.all(record.outcomes == 1)


def test_zero_separation_falls_back_to_the_prior() -> None:
    """Coincident centres are indistinguishable, so the draw is the prior."""
    model = ReadoutModel([[0, 0], [0, 0], [0, 0]], [0, 0, 0], np.eye(3))
    rho = np.diag([0.2, 0.5, 0.3]).astype(complex)
    record = measure_record(rho, model, shots=20000, rng=np.random.default_rng(6))
    frequencies = np.bincount(record.outcomes, minlength=3) / record.shots
    assert np.allclose(frequencies, [0.2, 0.5, 0.3], atol=0.015)


def test_backaction_uses_probabilities_not_the_sampled_outcome() -> None:
    """The state stays mixed after a definite result: the ensemble modelling choice."""
    # Column 0 populates all three levels, so the backaction is visibly mixed.
    confusion = np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    model = _model(widths=(0.0, 0.0, 0.0), confusion=confusion)
    rho = np.diag([1.0, 0.0, 0.0]).astype(complex)
    expected = np.diag(confused_probabilities(rho, model)).astype(complex)
    record = measure_record(rho, model, shots=4, rng=np.random.default_rng(7))
    assert np.allclose(record.density, expected)
    # The density ignores the draws entirely: a different seed samples different
    # outcomes but must leave the same ensemble state.
    other = measure_record(rho, model, shots=4, rng=np.random.default_rng(99))
    assert np.allclose(other.density, record.density)
    # And it is genuinely mixed -- three populated levels, not a pure state.
    assert np.count_nonzero(np.real(np.diag(record.density))) == 3
    assert np.allclose(post_measurement_density(rho, model), expected)


def test_second_measurement_reconfuses_an_already_confused_diagonal() -> None:
    """Documented quirk: acquisition 2 is not statistically identical to 1."""
    confusion = np.array(
        [[0.7, 0.3, 0.0], [0.25, 0.5, 0.25], [0.0, 0.3, 0.7]]
    )
    model = _model(widths=(0.0, 0.0, 0.0), confusion=confusion)
    rho0 = np.diag([1.0, 0.0, 0.0]).astype(complex)
    first = confused_probabilities(rho0, model)
    second = confused_probabilities(np.diag(first).astype(complex), model)
    assert not np.allclose(first, second)
    assert np.allclose(second, confusion.T @ first)


def test_accepts_a_ket_as_well_as_a_density_matrix() -> None:
    model = _model(widths=(0.0, 0.0, 0.0))
    ket = np.array([0.0, 1.0, 0.0], dtype=complex)
    assert np.allclose(measure(ket, model, shots=3, rng=np.random.default_rng(8)), 10.0)


def test_measure_rejects_bad_inputs() -> None:
    model = _model()
    with pytest.raises(ReadoutError, match="shots"):
        measure(np.eye(3, dtype=complex), model, shots=0)
    with pytest.raises(ReadoutError, match="must be 3x3"):
        measure(np.eye(2, dtype=complex), model)
    with pytest.raises(ReadoutError, match="amplitudes"):
        measure(np.array([1.0, 0.0], dtype=complex), model)
    # A validated model cannot have zero rows, so reach the sum-to-zero guard
    # with a valid model and an all-zero state.
    empty = np.zeros((3, 3), dtype=complex)
    with pytest.raises(ReadoutError, match="sum to zero"):
        confused_probabilities(empty, model)


# -- RNG caveat: same distribution, never identical draws ---------------------
def test_generator_and_randomstate_differ_for_the_same_seed() -> None:
    """Documents *why* RNG_CLASS exists: the two classes disagree."""
    rho = np.diag([1.0, 0.0, 0.0])
    model = _model(widths=(1.0, 1.0, 1.0))
    generator = R.make_rng(7)
    random_state = np.random.RandomState(7)
    from_generator = R.measure(rho, model, shots=8, rng=generator)
    from_random_state = random_state.normal(0.0, 1.0, 8)
    assert not np.allclose(from_generator.real, from_random_state)


def test_same_class_and_seed_reproduce_exactly() -> None:
    """Reproducibility holds within one class, which is what we promise."""
    rho = np.diag([0.4, 0.6, 0.0])
    model = _model(widths=(0.5, 0.5, 0.5))
    first = R.measure(rho, model, shots=16, rng=R.make_rng(11))
    second = R.measure(rho, model, shots=16, rng=R.make_rng(11))
    np.testing.assert_array_equal(first, second)
    assert R.RNG_CLASS is np.random.Generator


def test_legacy_randomstate_is_rejected() -> None:
    """A RandomState must not be accepted silently: it draws differently."""
    rho = np.diag([1.0, 0.0, 0.0])
    with pytest.raises(R.ReadoutError, match="Generator"):
        R.measure_record(rho, _model(), shots=1, rng=np.random.RandomState(0))


def test_different_seeds_agree_statistically() -> None:
    """The guarantee is statistical: two seeds give the same mean within noise."""
    rho = np.diag([0.0, 1.0, 0.0])
    model = _model(widths=(1.0, 1.0, 1.0))
    shots = 20000
    a = R.measure(rho, model, shots=shots, rng=R.make_rng(1))
    b = R.measure(rho, model, shots=shots, rng=R.make_rng(2))
    # Centre 1 sits at (10, 0); the standard error of the mean is 1/sqrt(shots).
    assert abs(a.real.mean() - b.real.mean()) < 5.0 / np.sqrt(shots)
    np.testing.assert_allclose(a.real.mean(), b.real.mean(), atol=5.0 / np.sqrt(shots))
