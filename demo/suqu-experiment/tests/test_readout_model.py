"""Tests for the phenomenological IQ readout model (`suqu_experiment.readout`).

The model exists so a Suqu backend can answer a READOUT acquisition the way the
computational-graph backend does: configured centres/widths/confusion, not a
simulated cavity.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erfc

from suqu_experiment.readout import ReadoutError, ReadoutModel


def _line_model(separation: float, width: float = 1.0) -> ReadoutModel:
    """Three centres on the I axis, uniform width, perfectly confident confusion."""
    centres = [[0.0, 0.0], [separation, 0.0], [2.0 * separation, 0.0]]
    return ReadoutModel(centres, [width] * 3, np.eye(3))


def test_pair_error_matches_the_closed_form() -> None:
    """One-sided error is 0.5*erfc(d/(2*sqrt(2)*sigma)) for equal widths."""
    for separation in (2.0, 4.0, 6.0, 10.0):
        model = _line_model(separation)
        expected = 0.5 * erfc(separation / (2.0 * np.sqrt(2.0)))
        assert model.implied_pair_error(0, 1) == pytest.approx(expected, rel=1e-12)


def test_total_error_is_twice_the_one_sided_error() -> None:
    """Twice the one-sided value: erfc(d/(2*sqrt(2)*sigma))."""
    model = _line_model(4.0)
    expected = erfc(4.0 / (2.0 * np.sqrt(2.0)))
    assert model.implied_total_error(0, 1) == pytest.approx(expected, rel=1e-12)
    assert model.implied_total_error(0, 1) == pytest.approx(
        2.0 * model.implied_pair_error(0, 1), rel=1e-12
    )


def test_error_falls_as_the_centres_separate() -> None:
    """More separation at fixed noise means better discrimination."""
    errors = [_line_model(d).implied_pair_error(0, 1) for d in (2.0, 4.0, 6.0, 10.0)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-3


def test_uniform_width_scaling_is_one_over_sigma() -> None:
    """Doubling the width is equivalent to halving the separation."""
    narrow = ReadoutModel([[0, 0], [4, 0], [8, 0]], [1, 1, 1], np.eye(3))
    wide = ReadoutModel([[0, 0], [4, 0], [8, 0]], [2, 2, 2], np.eye(3))
    halved = ReadoutModel([[0, 0], [2, 0], [4, 0]], [1, 1, 1], np.eye(3))
    assert wide.implied_pair_error(0, 1) == pytest.approx(
        halved.implied_pair_error(0, 1), rel=1e-12
    )
    assert narrow.implied_pair_error(0, 1) < wide.implied_pair_error(0, 1)


def test_noiseless_centres_are_perfectly_discriminated() -> None:
    model = ReadoutModel([[0, 0], [1, 0], [2, 0]], [0, 0, 0], np.eye(3))
    assert model.implied_pair_error(0, 1) == 0.0


def test_consistent_model_reports_no_complaints() -> None:
    """A confusion matrix matching its own geometry is accepted."""
    model = _line_model(4.0)
    # Build the confusion from the geometry itself, so it is consistent by
    # construction: off-diagonals are the implied pair errors, the diagonal
    # absorbs the remainder.
    confusion = model.implied_pair_errors()
    confusion[np.diag_indices(3)] = 1.0 - confusion.sum(axis=1)
    model = ReadoutModel(model.centres, model.widths, confusion)
    report = model.consistency(tolerance=1e-3)
    assert report.ok, report.messages
    assert report.max_abs_deviation < 1e-3


def test_inconsistent_model_is_reported_not_raised() -> None:
    """Geometry and confusion may disagree; the check must surface it."""
    model = _line_model(10.0)  # implies ~2e-4 error
    confusion = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    model = ReadoutModel(model.centres, model.widths, confusion)
    report = model.consistency(tolerance=0.05)
    assert not report.ok
    assert report.max_abs_deviation > 0.4
    assert any("confusion[0,1]" in message for message in report.messages)


def test_from_components_implies_the_diagonal() -> None:
    """Six off-diagonals are given; the diagonal is 1 - rowsum."""
    model = ReadoutModel.from_components(
        [[0, 0], [4, 0], [8, 0]],
        [1, 1, 1],
        off_diagonal=[[0, 0.1, 0], [0.1, 0, 0.1], [0, 0.1, 0]],
    )
    assert np.allclose(np.diag(model.confusion), [0.9, 0.8, 0.9])
    assert np.allclose(model.confusion.sum(axis=1), 1.0)


def test_from_components_rejects_impossible_off_diagonals() -> None:
    with pytest.raises(ReadoutError):
        ReadoutModel.from_components(
            [[0, 0], [1, 0], [2, 0]],
            [1, 1, 1],
            off_diagonal=[[0, 0.7, 0], [0.6, 0, 0.6], [0, 0.7, 0]],
        )


def test_model_validation_rejects_malformed_input() -> None:
    with pytest.raises(ReadoutError, match="rows must sum to 1"):
        ReadoutModel([[0, 0], [1, 0]], [1, 1], [[1.0, 0.2], [0.0, 1.0]])
    with pytest.raises(ReadoutError, match="non-negative"):
        ReadoutModel([[0, 0], [1, 0]], [-1.0, 1.0], np.eye(2))
    with pytest.raises(ReadoutError, match="shape"):
        ReadoutModel([[0, 0], [1, 0]], [1, 1], np.eye(3))
    with pytest.raises(ReadoutError, match="finite"):
        ReadoutModel([[0, 0], [np.inf, 0]], [1, 1], np.eye(2))


def test_complex_centres_and_separation() -> None:
    model = ReadoutModel([[0, 0], [3, 4], [-1, -1]], [1, 1, 1], np.eye(3))
    assert model.complex_centres[1] == pytest.approx(3 + 4j)
    assert model.separation(0, 1) == pytest.approx(5.0)
    assert model.n_levels == 3
