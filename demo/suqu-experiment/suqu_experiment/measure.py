"""Z-basis measurement helpers.

A real readout resonator is not simulated; instead we sample the computational
(or Fock) basis occupation of a state. That is exactly what the calibration
experiments fit, so it keeps the demo honest about what is being modelled.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .ir import decode_complex

__all__ = [
    "MeasurementError",
    "populations",
    "trace_populations",
    "expectation_z",
]


class MeasurementError(ValueError):
    """A state could not be interpreted as a ket or a density matrix."""


def _decode_row(cell: Any) -> complex:
    """Decode one scalar cell from a JSON result."""
    return decode_complex(cell)


def _as_matrix(values: Any) -> np.ndarray:
    """Decode a JSON matrix of complex scalars into a numpy array."""
    return np.array([[_decode_row(cell) for cell in row] for row in values], dtype=complex)


def _as_vector(values: Any) -> np.ndarray:
    """Decode a JSON vector (list of complex scalars)."""
    if not isinstance(values, list):
        raise MeasurementError(f"expected a list of scalars, got {type(values).__name__}")
    return np.array([_decode_row(cell) for cell in values], dtype=complex)


def _is_matrix(values: Any) -> bool:
    """True for a non-empty nested list (density matrix/operator, not a ket)."""
    return isinstance(values, list) and len(values) > 0 and isinstance(values[0], list)


def populations(state: Any) -> np.ndarray:
    """Z-basis probabilities ``p_n = |<n|psi>|^2`` for a ket.

    ``state`` is either a decoded JSON vector (list of scalars or ``{re,im}``) or
    a numpy array. The result sums to 1 for a normalised ket.
    """
    if isinstance(state, np.ndarray):
        amplitudes = state.astype(complex).ravel()
    else:
        if _is_matrix(state):
            raise MeasurementError(
                "populations() expects a ket; use trace_populations() for a density matrix"
            )
        amplitudes = _as_vector(state)
    total = float(np.sum(np.abs(amplitudes) ** 2))
    if total <= 0.0:
        raise MeasurementError("state has zero norm")
    return np.abs(amplitudes) ** 2 / total


def trace_populations(density: Any) -> np.ndarray:
    """Z-basis probabilities ``p_n = <n|rho|n>`` for a density matrix."""
    if isinstance(density, np.ndarray):
        matrix = density.astype(complex)
    else:
        if not _is_matrix(density):
            raise MeasurementError(
                "trace_populations() expects a density matrix; use populations() for a ket"
            )
        matrix = _as_matrix(density)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise MeasurementError(f"density matrix must be square, got shape {matrix.shape}")
    diagonal = np.real(np.diag(matrix))
    total = float(np.sum(diagonal))
    if total <= 0.0:
        raise MeasurementError("density matrix has zero trace")
    return diagonal / total


def expectation(operator: Any, state: Any) -> complex:
    """``Tr(O rho)`` for a density matrix, ``<psi|O|psi>`` for a ket.

    This is the open-system observable: the engine returns density matrices
    once collapse operators are present, and any operator's expectation is a
    trace against them. For a pure state the two forms coincide, which is what
    the closed-system limit test relies on.
    """
    op = np.asarray(
        operator.astype(complex) if isinstance(operator, np.ndarray) else _as_matrix(operator)
    )
    if op.ndim != 2 or op.shape[0] != op.shape[1]:
        raise MeasurementError(f"operator must be square, got shape {op.shape}")

    if isinstance(state, np.ndarray):
        density = state.ndim == 2
        payload = state.astype(complex)
    else:
        density = _is_matrix(state)
        payload = _as_matrix(state) if density else _as_vector(state)

    if payload.shape[0] != op.shape[0]:
        raise MeasurementError(
            f"operator is {op.shape[0]}x{op.shape[1]} but the state has "
            f"dimension {payload.shape[0]}"
        )

    if density:
        if payload.shape[0] != payload.shape[1]:
            raise MeasurementError(f"density matrix must be square, got {payload.shape}")
        return complex(np.trace(op @ payload))
    return complex(payload.conj() @ op @ payload)


def expectation_z(state: Any) -> float:
    """``<Z>`` for a qubit: ``p_0 - p_1`` from a ket or a density matrix.

    This is the quantity a calibration experiment actually measures after a
    pi/2 readout pulse, expressed in the computational basis.
    """
    if isinstance(state, np.ndarray):
        probs = trace_populations(state) if state.ndim == 2 else populations(state)
    else:
        probs = trace_populations(state) if _is_matrix(state) else populations(state)
    if probs.size < 2:
        raise MeasurementError("expectation_z needs at least two levels")
    return float(probs[0] - probs[1])
