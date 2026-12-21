"""Phenomenological IQ readout model.

A real readout resonator is not simulated here.  Instead this module provides
the *data model* a readout acquisition needs: one IQ centre in the complex plane
and one per-quadrature noise width per prepared state, plus a state-confusion
matrix.  Measurement then becomes "confuse the prepared population, draw one
outcome per shot, add Gaussian noise".

Why a configured model rather than a simulated cavity: centres, widths and
confusion are exactly the numbers a readout calibration measures and reports, so
they are the natural interface for anything that drives acquisitions.  Deriving
them from resonator dynamics is a separate problem, and when it is solved it
belongs in the same interface -- :meth:`ReadoutModel.from_geometry` already
derives the confusion from the IQ geometry instead of taking it as
configuration.

Modelling choices that pin the statistics
-----------------------------------------
Two consequences of this data model, both deliberate and both pinned by tests,
because either would look like a bug to a reader expecting textbook measurement
theory:

1. **Noise width is per quadrature.**  Each shot gets one normal draw for I and
   a separate one for Q, each with standard deviation ``widths[state]``.  A
   single complex normal of the same width would have ``Var(Re) = Var(Im) =
   width**2 / 2`` when built as ``normal(0, w) + 1j*normal(0, w)`` scaled
   differently, or ``2 * width**2`` if taken literally -- wrong by ``sqrt(2)``
   in each quadrature, which silently changes the implied discrimination error
   (and therefore any comparison against ``erfc(d/(2*sqrt(2)*sigma))``).
2. **Backaction is the ensemble diagonal, not the sampled outcome.**  After
   recording a definite assignment the state is replaced by
   ``diag(confusion.T @ |diag(rho)|)``, which stays mixed.  A real projective
   measurement would collapse to the observed level.  Keeping the ensemble
   average makes the readout statistics reproducible and cheap to reason about;
   collapsing would be more physical but would need a measurement record
   threaded through the dynamics.

A third consequence follows from the first item's implementation: because the
backaction is ``diag(probabilities)``, a **second** measurement applies the
confusion matrix again to an already-confused diagonal, so ``p2 = C.T @ (C.T @
p0)``; acquisition 2 is therefore not statistically identical to acquisition 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import erfc

__all__ = [
    "MeasurementRecord",
    "ReadoutConsistency",
    "ReadoutError",
    "ReadoutModel",
    "confused_probabilities",
    "measure",
    "measure_record",
    "post_measurement_density",
]


class ReadoutError(ValueError):
    """A readout model is malformed or inconsistent."""


@dataclass
class ReadoutConsistency:
    """How well configured confusion agrees with the IQ geometry.

    ``pair_errors[i, j]`` is the one-sided discrimination error implied by the
    separation and noise of states ``i`` and ``j``.  A configured confusion
    matrix is only physically achievable if its off-diagonals are compatible
    with those numbers; nothing forces the three pieces of configuration
    (centres, widths, confusion) to agree, so they can silently disagree.
    """

    pair_errors: np.ndarray
    max_abs_deviation: float
    ok: bool
    messages: list[str]


def _as_float_array(value: Any, name: str, shape: tuple[int, ...] | None) -> np.ndarray:
    """Convert to a finite float array with an optional exact shape check."""
    array = np.asarray(value, dtype=float)
    if shape is not None and array.shape != shape:
        raise ReadoutError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ReadoutError(f"{name} must be finite")
    return array


@dataclass
class ReadoutModel:
    """IQ centres, noise widths and state confusion for one readout.

    Parameters
    ----------
    centres:
        ``(n, 2)`` array of ``[re, im]`` IQ centres, one per prepared state
        (``n = 3`` for |0>, |1>, |2>).  The values are in arbitrary IQ units,
        so only ratios to the widths are physical.
    widths:
        ``(n,)`` per-quadrature standard deviations.  The *same* width is used
        for I and Q; a single complex normal would be wider by ``sqrt(2)`` and
        is therefore not equivalent.
    confusion:
        ``(n, n)`` row-stochastic matrix, ``confusion[i, j] = P(measure j |
        prepare i)``.  Rows must be non-negative and sum to 1.
    """

    centres: np.ndarray
    widths: np.ndarray
    confusion: np.ndarray

    def __post_init__(self) -> None:
        """Validate and copy centres/widths/confusion (rows stochastic)."""
        centres = _as_float_array(self.centres, "centres", None)
        if centres.ndim != 2 or centres.shape[1] != 2:
            raise ReadoutError(f"centres must be (n, 2), got {centres.shape}")
        n = centres.shape[0]
        widths = _as_float_array(self.widths, "widths", (n,))
        confusion = _as_float_array(self.confusion, "confusion", (n, n))
        if np.any(widths < 0.0):
            raise ReadoutError("widths must be non-negative")
        if np.any(confusion < 0.0) or np.any(confusion > 1.0):
            raise ReadoutError("confusion entries must be probabilities in [0, 1]")
        row_sums = confusion.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-9):
            raise ReadoutError(
                "confusion rows must sum to 1; got " + np.array2string(row_sums)
            )
        self.centres = centres.copy()
        self.widths = widths.copy()
        self.confusion = confusion.copy()

    # -- construction ------------------------------------------------------
    @classmethod
    def from_components(
        cls,
        centres: Any,
        widths: Any,
        *,
        off_diagonal: Any | None = None,
    ) -> "ReadoutModel":
        """Build a model from its off-diagonals: 6 of them, diagonal implied.

        ``off_diagonal[i, j]`` for ``i != j`` is ``P(measure j | prepare i)``;
        the diagonal is ``1 - rowsum``, and every implied diagonal must be
        non-negative.
        """
        centres_array = _as_float_array(centres, "centres", None)
        n = centres_array.shape[0]
        if off_diagonal is None:
            raise ReadoutError("off_diagonal is required")
        off = _as_float_array(off_diagonal, "off_diagonal", (n, n))
        if not np.allclose(np.diag(off), 0.0):
            raise ReadoutError("off_diagonal must be zero on the diagonal")
        confusion = off.copy()
        confusion[np.diag_indices(n)] = 1.0 - off.sum(axis=1)
        return cls(centres_array, widths, confusion)

    # -- derived quantities ------------------------------------------------
    @property
    def n_levels(self) -> int:
        """Number of prepared/read-out states in the model."""
        return int(self.centres.shape[0])

    @property
    def complex_centres(self) -> np.ndarray:
        """Centres as complex numbers ``re + i*im``."""
        return self.centres[:, 0] + 1j * self.centres[:, 1]

    def separation(self, i: int, j: int) -> float:
        """Euclidean IQ distance between two centres."""
        return float(np.hypot(*(self.centres[i] - self.centres[j])))

    def implied_pair_error(self, i: int, j: int) -> float:
        """One-sided discrimination error implied by separation and noise.

        Two 2-D Gaussian blobs with per-quadrature widths ``w_i``, ``w_j`` and
        centre separation ``d`` are separated optimally by the perpendicular
        bisector.  The difference distribution has per-quadrature width
        ``s = sqrt(w_i^2 + w_j^2)``, so the probability of calling ``j`` when
        ``i`` was prepared is ``Phi(-d / (2 * sigma))`` written as

            ``0.5 * erfc(d / (2 * sqrt(2) * sigma))``

        with ``sigma = sqrt((w_i^2 + w_j^2) / 2)`` the mean per-quadrature width.
        For equal widths this is ``0.5 * erfc(d / (2 * sqrt(2) * w))``.

        Note the factor: the decision threshold sits at ``d/2`` and the noise
        under the null hypothesis is the *single-blob* width, not the width of
        the pair-difference distribution ``sqrt(w_i^2 + w_j^2)``.  Substituting
        the latter would give ``0.5 * erfc(d / (4 * w))``, which overstates the
        error by making the blobs look noisier than they are (0.240 vs the true
        0.159 at ``d = 2w``).
        """
        separation = self.separation(i, j)
        sigma = float(np.sqrt(0.5 * (self.widths[i] ** 2 + self.widths[j] ** 2)))
        if sigma == 0.0:
            # Noiseless: any non-zero separation is perfectly discriminated.
            return 0.0 if separation > 0.0 else 0.5
        return float(0.5 * erfc(separation / (2.0 * np.sqrt(2.0) * sigma)))

    def implied_pair_errors(self) -> np.ndarray:
        """Full ``(n, n)`` matrix of :meth:`implied_pair_error`, zero diagonal."""
        n = self.n_levels
        errors = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    errors[i, j] = self.implied_pair_error(i, j)
        return errors

    @classmethod
    def from_geometry(
        cls,
        centres: Any,
        widths: Any,
        *,
        nearest_only: bool = True,
    ) -> "ReadoutModel":
        """Build a model whose confusion is *derived* from the IQ geometry.

        The off-diagonal ``confusion[i, j]`` is the one-sided discrimination
        error :meth:`implied_pair_error` between the two blobs, so the model is
        self-consistent by construction -- unlike :meth:`from_components`, whose
        centres, widths and confusion are three independent pieces of
        configuration that can disagree.  ``nearest_only`` keeps just each
        state's nearest neighbour on either side, which avoids double counting
        in the middle of a collinear three-state set.
        """
        n = np.asarray(centres, dtype=float).shape[0]
        probe = cls(centres, widths, np.eye(n))
        errors = probe.implied_pair_errors()
        if nearest_only and n > 2:
            keep = np.zeros_like(errors)
            for i in range(n):
                order = np.argsort([probe.separation(i, j) for j in range(n)])
                chosen = [j for j in order if j != i][:2]
                for j in chosen:
                    keep[i, j] = errors[i, j]
            errors = keep
        rows = errors.sum(axis=1)
        if np.any(rows > 1.0):
            raise ReadoutError(
                f"geometry implies overlapping states (row error {rows.max():.3f} > 1)"
            )
        confusion = errors + np.diag(1.0 - rows)
        return cls(centres, widths, confusion)

    def implied_total_error(self, i: int, j: int) -> float:
        """Two-sided discrimination error ``erfc(d / (2 * sqrt(2) * sigma))``.

        This is the total probability of misassigning *whichever* of the two
        states was prepared, i.e. twice the one-sided off-diagonal error.  A
        single confusion entry is one of its two halves, so the roadmap's
        ``erfc(d / (4 * sigma))`` shorthand is *not* this quantity unless the
        width in it is taken to be the pair-difference width; see
        :meth:`implied_pair_error` for the correct argument.
        """
        return 2.0 * self.implied_pair_error(i, j)

    # -- validation --------------------------------------------------------
    def consistency(self, *, tolerance: float = 0.05) -> ReadoutConsistency:
        """Compare configured off-diagonals with the implied pair errors.

        Returns a report rather than raising, because a mismatch is a modelling
        choice worth surfacing without forbidding it: a model may deliberately
        be pessimistic about its confusion, and callers can then still sample
        from it.  ``tolerance`` is the absolute confusion difference
        below which a pair is considered consistent.
        """
        errors = self.implied_pair_errors()
        n = self.n_levels
        messages: list[str] = []
        worst = 0.0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                configured = float(self.confusion[i, j])
                implied = float(errors[i, j])
                deviation = abs(configured - implied)
                worst = max(worst, deviation)
                if deviation > tolerance:
                    messages.append(
                        f"confusion[{i},{j}]={configured:.3g} but the IQ geometry "
                        f"implies {implied:.3g} (deviation {deviation:.3g})"
                    )
        return ReadoutConsistency(
            pair_errors=errors,
            max_abs_deviation=worst,
            ok=not messages,
            messages=messages,
        )


# ---------------------------------------------------------------------------
# Sampling


@dataclass
class MeasurementRecord:
    """One acquisition: the IQ samples plus what produced them.

    ``iq`` is what a caller sees from the instrument; ``outcomes`` are the
    per-shot assignment draws, ``probabilities`` the confused populations those
    draws came from, and ``density`` the ensemble backaction to install.
    """

    iq: np.ndarray
    outcomes: np.ndarray
    probabilities: np.ndarray
    density: np.ndarray

    @property
    def shots(self) -> int:
        """Number of IQ samples drawn in this acquisition."""
        return int(self.iq.size)


def _density_matrix(state: Any, levels: int, name: str = "rho") -> np.ndarray:
    """Accept a ket or a density matrix and return the density matrix."""
    array = np.asarray(state, dtype=complex)
    if array.ndim == 1:
        if array.size != levels:
            raise ReadoutError(
                f"{name} has {array.size} amplitudes but the model has {levels} levels"
            )
        return np.outer(array, array.conj())
    if array.ndim != 2 or array.shape != (levels, levels):
        raise ReadoutError(
            f"{name} must be {levels}x{levels}, got shape {array.shape}"
        )
    return array


def confused_probabilities(rho: Any, model: ReadoutModel) -> np.ndarray:
    """``confusion.T @ |diag(rho)|``, clipped at zero and renormalised.

    The confusion matrix is applied to the *magnitudes* of the prepared
    populations, so a slightly non-positive diagonal (numerical noise) cannot
    produce a negative probability.  The sum is renormalised because clipping
    can change it.
    """
    density = _density_matrix(rho, model.n_levels)
    probabilities = model.confusion.T @ np.abs(np.diag(density))
    probabilities = np.maximum(np.real(probabilities), 0.0)
    total = float(probabilities.sum())
    if total <= 0.0:
        raise ReadoutError("readout probabilities sum to zero; check rho and confusion")
    return probabilities / total


def post_measurement_density(rho: Any, model: ReadoutModel) -> np.ndarray:
    """Ensemble backaction ``rho -> diag(probabilities)``.

    Deliberately *not* the sampled outcome: the state stays mixed after
    recording a definite result, so the ensemble average is preserved.  That is
    the modelling choice documented in the module docstring, and it is why a
    second measurement compounds the confusion.
    """
    return np.diag(confused_probabilities(rho, model)).astype(complex)


#: The documented RNG class for the readout sampling layer.
#:
#: ``numpy.random.Generator`` and the legacy ``RandomState`` draw **different**
#: numbers for the same integer seed, and ``Generator``'s stream is also tied to
#: the bit generator (``PCG64`` here).  Two consequences worth stating plainly:
#:
#: * The sampling layer reproduces a **distribution**, never individual IQ
#:   samples.  A comparison must be made on distributions (mean, spread,
#:   recovered confusion) over many shots, not on single draws.
#: * A reproduction claim is only meaningful if the **same class with the same
#:   bit generator and the same seed** is injected on both sides.  Anything that
#:   records "seed 7" without also recording the class is not reproducible.
RNG_CLASS = np.random.Generator


def make_rng(seed: int | None = None) -> RNG_CLASS:
    """The default RNG for the readout layer: ``Generator(PCG64)``.

    Always create generators through this helper so the class cannot drift
    between call sites; a ``RandomState`` (or ``default_rng`` on an older NumPy)
    would silently produce a different stream from the same seed.
    """
    return np.random.default_rng(seed)


def measure_record(
    rho: Any,
    model: ReadoutModel,
    shots: int = 1,
    rng: np.random.Generator | None = None,
) -> MeasurementRecord:
    """Sample ``shots`` IQ points from ``rho`` under ``model``.

    Confuses the populations, draws one categorical outcome per shot, then adds
    **independent** normal noise to I and to Q.

    ``rng`` must be a :data:`RNG_CLASS` (a ``numpy.random.Generator``); omitted,
    :func:`make_rng` supplies one.  Passing a legacy ``RandomState`` is
    rejected rather than accepted silently, because it draws a *different*
    stream for the same seed -- see :data:`RNG_CLASS` for why that matters.  A single complex normal would give ``Var(Re) = Var(Im) = w**2``
    only if scaled by ``w/sqrt(2)``; taken literally it would be wrong by
    ``sqrt(2)`` in each quadrature.
    """
    if shots < 1:
        raise ReadoutError("shots must be at least 1")
    if rng is None:
        generator = make_rng()
    elif isinstance(rng, np.random.RandomState):
        raise ReadoutError(
            "rng must be a numpy.random.Generator (see RNG_CLASS); a legacy "
            "RandomState draws a different stream for the same seed, so its "
            "results are not comparable with a Generator's"
        )
    elif not isinstance(rng, np.random.Generator):  # pragma: no cover - defensive
        raise ReadoutError(f"rng must be a numpy.random.Generator, got {type(rng)!r}")
    else:
        generator = rng
    probabilities = confused_probabilities(rho, model)
    outcomes = generator.choice(model.n_levels, size=shots, p=probabilities)
    centres = model.complex_centres[outcomes]
    widths = model.widths[outcomes]
    noise = generator.normal(0.0, widths) + 1j * generator.normal(0.0, widths)
    return MeasurementRecord(
        iq=np.asarray(centres + noise, dtype=complex),
        outcomes=np.asarray(outcomes, dtype=int),
        probabilities=probabilities,
        density=np.diag(probabilities).astype(complex),
    )


def measure(
    rho: Any,
    model: ReadoutModel,
    shots: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """The ``shots`` complex IQ values of one acquisition.

    Convenience wrapper over :func:`measure_record`; use that when the per-shot
    assignments or the backaction density are also needed.
    """
    return measure_record(rho, model, shots=shots, rng=rng).iq
