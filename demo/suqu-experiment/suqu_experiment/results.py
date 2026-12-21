"""Post-processing: experiment results, fits, and plots."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

__all__ = [
    "ExperimentResult",
    "fit_rabi_period",
    "fit_ramsey_frequency",
    "fit_sinusoid",
    "fit_exponential",
    "fit_t2_envelope",
]


def fit_sinusoid(x: np.ndarray, y: np.ndarray, *, period_guess: float | None = None) -> dict[str, Any]:
    """Least-squares fit of ``y = offset + amplitude * sin(2*pi*x/period + phase)``.

    This is the standard Rabi analysis. Returns a dict with the fitted
    parameters, their standard errors, and the coefficient of determination.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 4:
        raise ValueError("need at least four points to fit a sinusoid")

    offset0 = float((y.max() + y.min()) / 2.0)
    amplitude0 = float((y.max() - y.min()) / 2.0) or 1.0
    if period_guess is None:
        # crude estimate: distance between the first and third sign change
        centred = y - offset0
        crossings = np.flatnonzero(np.diff(np.sign(centred)) != 0)
        spacing = np.diff(x[crossings])
        period_guess = float(2.0 * np.median(spacing)) if spacing.size else (x[-1] - x[0]) or 1.0

    def model(xx: np.ndarray, offset: float, amplitude: float, period: float, phase: float) -> np.ndarray:
        """Sinusoid model evaluated for curve_fit and later plotting."""
        return offset + amplitude * np.sin(2.0 * np.pi * xx / period + phase)

    with warnings.catch_warnings():
        # An exact fit yields an infinite covariance; handled by
        # _stderr_from_covariance, so the warning is pure noise here.
        warnings.simplefilter("ignore", category=OptimizeWarning)
        popt, pcov = curve_fit(
            model,
            x,
            y,
            p0=[offset0, amplitude0, period_guess, 0.0],
            maxfev=20000,
        )
    perr = _stderr_from_covariance(pcov)
    residual = y - model(x, *popt)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1.0
    names = ("offset", "amplitude", "period", "phase")
    return {
        **{f"{name}": float(value) for name, value in zip(names, popt)},
        **{f"{name}_stderr": float(err) for name, err in zip(names, perr)},
        "r_squared": 1.0 - ss_res / ss_tot,
        "model": model,
        "popt": popt,
    }


def _stderr_from_covariance(pcov: np.ndarray) -> np.ndarray:
    """Standard errors from a covariance matrix, NaN when it is unusable.

    ``curve_fit`` returns an infinite covariance when the fit is exact (zero
    residual), which is not an error condition but does mean the parameter
    uncertainties are undetermined.  Reporting ``inf`` there is misleading, so
    undetermined entries become NaN.
    """
    diagonal = np.diag(np.asarray(pcov, dtype=float))
    errors = np.full(diagonal.shape, np.nan)
    good = np.isfinite(diagonal) & (diagonal >= 0.0)
    errors[good] = np.sqrt(diagonal[good])
    return errors

def fit_rabi_period(
    x: np.ndarray, y: np.ndarray, *, period_guess: float | None = None
) -> dict[str, Any]:
    """Rabi oscillation: fitted drive-amplitude period of the |1> population.

    ``x`` is the swept drive amplitude, ``y`` = P(|1>).  P(|1>) = sin^2(theta/2)
    so the population period in amplitude is ``2*pi/(|X01|*T)``; the returned
    ``frequency`` is ``1/period`` in inverse amplitude units.
    """
    fit = fit_sinusoid(x, y, period_guess=period_guess)
    period = abs(fit["period"]) or float("nan")
    fit["period"] = period
    fit["frequency"] = 1.0 / period if period else float("inf")
    fit["quantity"] = "rabi_period"
    return fit


def fit_ramsey_frequency(
    x: np.ndarray, y: np.ndarray, *, detuning_guess: float | None = None
) -> dict[str, Any]:
    """Ramsey fringe: fitted detuning frequency from the delay sweep.

    ``x`` is the free-evolution delay, ``y`` = P(|1>).  Two pi/2 pulses give
    P(|1>) = cos^2(pi*Delta*tau) = (1 + cos(2*pi*Delta*tau)) / 2, so the fringe
    period equals ``1/Delta`` and the returned ``frequency`` is the detuning.
    """
    period_guess = None if detuning_guess is None else 1.0 / detuning_guess
    fit = fit_sinusoid(x, y, period_guess=period_guess)
    period = abs(fit["period"]) or float("nan")
    fit["period"] = period
    fit["frequency"] = 1.0 / period if period else float("inf")
    fit["detuning"] = fit["frequency"]
    fit["quantity"] = "ramsey_frequency"
    return fit


def fit_t2_envelope(
    x: np.ndarray,
    y: np.ndarray,
    *,
    fringe_period: float,
    t2_guess: float | None = None,
) -> dict[str, Any]:
    """Fit ``y = offset + amplitude * exp(-x/T2) * cos(2*pi*x/period + phase)``.

    Used for a Ramsey fringe whose contrast decays with the free-evolution
    delay, giving T2 directly.  ``fringe_period`` should come from
    :func:`fit_ramsey_frequency`; ``t2_guess`` defaults to a third of the
    scanned range.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 6:
        raise ValueError("need at least six points to fit a decaying fringe")
    if not fringe_period:
        raise ValueError("fringe_period must be non-zero")

    offset0 = float((y.max() + y.min()) / 2.0)
    amplitude0 = float((y.max() - y.min()) / 2.0) or 1.0
    t2_0 = float(t2_guess if t2_guess is not None else (x[-1] - x[0]) / 3.0) or 1.0

    def model(xx: np.ndarray, offset: float, amplitude: float, t2: float, phase: float) -> np.ndarray:
        """Damped-cosine model for the Ramsey T2 envelope fit."""
        return offset + amplitude * np.exp(-xx / t2) * np.cos(
            2.0 * np.pi * xx / fringe_period + phase
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=OptimizeWarning)
        popt, pcov = curve_fit(
            model, x, y, p0=[offset0, amplitude0, t2_0, 0.0], maxfev=40000
        )
    perr = _stderr_from_covariance(pcov)
    residual = y - model(x, *popt)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1.0
    names = ("offset", "amplitude", "t2", "phase")
    fit = {
        **{name: float(value) for name, value in zip(names, popt)},
        **{f"{name}_stderr": float(err) for name, err in zip(names, perr)},
        "r_squared": 1.0 - ss_res / ss_tot,
        "fringe_period": float(fringe_period),
        "model": model,
        "popt": popt,
        "quantity": "t2_envelope",
    }
    return fit


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of result metadata to JSON-safe values."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


@dataclass
class ExperimentResult:
    """Populations/observables from one experiment sweep.

    ``populations[i, k]`` is the population of basis level ``k`` for sweep
    point ``i`` (the last recorded time of that case).  ``time_points`` is the
    per-case time grid, shared across the sweep when the cases have equal
    durations.
    """

    name: str
    sweep: np.ndarray
    sweep_name: str
    populations: np.ndarray
    time_points: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    traces: np.ndarray | None = None  # (n_sweep, n_times, n_levels) when available
    #: |rho_01| at the end of each case. This is the observable for echo-type
    #: sequences, whose final |1> population is degenerate with accumulated phase.
    coherence: np.ndarray | None = None
    #: Final density matrix per sweep point (open-system runs, else None).
    densities: list[np.ndarray] | None = None

    # -- access ----------------------------------------------------------
    def population(self, level: int) -> np.ndarray:
        """Population of ``level`` at the end of every sweep case."""
        return self.populations[:, level]

    def trace(self, level: int) -> np.ndarray:
        """Per-time population of ``level`` for every sweep case."""
        if self.traces is None:
            raise ValueError("per-time traces were not requested (pass keep_traces=True)")
        return self.traces[:, :, level]

    def final(self, level: int = 1) -> float:
        """Final-sweep-point population of ``level``."""
        return float(self.populations[-1, level])

    def fit(self, level: int = 1, **kwargs: Any) -> dict[str, Any]:
        """Fit a sinusoid to the sweep using the population of ``level``."""
        return fit_sinusoid(self.sweep, self.population(level), **kwargs)

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable summary (arrays converted to lists)."""
        return {
            "name": self.name,
            "sweep_name": self.sweep_name,
            "sweep": self.sweep.tolist(),
            "populations": self.populations.tolist(),
            "time_points": self.time_points.tolist(),
            "meta": {key: _jsonable(value) for key, value in self.meta.items()},
        }

    def save(self, path: str | Path) -> Path:
        """Write the JSON summary to ``path`` and return the resolved Path."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path

    # -- plotting --------------------------------------------------------
    def plot(self, *, level: int = 1, ax: Any = None, label: str | None = None, fit: bool = False) -> Any:
        """Plot populations against the sweep, optionally overlaying a fit."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        ax.plot(self.sweep, self.population(level), "o-", ms=4, label=label or f"|{level}>\u00b2")
        ax.set_xlabel(self.sweep_name)
        ax.set_ylabel(f"population |{level}>")
        ax.set_title(self.name)
        if fit:
            result = self.fit(level)
            dense = np.linspace(self.sweep.min(), self.sweep.max(), 400)
            ax.plot(dense, result["model"](dense, *result["popt"]), "--", lw=1, label="fit")
            ax.legend()
        return ax


def fit_exponential(
    x: np.ndarray,
    y: np.ndarray,
    *,
    offset_guess: float = 0.0,
    amplitude_guess: float | None = None,
    decay_guess: float | None = None,
) -> dict[str, Any]:
    """Least-squares fit of ``y = offset + amplitude * exp(-x/decay)``.

    The canonical T1 analysis: ``decay`` is the relaxation time in whatever
    unit ``x`` carries (nanoseconds for the Suqu time axis).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 4:
        raise ValueError("need at least four points to fit an exponential")
    if amplitude_guess is None:
        amplitude_guess = float(y.max() - offset_guess) or 1.0
    if decay_guess is None:
        decay_guess = float(x.max() - x.min()) / 3.0 or 1.0

    def model(xx: np.ndarray, offset: float, amplitude: float, decay: float) -> np.ndarray:
        """Single-exponential decay model."""
        return offset + amplitude * np.exp(-xx / decay)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=OptimizeWarning)
        popt, pcov = curve_fit(
            model,
            x,
            y,
            p0=[offset_guess, amplitude_guess, decay_guess],
            maxfev=20000,
        )
    residual = y - model(x, *popt)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    stderr = _stderr_from_covariance(pcov)
    return {
        "quantity": "decay",
        "offset": float(popt[0]),
        "amplitude": float(popt[1]),
        "decay": float(popt[2]),
        "offset_stderr": float(stderr[0]),
        "amplitude_stderr": float(stderr[1]),
        "decay_stderr": float(stderr[2]),
        "r_squared": 1.0 - ss_res / ss_tot if ss_tot else 1.0,
        "model": model,
        "popt": tuple(float(v) for v in popt),
    }


def fit_gaussian_decay(
    x: np.ndarray, y: np.ndarray, *, decay_guess: float | None = None
) -> dict[str, Any]:
    """Fit ``y = offset + amplitude * exp(-(x/decay)**2)``.

    This is the envelope produced by *quasi-static* (Gaussian-distributed)
    frequency noise: averaging ``cos(2*pi*df*t)`` over ``df ~ N(0, sigma^2)``
    gives ``exp(-(t/T)**2)`` with ``T = 1/(sqrt(2)*pi*sigma)`` -- distinct from
    the exponential decay of Markovian dephasing, and the standard test that a
    measured envelope really is Gaussian-limited.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 4:
        raise ValueError("need at least four points to fit a Gaussian decay")

    offset0 = float(y[-1])
    amplitude0 = float(y[0] - offset0) or 1.0
    if decay_guess is None:
        span = float(x[-1] - x[0]) or 1.0
        decay_guess = max(span / 2.0, 1e-9)

    def model(xx: np.ndarray, offset: float, amplitude: float, decay: float) -> np.ndarray:
        """Gaussian-envelope decay model (quasi-static noise)."""
        return offset + amplitude * np.exp(-((xx / decay) ** 2))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=OptimizeWarning)
        popt, pcov = curve_fit(model, x, y, p0=[offset0, amplitude0, decay_guess], maxfev=20000)

    residual = y - model(x, *popt)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1.0
    errors = _stderr_from_covariance(pcov)
    return {
        "quantity": "gaussian_decay",
        "offset": float(popt[0]),
        "amplitude": float(popt[1]),
        "decay": float(abs(popt[2])),
        "offset_stderr": errors[0],
        "amplitude_stderr": errors[1],
        "decay_stderr": errors[2],
        "r_squared": 1.0 - ss_res / ss_tot,
        "model": model,
        "popt": popt,
    }
