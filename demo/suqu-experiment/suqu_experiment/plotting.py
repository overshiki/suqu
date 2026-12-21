"""Figures for experiment results.

Every function takes an :class:`~suqu_experiment.results.ExperimentResult` (or
plain arrays), accepts an optional ``ax`` to draw into, and returns the
``Axes`` it drew on.  That makes them usable both standalone and composed into
a notebook grid.

matplotlib is imported lazily so that importing the package does not require a
display, and so headless use only needs ``MPLBACKEND=Agg``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .results import ExperimentResult

__all__ = [
    "plot_populations",
    "plot_trace",
    "plot_rabi",
    "plot_ramsey",
    "plot_spectroscopy",
    "plot_heatmap",
]


def _axes(ax: Any = None, *, figsize: tuple[float, float] = (6.0, 4.0)) -> Any:
    """Return ``ax`` or a fresh one, without requiring a display."""
    import matplotlib.pyplot as plt

    if ax is not None:
        return ax
    _, ax = plt.subplots(figsize=figsize)
    return ax


def _population(result: ExperimentResult, level: int) -> np.ndarray:
    """Population of one level as a float array aligned with the sweep."""
    return np.asarray(result.population(level), dtype=float)


def plot_populations(
    result: ExperimentResult,
    levels: Sequence[int] | None = None,
    *,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Population of each level against the swept parameter."""
    ax = _axes(ax)
    if levels is None:
        levels = tuple(range(result.populations.shape[1]))
    for level in levels:
        ax.plot(
            result.sweep,
            _population(result, level),
            "o-",
            ms=4,
            label=f"|{level}\u27e9\u00b2",
        )
    ax.set_xlabel(result.sweep_name or "sweep")
    ax.set_ylabel("population")
    ax.set_title(title or result.name)
    ax.legend()
    return ax


def plot_trace(
    result: ExperimentResult,
    level: int = 1,
    *,
    case: int = 0,
    ax: Any = None,
) -> Any:
    """Population of ``level`` against time for one sweep point."""
    if result.traces is None:
        raise ValueError(
            "no time traces recorded; run the experiment with keep_traces=True"
        )
    traces = np.asarray(result.traces)
    if not 0 <= case < traces.shape[0]:
        raise ValueError(f"case {case} is outside the sweep of {traces.shape[0]} points")
    times = np.asarray(result.time_points)
    if times.ndim > 1:
        times = times[case]
    ax = _axes(ax)
    ax.plot(times, np.abs(traces[case][:, level]) ** 2, lw=1.2)
    ax.set_xlabel("time (ns)")
    ax.set_ylabel(f"population |{level}\u27e9")
    ax.set_title(f"{result.name} (sweep = {float(result.sweep[case]):.6g})")
    return ax


def plot_rabi(
    result: ExperimentResult,
    level: int = 1,
    *,
    ax: Any = None,
    fit: bool = True,
) -> Any:
    """Rabi oscillation with the fitted period overlaid."""
    ax = _axes(ax)
    ax.plot(result.sweep, _population(result, level), "o", ms=4, label="data")
    if fit:
        fitted = result.fit(level)
        dense = np.linspace(float(result.sweep.min()), float(result.sweep.max()), 400)
        ax.plot(
            dense,
            fitted["model"](dense, *fitted["popt"]),
            "--",
            lw=1.2,
            label=f"fit: period {fitted['period']:.4g}",
        )
    ax.set_xlabel(result.sweep_name or "sweep")
    ax.set_ylabel(f"population |{level}\u27e9")
    ax.set_title("Rabi")
    ax.legend()
    return ax


def plot_ramsey(
    result: ExperimentResult,
    level: int = 1,
    *,
    ax: Any = None,
    fit_envelope: bool = True,
) -> Any:
    """Ramsey fringe, with the fitted damped-cosine envelope overlaid."""
    from .results import fit_ramsey_frequency, fit_t2_envelope

    ax = _axes(ax)
    x = np.asarray(result.sweep, dtype=float)
    y = _population(result, level)
    ax.plot(x, y, "o", ms=3.5, label="data")
    if fit_envelope:
        fringe = fit_ramsey_frequency(x, y)
        damped = fit_t2_envelope(x, y, fringe_period=fringe["period"])
        dense = np.linspace(float(x.min()), float(x.max()), 600)
        ax.plot(dense, damped["model"](dense, *damped["popt"]), "--", lw=1.1,
                label=f"T2 = {damped['t2']:.4g} ns")
        ax.legend()
    ax.set_xlabel(result.sweep_name or "delay (ns)")
    ax.set_ylabel(f"population |{level}\u27e9")
    ax.set_title("Ramsey")
    return ax


def plot_spectroscopy(
    result: ExperimentResult,
    level: int = 1,
    *,
    ax: Any = None,
    mark_peak: bool = True,
) -> Any:
    """Drive-frequency sweep with the resonant peak marked."""
    ax = _axes(ax)
    x = np.asarray(result.sweep, dtype=float)
    y = _population(result, level)
    ax.plot(x, y, "o-", ms=3.5)
    if mark_peak and y.size:
        peak = int(np.argmax(y))
        ax.axvline(x[peak], ls=":", lw=1, color="C1",
                   label=f"peak {x[peak]:.6g}")
        ax.legend()
    ax.set_xlabel(result.sweep_name or "drive frequency (GHz)")
    ax.set_ylabel(f"population |{level}\u27e9")
    ax.set_title("Spectroscopy")
    return ax


def plot_heatmap(
    result: ExperimentResult,
    level: int = 1,
    *,
    ax: Any = None,
) -> Any:
    """``(sweep, time)`` map of one level's population."""
    if result.traces is None:
        raise ValueError(
            "no time traces recorded; run the experiment with keep_traces=True"
        )
    traces = np.asarray(result.traces)
    times = np.asarray(result.time_points)
    if times.ndim > 1:
        times = times[0]
    image = np.abs(traces[:, :, level]) ** 2
    ax = _axes(ax, figsize=(6.0, 3.5))
    mesh = ax.pcolormesh(times, np.asarray(result.sweep, dtype=float), image,
                         shading="auto")
    ax.figure.colorbar(mesh, ax=ax, label=f"population |{level}\u27e9")
    ax.set_xlabel("time (ns)")
    ax.set_ylabel(result.sweep_name or "sweep")
    ax.set_title(f"{result.name} map")
    return ax
