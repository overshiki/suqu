"""Find the pi-pulse amplitude from a Rabi oscillation.

A drive of amplitude ``A`` held for a fixed duration ``T`` rotates the qubit by
``theta = |X01| * A * T`` radians, so the population of |1> traces
``sin^2(theta/2)`` in ``A`` and completes one full oscillation -- one pi
rotation -- at ``A_pi = pi / (|X01| * T)``.  The script sweeps the amplitude,
fits the sinusoid that :func:`suqu_experiment.fit_rabi_period` defines, and
reports ``A_pi = period / 2`` next to the analytic value taken from the drive
operator, so the fit is checked against the algebra rather than against itself.

Run it from the repository root::

    python3 demo/suqu-experiment/scripts/find_pi_amplitude_by_rabi.py

The figure shows the measured population, the fitted sinusoid, and the fitted
and analytic pi/2 and pi amplitudes.
"""

from __future__ import annotations

import sys
from typing import Any, Sequence

import numpy as np

from _common import (
    cli,
    parse_args,
    save_figure,
    summary_table,
    sx,
)

#: Drive duration, in ns.
DURATION_NS = 100.0

#: Sweep range as a multiple of the analytic pi amplitude, so the figure always
#: shows one full oscillation whatever the device parameters.
SPAN = 2.1


def device() -> "sx.Transmon":
    """The demo transmon: Ec/2pi = 0.22 GHz, Ej/2pi = 15 GHz, three levels."""
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)


def analytic_pi_amplitude(dev: "sx.Device", duration_ns: float) -> float:
    """``pi / (|X01| * T)``, in 2*pi*GHz, from the drive matrix element."""
    matrix = np.asarray(dev.drive_operator_eigenbasis(), dtype=complex)
    return float(np.pi / (abs(matrix[0, 1]) * duration_ns))


def measure(dev: "sx.Device", points: int, duration_ns: float = DURATION_NS) -> dict[str, Any]:
    """Run the Rabi sweep and return the fitted and analytic pi amplitudes."""
    expected = analytic_pi_amplitude(dev, duration_ns)
    amplitudes = np.linspace(0.0, SPAN * expected, points)
    result = sx.Rabi(dev, amplitudes=amplitudes, duration=duration_ns).run()
    population = np.asarray(result.population(1), dtype=float)
    fit = sx.fit_rabi_period(result.sweep, population, period_guess=2.0 * expected)
    fitted = abs(fit["period"]) / 2.0
    return {
        "result": result,
        "population": population,
        "fit": fit,
        "a_pi_analytic": expected,
        "a_pi_fit": float(fitted),
        "a_pi_half_fit": float(fitted / 2.0),
        "r_squared": float(fit["r_squared"]),
    }


def figure(measured: dict[str, Any], *, duration_ns: float = DURATION_NS) -> "Figure":
    """Population against drive amplitude, with the fit and the pi amplitudes."""
    import matplotlib.pyplot as plt

    result = measured["result"]
    fit = measured["fit"]
    x = np.asarray(result.sweep, dtype=float)
    dense = np.linspace(x[0], x[-1], 400)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(x, measured["population"], "o", color="C0", ms=5, label="measured P(|1>)")
    ax.plot(dense, fit["model"](dense, *fit["popt"]), "-", color="C0", lw=1.2, label="fitted sinusoid")

    a_pi = measured["a_pi_fit"]
    for value, name, colour in (
        (a_pi / 2.0, "A_pi/2", "C1"),
        (a_pi, "A_pi", "C3"),
        (measured["a_pi_analytic"], "A_pi analytic", "0.35"),
    ):
        ax.axvline(value, color=colour, ls="--", lw=1.0, label=f"{name} = {value:.5f}")

    ax.set_xlabel(result.sweep_name)
    ax.set_ylabel("P(|1>)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(x[0], x[-1])
    ax.set_title(
        f"Rabi: pi pulse in {duration_ns:g} ns  "
        f"(A_pi fit {a_pi:.5f} vs analytic {measured['a_pi_analytic']:.5f})",
        fontsize=10,
    )
    ax.legend(loc="best", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    return fig


@cli
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(
        argv,
        __doc__,
        points=25,
        points_help="Rabi amplitudes to sample",
        epilog="A_pi = period / 2 = pi / (|X01| * T); the two should agree.",
    )
    dev = device()
    measured = measure(dev, args.points)

    fig = figure(measured)
    path = save_figure(fig, args.out, "find_pi_amplitude_by_rabi")

    deviation = (measured["a_pi_fit"] - measured["a_pi_analytic"]) / measured["a_pi_analytic"]
    summary_table(
        [
            ("f01", f"{dev.f01.ghz:.4f} GHz"),
            ("|X01|", f"{abs(np.asarray(dev.drive_operator_eigenbasis())[0, 1]):.6f}"),
            ("duration", f"{DURATION_NS:g} ns"),
            ("A_pi analytic", f"{measured['a_pi_analytic']:.6f}"),
            ("A_pi fit (period/2)", f"{measured['a_pi_fit']:.6f}"),
            ("A_pi/2 fit", f"{measured['a_pi_half_fit']:.6f}"),
            ("fit vs analytic", f"{100.0 * deviation:+.3f} %"),
            ("r_squared", f"{measured['r_squared']:.6f}"),
        ],
        title=f"pi-pulse amplitude ({args.points} amplitudes)",
    )
    print(f"figure: {path}")
    return {
        "a_pi_analytic": measured["a_pi_analytic"],
        "a_pi_fit": measured["a_pi_fit"],
        "r_squared": measured["r_squared"],
        "figure": str(path),
    }


if __name__ == "__main__":
    _outcome = main()
    sys.exit(_outcome if isinstance(_outcome, int) else 0)
