"""Recover a detuning and T2 from a Ramsey fringe.

Two pi/2 pulses separated by a delay ``tau``, with the second pulse's frame
detuned by ``Delta`` from the qubit, leave the qubit at
``(1 + cos(2*pi*Delta*tau)) / 2``; decoherence multiplies the fringe by
``exp(-tau/T2)``.  So the fringe period is ``1/Delta`` and the envelope decay
is ``T2`` -- both are measurable from the same sweep.

The script scans the delay, fits the fringe with
:func:`suqu_experiment.fit_ramsey_frequency`, fits the decaying envelope with
:func:`suqu_experiment.fit_t2_envelope`, and reports the recovered detuning
next to the one it asked the engine for.

Run it from the repository root::

    python3 demo/suqu-experiment/scripts/ramsey_scan.py

The figure shows the measured population, the fitted decaying fringe, and the
+-exp(-tau/T2) envelope.
"""

from __future__ import annotations

import sys
from typing import Any, Sequence

import numpy as np

from _common import cli, parse_args, save_figure, summary_table, sx

#: Frame detuning applied to the second pi/2 pulse: 5 MHz, in 2*pi*GHz.
DETUNING_2PI_GHZ = 2.0 * np.pi * 5.0e-3

#: Requested coherence times of the demo device, in ns.
T1_NS = 4000.0
T2_NS = 1200.0

#: Delay range, in ns.
DELAY_MIN_NS = 4.0
DELAY_MAX_NS = 600.0

TWO_PI = 2.0 * np.pi


def device() -> "sx.Transmon":
    """The demo transmon, given a finite T1 and T2 so the envelope has a scale."""
    return sx.Transmon(
        ec=sx.ghz(0.22),
        ej=sx.ghz(15.0),
        levels=3,
        t1_ns=T1_NS,
        t2_ns=T2_NS,
    )


def measure(
    dev: "sx.Device",
    points: int,
    *,
    detuning_2pi_ghz: float = DETUNING_2PI_GHZ,
    delay_max_ns: float = DELAY_MAX_NS,
) -> dict[str, Any]:
    """Run the Ramsey sweep and return the fitted detuning and T2."""
    delays = np.linspace(DELAY_MIN_NS, delay_max_ns, points)
    result = sx.Ramsey(dev, delays=delays, detuning=detuning_2pi_ghz).run()
    population = np.asarray(result.population(1), dtype=float)
    fringe = sx.fit_ramsey_frequency(
        result.sweep, population, detuning_guess=detuning_2pi_ghz / TWO_PI
    )
    envelope = sx.fit_t2_envelope(result.sweep, population, fringe_period=fringe["period"])
    return {
        "result": result,
        "population": population,
        "fringe": fringe,
        "envelope": envelope,
        "detuning_mhz": float(fringe["detuning"]) * 1.0e3,
        "requested_mhz": float(detuning_2pi_ghz / TWO_PI) * 1.0e3,
        "period_ns": float(fringe["period"]),
        "t2_ns": float(envelope["t2"]),
        "r_squared": float(envelope["r_squared"]),
    }


def figure(measured: dict[str, Any]) -> "Figure":
    """Population against delay, with the fitted fringe and its envelope."""
    import matplotlib.pyplot as plt

    result = measured["result"]
    x = np.asarray(result.sweep, dtype=float)
    dense = np.linspace(x[0], x[-1], 800)
    envelope = measured["envelope"]
    curve = envelope["model"](dense, *envelope["popt"])

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(x, measured["population"], "o", color="C0", ms=5, label="measured P(|1>)")
    ax.plot(dense, curve, "-", color="C0", lw=1.2, label="fitted decaying fringe")
    centre = envelope["offset"]
    decay = abs(envelope["amplitude"]) * np.exp(-dense / envelope["t2"])
    ax.plot(dense, centre + decay, "--", color="C1", lw=1.0, label="+-exp(-tau/T2) envelope")
    ax.plot(dense, centre - decay, "--", color="C1", lw=1.0)

    ax.set_xlabel(result.sweep_name)
    ax.set_ylabel("P(|1>)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(x[0], x[-1])
    ax.set_title(
        f"Ramsey: {measured['detuning_mhz']:.4f} MHz detuning "
        f"(requested {measured['requested_mhz']:.4f} MHz), T2 {measured['t2_ns']:.0f} ns",
        fontsize=10,
    )
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    return fig


@cli
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(
        argv,
        __doc__,
        points=41,
        points_help="free-evolution delays to sample",
        epilog="The fringe period is 1/Delta, so the recovered detuning is 1e3/period MHz.",
    )
    dev = device()
    measured = measure(dev, args.points)

    fig = figure(measured)
    path = save_figure(fig, args.out, "ramsey_scan")

    summary_table(
        [
            ("f01", f"{dev.f01.ghz:.4f} GHz"),
            ("requested detuning", f"{measured['requested_mhz']:.4f} MHz"),
            ("recovered detuning", f"{measured['detuning_mhz']:.4f} MHz"),
            ("fringe period", f"{measured['period_ns']:.3f} ns"),
            ("T2 fit", f"{measured['t2_ns']:.1f} ns"),
            ("T2 requested", f"{T2_NS:.1f} ns"),
            ("r_squared", f"{measured['r_squared']:.6f}"),
        ],
        title=f"Ramsey fringe ({args.points} delays)",
    )
    print(f"figure: {path}")
    return {
        "detuning_mhz": measured["detuning_mhz"],
        "requested_mhz": measured["requested_mhz"],
        "t2_ns": measured["t2_ns"],
        "r_squared": measured["r_squared"],
        "figure": str(path),
    }


if __name__ == "__main__":
    _outcome = main()
    sys.exit(_outcome if isinstance(_outcome, int) else 0)
