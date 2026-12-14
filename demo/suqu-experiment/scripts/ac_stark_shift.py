"""AC Stark shift of a transmon transition driven by a tone at a fixed detuning.

Drive the qubit with amplitude ``A`` at frequency ``omega_p`` and the transition
moves by the AC Stark shift.  In the frame rotating at ``omega_p`` the
Hamiltonian is ``diag(E_k - k omega_p) + (A/2) X``, so the shift is simply the
change of the dressed transition energy ``(E1' - E0') - Delta``; to second
order it is ``sum_k |V_1k|^2 / (eps_1 - eps_k)`` minus the same for level 0.

For a two-level system that is ``A^2 |X01|^2 / (2 Delta)``.  This transmon is
not a two-level system: with ``Delta`` positive the 1->2 transition sits at
``Delta + alpha`` (closer to the drive, because ``alpha < 0``) and pulls the
shift the other way, so the shift is *negative* for a drive below the qubit,
which the two-level estimate gets wrong in sign as well as in size.

Run it from the repository root::

    python3 demo/suqu-experiment/scripts/ac_stark_shift.py

The figure shows the shift against drive amplitude at fixed detuning and
against detuning at fixed amplitude, with the second-order and two-level
curves next to the exact one.
"""

from __future__ import annotations

import sys
from typing import Any, Sequence

import numpy as np

from _common import cli, label_dressed, parse_args, save_figure, summary_table, sx

TWO_PI = 2.0 * np.pi

#: Transmon levels kept in the rotating frame.  Six is where the spectrum
#: converges; the shift itself is carried by levels 0, 1 and 2.
NQ = 6

#: Fixed detuning for the amplitude sweep, in GHz.
DETUNING_GHZ = 1.0

#: Largest drive amplitude of the amplitude sweep, in 2*pi*GHz.
AMPLITUDE_MAX_2PI_GHZ = 0.15

#: Fixed amplitude for the detuning sweep, in 2*pi*GHz.
AMPLITUDE_2PI_GHZ = 0.05

#: Detuning range of the detuning sweep, in GHz.  The sweep stops short of the
#: 1->2 resonance at Delta = -alpha, where the shift diverges.
DETUNING_MIN_GHZ = 0.6
DETUNING_MAX_GHZ = 3.0


def device() -> "sx.Transmon":
    """The demo transmon, truncated where its spectrum converges."""
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=NQ)


def frame_hamiltonian(
    dev: "sx.Device", amplitude_2pi_ghz: float, detuning_ghz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(H, eps)`` in the frame rotating at ``omega_p = f01 - Delta``.

    ``H`` is in GHz and ``eps`` holds the bare frame energies ``E_k - k omega_p``
    that the second-order sum needs.
    """
    energies = np.asarray(dev.eigenvalues_2pi_ghz(), dtype=float) / TWO_PI
    drive = np.real(dev.quadrature_operator_eigenbasis())
    omega_p = dev.f01.ghz - detuning_ghz
    eps = energies - omega_p * np.arange(dev.levels)
    return np.diag(eps) + 0.5 * amplitude_2pi_ghz * drive, eps


def stark_shift_mhz(
    dev: "sx.Device", amplitude_2pi_ghz: float, detuning_ghz: float
) -> float:
    """Exact dressed-state AC Stark shift of the 0->1 transition, in MHz."""
    hamiltonian, _ = frame_hamiltonian(dev, amplitude_2pi_ghz, detuning_ghz)
    values, vectors = sx.eigen_decomposition(hamiltonian)
    position = {bare: column for column, bare in enumerate(label_dressed(vectors))}
    dressed = float(values[position[1]] - values[position[0]])
    return (dressed - detuning_ghz) * 1.0e3


def second_order_mhz(
    dev: "sx.Device", amplitude_2pi_ghz: float, detuning_ghz: float
) -> float:
    """Second-order (perturbative) Stark shift, in MHz."""
    _, eps = frame_hamiltonian(dev, amplitude_2pi_ghz, detuning_ghz)
    coupling = 0.5 * amplitude_2pi_ghz * np.real(dev.quadrature_operator_eigenbasis())

    def shift(level: int) -> float:
        return sum(
            abs(coupling[level, other]) ** 2 / (eps[level] - eps[other])
            for other in range(dev.levels)
            if other != level
        )

    return (shift(1) - shift(0)) * 1.0e3


def two_level_mhz(
    dev: "sx.Device", amplitude_2pi_ghz: float, detuning_ghz: float
) -> float:
    """Two-level RWA estimate ``sign(Delta)(sqrt(Delta^2 + (A X01)^2) - |Delta|)``."""
    coupling = abs(np.real(dev.quadrature_operator_eigenbasis())[0, 1])
    drive = amplitude_2pi_ghz * coupling
    split = np.hypot(detuning_ghz, drive) - abs(detuning_ghz)
    return float(np.sign(detuning_ghz) * split * 1.0e3)


def measure(dev: "sx.Device", points: int) -> dict[str, Any]:
    """Sweep amplitude at fixed detuning and detuning at fixed amplitude."""
    amplitudes = np.linspace(0.0, AMPLITUDE_MAX_2PI_GHZ, points)
    return {
        "amplitudes": amplitudes,
        "exact_amplitude": np.array(
            [stark_shift_mhz(dev, a, DETUNING_GHZ) for a in amplitudes]
        ),
        "second_amplitude": np.array(
            [second_order_mhz(dev, a, DETUNING_GHZ) for a in amplitudes]
        ),
        "two_level_amplitude": np.array(
            [two_level_mhz(dev, a, DETUNING_GHZ) for a in amplitudes]
        ),
        "detunings": np.linspace(DETUNING_MIN_GHZ, DETUNING_MAX_GHZ, points),
    }


def figure(dev: "sx.Device", measured: dict[str, Any]) -> "Figure":
    """Shift against amplitude, and against detuning on both sides of the qubit."""
    import matplotlib.pyplot as plt

    fig, (ax_amp, ax_det) = plt.subplots(1, 2, figsize=(10.0, 4.2))

    ax_amp.plot(
        measured["amplitudes"], measured["exact_amplitude"], "o", color="C0", ms=5,
        label="dressed states (exact)",
    )
    ax_amp.plot(
        measured["amplitudes"], measured["second_amplitude"], "--", color="C3", lw=1.2,
        label="second order",
    )
    ax_amp.plot(
        measured["amplitudes"], measured["two_level_amplitude"], ":", color="0.4",
        lw=1.2, label="two-level estimate",
    )
    ax_amp.set_xlabel("drive amplitude A (2" + "\u03c0\u00b7GHz)")
    ax_amp.set_ylabel("shift of f01 (MHz)")
    ax_amp.set_title(f"AC Stark shift at Delta = {DETUNING_GHZ:+.1f} GHz", fontsize=10)
    ax_amp.legend(loc="best", fontsize=8, frameon=False)
    ax_amp.grid(alpha=0.25)

    for sign, colour in ((+1.0, "C0"), (-1.0, "C1")):
        detunings = sign * measured["detunings"]
        label = "Delta > 0" if sign > 0 else "Delta < 0"
        ax_det.plot(
            detunings,
            [stark_shift_mhz(dev, AMPLITUDE_2PI_GHZ, d) for d in detunings],
            "o", color=colour, ms=4, label=f"exact, {label}",
        )
        ax_det.plot(
            detunings,
            [second_order_mhz(dev, AMPLITUDE_2PI_GHZ, d) for d in detunings],
            "-", color=colour, lw=1.0,
        )
        ax_det.plot(
            detunings,
            [two_level_mhz(dev, AMPLITUDE_2PI_GHZ, d) for d in detunings],
            ":", color=colour, lw=1.0,
        )
    ax_det.set_xlabel("drive detuning Delta (GHz)")
    ax_det.set_ylabel("shift of f01 (MHz)")
    ax_det.set_title(
        f"versus detuning at A = {AMPLITUDE_2PI_GHZ} (2" + "\u03c0\u00b7GHz)", fontsize=10
    )
    ax_det.legend(loc="best", fontsize=8, frameon=False)
    ax_det.grid(alpha=0.25)

    return fig


@cli
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(
        argv,
        __doc__,
        points=15,
        points_help="amplitudes and detunings to sample",
        epilog="The 1->2 resonance sits at Delta = -alpha; the detuning sweep stops before it.",
    )
    dev = device()
    measured = measure(dev, args.points)

    fig = figure(dev, measured)
    path = save_figure(fig, args.out, "ac_stark_shift")

    exact = stark_shift_mhz(dev, AMPLITUDE_2PI_GHZ, DETUNING_GHZ)
    second = second_order_mhz(dev, AMPLITUDE_2PI_GHZ, DETUNING_GHZ)
    two_level = two_level_mhz(dev, AMPLITUDE_2PI_GHZ, DETUNING_GHZ)
    worst = float(np.max(np.abs(measured["second_amplitude"] - measured["exact_amplitude"])))
    scale = float(np.max(np.abs(measured["exact_amplitude"]))) or 1.0

    summary_table(
        [
            ("f01", f"{dev.f01.ghz:.4f} GHz"),
            ("anharmonicity", f"{dev.anharmonicity.ghz * 1.0e3:.4f} MHz"),
            ("levels", str(dev.levels)),
            ("detuning", f"{DETUNING_GHZ:+.2f} GHz"),
            ("amplitude", f"{AMPLITUDE_2PI_GHZ} (2\u03c0\u00b7GHz)"),
            ("shift, exact", f"{exact:+.6f} MHz"),
            ("shift, second order", f"{second:+.6f} MHz"),
            ("shift, two-level estimate", f"{two_level:+.6f} MHz"),
            ("worst |second - exact| over the sweep", f"{100.0 * worst / scale:.3f} %"),
        ],
        title=f"AC Stark shift ({args.points} points per sweep)",
    )
    print(f"figure: {path}")
    return {
        "shift_mhz": exact,
        "second_order_mhz": second,
        "two_level_mhz": two_level,
        "worst_relative": worst / scale,
        "figure": str(path),
    }


if __name__ == "__main__":
    _outcome = main()
    sys.exit(_outcome if isinstance(_outcome, int) else 0)
