"""Dispersive shift of a readout resonator against the qubit-resonator detuning.

A resonator coupled to a qubit at ``g`` and detuned by ``Delta`` from the qubit
frequency shifts by ``+chi`` when the qubit is in |0> and by ``-chi`` when it
is in |1>.  Second-order perturbation theory gives the textbook value

    chi = g^2 * alpha / (Delta * (Delta + alpha))

with ``alpha`` the transmon anharmonicity, while the naive two-level estimate
``g^2 / Delta`` ignores the 1->2 transition and is wrong by an order of
magnitude here.

The script builds the two-mode model itself, because ``suqu_experiment`` has no
resonator: the transmon is replaced by its anharmonic ladder (its exact level
energies, with the ladder operator as the coupling), the resonator is a
truncated Fock oscillator, and the coupling is the number-conserving
``g (a_q^+ a_r + a_q a_r^+)``.  Dressed states are labelled by their overlap
with the bare states, and

    chi = ((E(1,1) - E(1,0)) - (E(0,1) - E(0,0))) / 2

i.e. half the qubit-state splitting of the resonator frequency -- the
convention in which the formula above is written.

Run it from the repository root::

    python3 demo/suqu-experiment/scripts/dispersive_shift.py

The figure shows |chi| against the detuning (log scale, exact next to both
estimates) and the ratio exact/formula, which is the honest measure of how far
the truncation can be trusted.
"""

from __future__ import annotations

import sys
from typing import Any, Sequence

import numpy as np

from _common import cli, label_dressed, parse_args, save_figure, summary_table, sx

TWO_PI = 2.0 * np.pi

#: Transmon levels kept in the two-mode model (levels >= 6 for a converged f01
#: and anharmonicity; see ``docs/known-differences.md``).
NQ = 6

#: Resonator levels kept in the two-mode model.
NC = 6

#: Qubit-resonator coupling, in GHz.
G_GHZ = 0.05

#: Detuning sweep, in GHz.  Negative detuning is the readout case (resonator
#: above the qubit); the sweep stops short of the two resonances at Delta = 0
#: and Delta = -alpha, where the perturbative expansion has nothing to say, and
#: it stops at -0.6 GHz because closer in the next order of the expansion
#: starts to matter and the formula stops tracking the dressed states.
DELTA_MIN_GHZ = -2.4
DELTA_MAX_GHZ = -0.6


def device() -> "sx.Transmon":
    """The demo transmon, truncated at the level where its spectrum converges."""
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=NQ)


def ladder(n: int) -> np.ndarray:
    """Lowering operator of an ``n``-level oscillator, with the usual sqrt(k)."""
    return np.diag(np.sqrt(np.arange(1, n, dtype=float)), k=1).astype(complex)


def two_mode_hamiltonian(
    dev: "sx.Device",
    delta_ghz: float,
    *,
    nc: int = NC,
    coupling_ghz: float = G_GHZ,
) -> np.ndarray:
    """Bare two-mode Hamiltonian, in GHz, at qubit-resonator detuning ``delta``."""
    nq = dev.levels
    energies = np.asarray(dev.eigenvalues_2pi_ghz(), dtype=float) / TWO_PI
    resonator = dev.f01.ghz - delta_ghz
    qubit = np.kron(np.diag(energies), np.eye(nc))
    cavity = np.kron(np.eye(nq), np.diag(resonator * np.arange(nc)))
    aq = ladder(nq)
    ar = ladder(nc)
    exchange = np.kron(aq.conj().T, ar) + np.kron(aq, ar.conj().T)
    return qubit + cavity + coupling_ghz * exchange


def cavity_shift_mhz(hamiltonian: np.ndarray, *, nc: int = NC) -> float:
    """``chi`` in MHz: half the resonator's qubit-state-dependent frequency split."""
    values, vectors = sx.eigen_decomposition(hamiltonian)
    position = {
        bare: column for column, bare in enumerate(label_dressed(vectors))
    }

    def energy(qubit_level: int, photon_number: int) -> float:
        return float(values[position[qubit_level * nc + photon_number]])

    excited = (energy(1, 1) - energy(1, 0)) - (energy(0, 1) - energy(0, 0))
    return 0.5 * excited * 1.0e3


def formula_mhz(delta_ghz: float, alpha_ghz: float, g_ghz: float = G_GHZ) -> float:
    """``g^2 alpha / (Delta (Delta + alpha))``, in MHz."""
    return g_ghz**2 * alpha_ghz / (delta_ghz * (delta_ghz + alpha_ghz)) * 1.0e3


def naive_mhz(delta_ghz: float, g_ghz: float = G_GHZ) -> float:
    """The two-level estimate ``g^2 / Delta``, in MHz."""
    return g_ghz**2 / delta_ghz * 1.0e3


def measure(dev: "sx.Device", points: int) -> dict[str, Any]:
    """Sweep the detuning and compare the dressed-state shift with the formula."""
    alpha = dev.anharmonicity.ghz
    deltas = np.linspace(DELTA_MIN_GHZ, DELTA_MAX_GHZ, points)
    chi = np.array([cavity_shift_mhz(two_mode_hamiltonian(dev, d)) for d in deltas])
    formula = np.array([formula_mhz(d, alpha) for d in deltas])
    naive = np.array([naive_mhz(d) for d in deltas])
    ratio = chi / formula
    return {
        "delta_ghz": deltas,
        "chi_mhz": chi,
        "formula_mhz": formula,
        "naive_mhz": naive,
        "ratio": ratio,
        "alpha_ghz": alpha,
        "worst_relative": float(np.max(np.abs(ratio - 1.0))),
    }


def figure(measured: dict[str, Any]) -> "Figure":
    """``|chi|`` against detuning, and the ratio to the perturbative formula."""
    import matplotlib.pyplot as plt

    deltas = measured["delta_ghz"]
    fig, (ax, ax_ratio) = plt.subplots(1, 2, figsize=(10.0, 4.2))

    ax.semilogy(
        deltas, np.abs(measured["chi_mhz"]), "o-", color="C0", ms=5, lw=1.2,
        label="dressed states (exact)",
    )
    ax.semilogy(
        deltas, np.abs(measured["formula_mhz"]), "--", color="C3", lw=1.2,
        label=r"$g^2\alpha/[\Delta(\Delta+\alpha)]$",
    )
    ax.semilogy(
        deltas, np.abs(measured["naive_mhz"]), ":", color="0.4", lw=1.2,
        label=r"$g^2/\Delta$ (two-level)",
    )
    ax.set_xlabel("qubit - resonator detuning Delta (GHz)")
    ax.set_ylabel("|chi| (MHz)")
    ax.set_title("Dispersive shift, g = 0.05 GHz", fontsize=10)
    ax.legend(loc="best", fontsize=8, frameon=False)
    ax.grid(alpha=0.25, which="both")

    ax_ratio.axhline(1.0, color="0.5", lw=1.0, ls="--")
    ax_ratio.plot(deltas, measured["ratio"], "o-", color="C0", ms=5, lw=1.2)
    ax_ratio.set_xlabel("qubit - resonator detuning Delta (GHz)")
    ax_ratio.set_ylabel("exact / formula")
    ax_ratio.set_title("How far the formula is from the model", fontsize=10)
    ax_ratio.grid(alpha=0.25)

    return fig


@cli
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(
        argv,
        __doc__,
        points=21,
        points_help="detunings to sample between -2.4 and -0.6 GHz",
    )
    dev = device()
    measured = measure(dev, args.points)

    fig = figure(measured)
    path = save_figure(fig, args.out, "dispersive_shift")

    deltas = measured["delta_ghz"]
    wide, close = int(np.argmin(deltas)), int(np.argmax(deltas))
    summary_table(
        [
            ("f01", f"{dev.f01.ghz:.4f} GHz"),
            ("anharmonicity", f"{measured['alpha_ghz'] * 1.0e3:.4f} MHz"),
            ("coupling g", f"{G_GHZ * 1.0e3:.1f} MHz"),
            ("levels (qubit, resonator)", f"{dev.levels}, {NC}"),
            (f"chi at Delta={deltas[wide]:+.2f} GHz", f"{measured['chi_mhz'][wide]:.6f} MHz"),
            (f"formula at Delta={deltas[wide]:+.2f} GHz", f"{measured['formula_mhz'][wide]:.6f} MHz"),
            (f"chi at Delta={deltas[close]:+.2f} GHz", f"{measured['chi_mhz'][close]:.6f} MHz"),
            (f"formula at Delta={deltas[close]:+.2f} GHz", f"{measured['formula_mhz'][close]:.6f} MHz"),
            ("worst |exact/formula - 1|", f"{100.0 * measured['worst_relative']:.2f} %"),
        ],
        title=f"dispersive shift ({args.points} detunings)",
    )
    print(f"figure: {path}")
    return {
        "delta_ghz": measured["delta_ghz"],
        "chi_mhz": measured["chi_mhz"],
        "formula_mhz": measured["formula_mhz"],
        "naive_mhz": measured["naive_mhz"],
        "ratio": measured["ratio"],
        "worst_relative": measured["worst_relative"],
        "figure": str(path),
    }


if __name__ == "__main__":
    _outcome = main()
    sys.exit(_outcome if isinstance(_outcome, int) else 0)
