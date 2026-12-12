"""05 - closed (ket) versus open (density matrix) evolution, same sweep.

Purpose: explain why decoherence experiments cost more. An open-system run
integrates rho (dim^2 entries) instead of psi (dim), so it is expected to be
several times slower -- measured ~7x at 3 levels. Readers otherwise assume the
Lindblad code itself is slow.
"""

from __future__ import annotations

from _bench import Bench, transmon
from _harness import Case


class ClosedVsOpen(Bench):
    """Identical Ramsey-like sweep, with and without collapse operators."""

    default_budget_s = 30.0

    def name(self) -> str:
        return "closed vs open system (13 delays, dim 3)"

    def cases(self):
        delays = [200.0 * i / 12 for i in range(13)]
        closed = transmon()
        opened = transmon(t2_ns=1000.0)

        def run_closed():
            from suqu_experiment import Ramsey

            return Ramsey(closed, delays=delays, pulse_duration=20.0, dt=4.0).run()

        def run_open():
            from suqu_experiment import Ramsey

            return Ramsey(
                opened, delays=delays, pulse_duration=20.0, dt=4.0,
                detuning=__import__("suqu_experiment").ghz(0.002),
            ).run()

        yield Case("ket evolution (no collapse)", run_closed, {"n_cases": 13})
        yield Case("density matrix (collapse ops)", run_open, {"n_cases": 13})


BENCH = ClosedVsOpen()
