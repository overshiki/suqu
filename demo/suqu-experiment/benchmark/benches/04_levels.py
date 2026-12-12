"""04 - cost versus Hilbert-space size on a single transmon.

Purpose: single-qubit `levels` only changes the matrix side modestly
(2..16 levels stays well under a second), which is a genuine selling point
compared with a multi-qubit ladder. Reports the dimension for context.
"""

from __future__ import annotations

from _bench import Bench, transmon
from _harness import Case

#: Transmon truncation levels to sweep.
LEVELS = (2, 3, 5, 8, 12, 16)


class Levels(Bench):
    """Rabi at fixed sweep size, varying the transmon truncation."""

    default_budget_s = 40.0

    def name(self) -> str:
        return "Hilbert size (transmon levels, 9 Rabi amplitudes)"

    def cases(self):
        amplitudes = [0.05 + 0.4 * i / 8 for i in range(9)]
        for levels in LEVELS:
            device = transmon(levels=levels)

            def run(device=device):
                from suqu_experiment import Rabi

                return Rabi(device, amplitudes=amplitudes, duration=100.0).run()

            yield Case(
                f"{levels} levels (dim {levels})",
                run,
                {"n_cases": 9, "n_times": 201, "dim": levels},
            )


BENCH = Levels()
