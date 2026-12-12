"""02 - cost versus the number of sweep cases in one program.

Purpose: show that a whole calibration sweep is batched into a single engine
call, so cost grows *linearly* in the number of cases (not per-case process
startup). Expected: ~10 ms per case at 3 levels.
"""

from __future__ import annotations

from _bench import Bench, transmon
from _harness import Case

#: Sweep sizes; the runner trims these to whatever the budget allows.
SIZES = (5, 11, 21, 41, 81)


class SweepCases(Bench):
    """Rabi amplitude sweep, varying only how many amplitudes are solved."""

    default_budget_s = 40.0

    def name(self) -> str:
        return "sweep size (Rabi amplitudes, one engine call)"

    def cases(self):
        device = transmon()
        for size in SIZES:
            amplitudes = [0.05 + 0.4 * i / max(size - 1, 1) for i in range(size)]

            def run(amplitudes=amplitudes, size=size):
                from suqu_experiment import Rabi

                return Rabi(device, amplitudes=amplitudes, duration=100.0).run()

            # duration 100 ns at the default dt=0.5 ns gives 201 output points.
            yield Case(
                f"{size} amplitudes",
                run,
                {"n_cases": size, "n_times": 201},
            )


BENCH = SweepCases()
