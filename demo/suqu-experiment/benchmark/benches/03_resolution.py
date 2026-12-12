"""03 - cost versus output resolution.

Purpose: expose the engine's fixed 200 RK4 substeps *per output interval*.
Finer output grids cost proportionally more, so the honest unit is
"cost per output point" (reported in the table), not "cost per experiment".
"""

from __future__ import annotations

from _bench import Bench, transmon
from _harness import Case

#: Time steps (ns) and the output-point counts they imply for 100 ns.
STEPS = (20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.25)


class Resolution(Bench):
    """Rabi at fixed amplitude count, varying the integrator output step."""

    default_budget_s = 40.0

    def name(self) -> str:
        return "output resolution (dt, 9 Rabi amplitudes)"

    def cases(self):
        device = transmon()
        amplitudes = [0.05 + 0.4 * i / 8 for i in range(9)]
        for dt in STEPS:
            points = int(round(100.0 / dt)) + 1

            def run(dt=dt):
                from suqu_experiment import Rabi

                return Rabi(device, amplitudes=amplitudes, duration=100.0, dt=dt).run()

            yield Case(
                f"dt={dt:g} ns ({points} pts)",
                run,
                {"n_cases": 9, "n_times": points},
            )


BENCH = Resolution()
