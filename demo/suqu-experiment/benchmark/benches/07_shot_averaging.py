"""07 - cost of shot-averaged quasi-static noise.

Purpose: each shot is a *separate engine call* (the noise offset changes per
shot), so this is the one bench whose cost can blow up without warning.
Measured ~56 ms per shot, linear in the shot count. The runner's budget keeps
the largest ladder from dominating.
"""

from __future__ import annotations

from _bench import Bench, transmon
from _harness import Case

#: Shot counts; the budget trims the tail.
SHOTS = (1, 10, 50, 200)


class ShotAveraging(Bench):
    """Ramsey under quasi-static noise, varying how many shots are averaged."""

    default_budget_s = 60.0

    def name(self) -> str:
        return "shot averaging (quasi-static noise, 13 delays)"

    def cases(self):
        device = transmon()
        delays = [50.0 * i for i in range(13)]
        for shots in SHOTS:

            def run(shots=shots):
                from suqu_experiment import Ramsey, ghz

                return Ramsey(
                    device, delays=delays, pulse_duration=20.0, dt=10.0,
                    shots=shots, quasi_static_ghz=0.001, seed=0,
                    detuning=ghz(0.002),
                ).run()

            yield Case(f"{shots} shot(s)", run, {"n_cases": 13, "shots": shots})


BENCH = ShotAveraging()
