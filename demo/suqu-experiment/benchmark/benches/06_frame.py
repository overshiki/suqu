"""06 - rotating frame versus lab frame for the same physics.

Purpose: the headline result. In the lab frame the carrier must be sampled at
many points per period (linear interpolation of the drive), so a rotation that
costs ~200 samples in the rotating frame needs thousands in the lab frame --
measured ~20x. Same physical rotation either way.
"""

from __future__ import annotations

from _bench import Bench, transmon
from _harness import Case


class Frames(Bench):
    """The same pi-pulse, solved in the rotating frame and in the lab frame."""

    default_budget_s = 60.0

    def name(self) -> str:
        return "frame choice (same pi-pulse, 2 levels)"

    def cases(self):
        # A 0.5 GHz qubit keeps the lab-frame carrier cheap enough to sample
        # finely without the benchmark dominating the report.
        from suqu_experiment import TwoLevel, ghz

        device = TwoLevel(frequency=ghz(0.5))
        amplitude = 3.141592653589793 / (2.0 * 40.0) * 2.0  # pi over 40 ns

        def run_rotating():
            from suqu_experiment import Rabi

            return Rabi(device, amplitudes=[amplitude], duration=40.0).run()

        def run_lab():
            from suqu_experiment import Rabi

            return Rabi(
                device, amplitudes=[amplitude], duration=40.0,
                frame="lab", dt=0.01,
            ).run()

        yield Case("rotating frame", run_rotating, {"n_cases": 1})
        yield Case("lab frame (dt=0.01 ns)", run_lab, {"n_cases": 1})


BENCH = Frames()
