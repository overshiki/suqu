"""01 - the five experiment types, each at a fixed, comparable size.

Purpose: answer "how long does one calibration measurement take?" with a
single table, so a reader can sanity-check any other number in the report.
Every experiment here does one engine call for the whole sweep.
"""

from __future__ import annotations

from _bench import SMALL_CASES, Bench, transmon
from _harness import Case

#: Delay/frequency sweep length used for every sweep-based experiment.
SWEEP = 13


class ExperimentTypes(Bench):
    """Rabi, Ramsey, T1, Echo and Spectroscopy at a small fixed size."""

    default_budget_s = 60.0

    def name(self) -> str:
        return "experiment types (1 transmon, 3 levels)"

    def cases(self):
        import numpy as np

        import suqu_experiment as sx

        device = transmon()
        closed = transmon()          # no T1/T2 => ket evolution
        open_system = transmon(t1_ns=1000.0)  # collapse ops => density matrix

        delays = sx.linspace(0.0, 600.0, SWEEP)

        def rabi():
            return sx.Rabi(device, amplitudes=sx.linspace(0.05, 0.9, SMALL_CASES),
                           duration=100.0).run()

        def ramsey():
            return sx.Ramsey(device, delays=delays, pulse_duration=20.0,
                             detuning=sx.ghz(0.002)).run()

        def t1():
            return sx.T1(open_system, delays=delays, dt=4.0).run()

        def echo():
            return sx.Echo(closed, delays=delays, pulse_duration=20.0,
                           n_pulses=1, dt=4.0).run()

        def cpmg():
            return sx.Echo(closed, delays=delays, pulse_duration=20.0,
                           n_pulses=3, dt=4.0).run()

        def spectroscopy():
            centre = device.f01.ghz
            freqs = sx.linspace(centre - 0.02, centre + 0.02, 21)
            return sx.Spectroscopy(device, frequencies=freqs, duration=100.0,
                                   amplitude=0.02, dt=1.0).run()

        # Only Rabi is timed on a uniform output grid, so only it can report a
        # meaningful per-1000-point cost: T1's duration equals its delay, so its
        # cases have different grid lengths and a shared denominator would lie.
        rabi_times = int(round(100.0 / 0.5)) + 1
        cases = {
            "Rabi (9 amplitudes)": (
                rabi, {"n_cases": SMALL_CASES, "n_times": rabi_times}),
            "Ramsey (13 delays)": (ramsey, {"n_cases": SWEEP}),
            "T1 (13 delays, Lindblad)": (t1, {"n_cases": SWEEP}),
            "Echo (13 delays, 1 pi)": (echo, {"n_cases": SWEEP}),
            "CPMG (13 delays, 3 pi)": (cpmg, {"n_cases": SWEEP}),
            "Spectroscopy (21 frequencies)": (spectroscopy, {"n_cases": 21}),
        }
        for label, (function, context) in cases.items():
            yield Case(label, function, context)


BENCH = ExperimentTypes()
