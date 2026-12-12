"""Shared pieces for the individual benchmark scripts.

Each bench module exposes ``BENCH``: an instance of :class:`Bench` (or any
object with the same three methods), which ``run_benchmarks.py`` discovers.
The important rule is that a bench only *describes* work — it never prints or
writes files itself, so the runner can apply warmup, repetition and budgeting
uniformly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from _harness import Case

#: A reference transmon used by most benches: f01 = 4.9295 GHz, alpha = -0.202 GHz.
EC_GHZ = 0.22
EJ_GHZ = 15.0
LEVELS = 3
#: Pulse length (ns) used whenever a bench needs a pi/2 rotation.
PULSE_NS = 20.0
#: A sweep size small enough that 3 repetitions stay quick.
SMALL_CASES = 9


class Bench:
    """Base class: subclasses implement ``cases()`` and optionally ``budget_s``."""

    #: Seconds of wall time this bench is allowed before it stops adding cases.
    default_budget_s: float = 30.0

    def name(self) -> str:
        return type(self).__name__

    def budget_s(self) -> float:
        return self.default_budget_s

    def cases(self) -> Iterator[Case]:  # pragma: no cover - abstract
        raise NotImplementedError


def transmon(levels: int = LEVELS, **kwargs: Any):
    """A transmon with the demo's reference parameters, built with ``ghz()``.

    ``ghz()`` is the *cyclic* GHz constructor: ``Frequency(0.22)`` would be
    2*pi*GHz and silently build a device 6.28x off (see the demo README).
    """
    from suqu_experiment import Transmon, ghz

    return Transmon(ec=ghz(EC_GHZ), ej=ghz(EJ_GHZ), levels=levels, **kwargs)


def demo_root() -> Path:
    """The ``demo/suqu-experiment`` directory (benchmarks live one level below)."""
    return Path(__file__).resolve().parents[1]
