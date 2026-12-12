"""Shared pytest fixtures: devices and a skip marker for missing binaries."""

from __future__ import annotations

import pytest

import suqu_experiment as sx
from suqu_experiment.run import EngineNotFound


@pytest.fixture(scope="session")
def two_level() -> sx.TwoLevel:
    """Ideal two-level system at 5 GHz with a unit coupling drive."""
    return sx.TwoLevel(frequency=sx.ghz(5.0))


@pytest.fixture(scope="session")
def transmon() -> sx.Transmon:
    """A 3-level transmon with the demo's default parameters."""
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)


@pytest.fixture(scope="session", autouse=True)
def _require_engine() -> None:
    """Skip the whole engine-backed suite with a clear message if not installed."""
    try:
        sx.Engine()
    except EngineNotFound as exc:  # pragma: no cover - environment dependent
        pytest.skip(str(exc), allow_module_level=True)

@pytest.fixture(scope="session")
def relaxing_transmon() -> sx.Transmon:
    """A 3-level transmon with a known 1 us relaxation time."""
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t1_ns=1000.0)
