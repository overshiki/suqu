"""Parity between the compiler's parameter sweep and the program sweep."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment.circuit import circuit_from_terms
from suqu_experiment.device import Transmon
from suqu_experiment.ir import decode_matrix
from suqu_experiment.run import Engine, find_compiler

EC, EJ, EL = 0.22, 15.0, 1e-6
FLUXES = (0.0, 0.1, 0.2, 0.3)


def _compiler_sweep(fluxes) -> list[dict]:
    """Ask suquc for one Hamiltonian program per flux point."""
    circuit = circuit_from_terms(EC, EJ, EL)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "c.json").write_text(json.dumps(circuit))
        (directory / "s.json").write_text(
            json.dumps([{"flux": [[f]]} for f in fluxes])
        )
        subprocess.run(
            [str(find_compiler()), str(directory / "c.json"),
             "--sweep", str(directory / "s.json"), "-o", str(directory / "o.json")],
            check=True, capture_output=True,
        )
        return json.loads((directory / "o.json").read_text())["programs"]


def _device(flux: float) -> Transmon:
    return Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL),
        levels=3, flux=flux,
    )


def test_device_ej_follows_the_flux_cosine() -> None:
    """Ej(Phi) = Ej0*|cos(pi*Phi)| on a symmetric SQUID."""
    for flux in FLUXES:
        expected = EJ * abs(np.cos(np.pi * flux))
        assert _device(flux).ej_effective.value_2pi_ghz == pytest.approx(
            expected, rel=1e-12
        )


def test_junction_asymmetry_increases_ej_off_the_sweet_spot() -> None:
    """An asymmetric SQUID cannot be fully turned off at Phi = 0.5."""
    symmetric = Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL),
        levels=3, flux=0.5,
    )
    asymmetric = Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL),
        levels=3, flux=0.5, junc_ratio=1.2,
    )
    assert symmetric.ej_effective.value_2pi_ghz == pytest.approx(0.0, abs=1e-12)
    assert asymmetric.ej_effective.value_2pi_ghz > 1.0


def test_compiler_sweep_matches_the_device_flux_sweep() -> None:
    """The whole point: --sweep parity with sweeping the device in Python."""
    programs = _compiler_sweep(FLUXES)
    assert len(programs) == len(FLUXES)
    worst = 0.0
    for flux, program in zip(FLUXES, programs):
        compiled = decode_matrix(Engine().run(program).values["hamiltonian_2pi_GHz"])
        hand_built = _device(flux).hamiltonian_2pi_ghz()
        worst = max(worst, float(np.abs(compiled - hand_built).max()))
    assert worst < 1e-12


def test_sweep_changes_the_spectrum_monotonically() -> None:
    """Turned-off flux must lower f01 relative to the sweet spot."""
    programs = _compiler_sweep(FLUXES)
    f01 = []
    for program in programs:
        ham = decode_matrix(Engine().run(program).values["hamiltonian_2pi_GHz"])
        values = np.linalg.eigvalsh(ham)
        f01.append(float(values[1] - values[0]))
    assert f01[0] > f01[1] > f01[2] > f01[3]


def test_patch_matches_a_direct_rebuild() -> None:
    """--patch with a flux change equals building the device at that flux."""
    circuit = circuit_from_terms(EC, EJ, EL)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "c.json").write_text(json.dumps(circuit))
        (directory / "p.json").write_text(json.dumps({"flux": [[0.2]]}))
        subprocess.run(
            [str(find_compiler()), str(directory / "c.json"),
             "--patch", str(directory / "p.json"), "-o", str(directory / "o.json")],
            check=True, capture_output=True,
        )
        program = json.loads((directory / "o.json").read_text())
    compiled = decode_matrix(Engine().run(program).values["hamiltonian_2pi_GHz"])
    np.testing.assert_allclose(compiled, _device(0.2).hamiltonian_2pi_ghz(), atol=1e-12)


def test_sweep_rejects_non_flux_entries() -> None:
    circuit = circuit_from_terms(EC, EJ, EL)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "c.json").write_text(json.dumps(circuit))
        (directory / "s.json").write_text(json.dumps([{"charges": [0.1]}]))
        result = subprocess.run(
            [str(find_compiler()), str(directory / "c.json"),
             "--sweep", str(directory / "s.json"), "-o", str(directory / "o.json")],
            capture_output=True, text=True,
        )
    assert result.returncode != 0
    assert "flux" in result.stderr


def _patch_and_execute(patch: dict) -> np.ndarray:
    circuit = circuit_from_terms(EC, EJ, EL)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "c.json").write_text(json.dumps(circuit))
        (directory / "p.json").write_text(json.dumps(patch))
        subprocess.run(
            [str(find_compiler()), str(directory / "c.json"),
             "--patch", str(directory / "p.json"), "-o", str(directory / "o.json")],
            check=True, capture_output=True,
        )
        program = json.loads((directory / "o.json").read_text())
    return decode_matrix(Engine().run(program).values["hamiltonian_2pi_GHz"])


@pytest.mark.parametrize("ratio", [1.0, 1.2, 1.5])
def test_patch_junction_ratio_matches_the_device(ratio: float) -> None:
    """--patch junc_ratio parity, at a flux where asymmetry actually matters."""
    compiled = _patch_and_execute({"flux": [[0.25]], "junc_ratio": [[ratio]]})
    device = Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL),
        levels=3, flux=0.25, junc_ratio=ratio,
    )
    np.testing.assert_allclose(compiled, device.hamiltonian_2pi_ghz(), atol=1e-12)


@pytest.mark.parametrize("flux", [0.4, 0.45, 0.5])
def test_patch_large_flux_matches_the_device(flux: float) -> None:
    """Near the SQUID degeneracy Ej -> 0; the two paths must still agree."""
    compiled = _patch_and_execute({"flux": [[flux]]})
    device = Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL),
        levels=3, flux=flux,
    )
    np.testing.assert_allclose(compiled, device.hamiltonian_2pi_ghz(), atol=1e-12)


def test_ej_vanishes_at_half_flux_for_a_symmetric_squid() -> None:
    device = Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL),
        levels=3, flux=0.5,
    )
    assert device.ej_effective.value_2pi_ghz == pytest.approx(0.0, abs=1e-12)
