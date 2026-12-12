"""The circuit-derived path: device -> elements -> ``suquc`` -> Hamiltonian."""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment.circuit import CircuitError, circuit_from_terms, compiler_hamiltonian

EC, EJ, EL = 0.22, 15.0, 1e-6  # 2*pi*GHz, i.e. Frequency(...) for the device


def test_elements_invert_the_compiler_relations() -> None:
    """Capacitance/resistance/inductance must be positive and self-consistent."""
    circuit = circuit_from_terms(EC, EJ, EL)
    assert circuit["structure_index"] == [1]
    assert circuit["capacitance"][0][0] > 0.0
    assert circuit["resistance"][0][0] > 0.0
    assert circuit["inductance"][0][0] > 0.0


@pytest.mark.parametrize("name,value", [("ec", 0.0), ("ej", -1.0), ("el", 0.0)])
def test_non_positive_terms_are_rejected(name: str, value: float) -> None:
    terms = {"ec": EC, "ej": EJ, "el": EL, name: value}
    with pytest.raises(ValueError, match="positive and finite"):
        circuit_from_terms(terms["ec"], terms["ej"], terms["el"])


def test_compiler_reproduces_the_derived_energies() -> None:
    """The compiler must recover Ec/Ej/El from the inverted elements.

    This checks the *inverse mapping* independently of the Hamiltonian: if the
    round trip were wrong the energies would be off even if both sides used the
    same (wrong) convention.
    """
    import subprocess
    import tempfile
    from pathlib import Path

    from suqu_experiment.ir import decode_matrix
    from suqu_experiment.run import Engine, find_compiler

    circuit = circuit_from_terms(EC, EJ, EL)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "c.json").write_text(__import__("json").dumps(circuit))
        (directory / "empty.json").write_text("{}")
        subprocess.run(
            [str(find_compiler()), str(directory / "c.json"),
             "--patch", str(directory / "empty.json"), "-o", str(directory / "p.json")],
            check=True, capture_output=True,
        )
        program = __import__("json").loads((directory / "p.json").read_text())
    values = Engine().run(program).values
    np.testing.assert_allclose(
        decode_matrix(values["ec_2pi_GHz"]).real, [[EC]], rtol=1e-12
    )
    np.testing.assert_allclose(
        decode_matrix(values["el_2pi_GHz"]).real, [[EL]], rtol=1e-9
    )
    np.testing.assert_allclose(
        decode_matrix(values["ej0_2pi_GHz"]).real, [[EJ]], rtol=1e-12
    )


def test_compiler_hamiltonian_matches_the_device() -> None:
    """The whole point: suquc's Hamiltonian equals the hand-built device's.

    Note the unit subtlety -- ``circuit_from_terms`` takes 2*pi*GHz, which is
    what ``Frequency(...)`` stores, whereas ``ghz(0.22)`` would be the cyclic
    value and differ by 2*pi.
    """
    compiled = compiler_hamiltonian(circuit_from_terms(EC, EJ, EL), levels=3)
    device = sx.Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL), levels=3
    ).hamiltonian_2pi_ghz()
    assert compiled.shape == device.shape == (3, 3)
    np.testing.assert_allclose(compiled, device, atol=1e-12)


def test_compiler_path_agrees_on_eigenvalues() -> None:
    compiled = compiler_hamiltonian(circuit_from_terms(EC, EJ, EL), levels=4)
    device = sx.Transmon(
        ec=sx.Frequency(EC), ej=sx.Frequency(EJ), el=sx.Frequency(EL), levels=4
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(compiled), device.eigenvalues_2pi_ghz(), atol=1e-12
    )


def test_missing_compiler_raises_a_clear_error(tmp_path) -> None:
    with pytest.raises(Exception):
        compiler_hamiltonian(circuit_from_terms(EC, EJ, EL), compiler="/nonexistent/suquc")


def test_invalid_circuit_surfaces_the_compiler_message() -> None:
    bad = circuit_from_terms(EC, EJ, EL)
    bad["resistance"] = [[-1.0]]
    with pytest.raises(CircuitError, match="suquc failed"):
        compiler_hamiltonian(bad)
