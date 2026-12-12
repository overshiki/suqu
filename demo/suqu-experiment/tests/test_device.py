"""Device-model tests: reproduce the reference transmon from the Suqu fixtures.

These are analytic/spec-level checks (no engine needed).
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx

# From tests/fixtures/p3_spectrum.json in the parent project (grounded transmon,
# flux 0.125, trunc_ener_level 3). Verified independently with SciPy there.
EC_2PI_GHZ = 1.521334253617467
EJ_2PI_GHZ = 80.78685012873866
EL_2PI_GHZ = 1.0270642412695215e-26
F01_GHZ = 4.762644473742975
ANHARMONICITY_GHZ = -0.21977297130109008
HAMILTONIAN = np.array(
    [
        [-0.3683301411234868, 0.0, -1.0252415982282135],
        [0.0, 29.538264492077186, 0.0],
        [-1.0252415982282137, 0.0, 58.06398482108363],
    ]
)


@pytest.fixture()
def reference_transmon() -> sx.Transmon:
    return sx.Transmon(
        ec=sx.Frequency(value_2pi_ghz=EC_2PI_GHZ),
        ej=sx.Frequency(value_2pi_ghz=EJ_2PI_GHZ),
        el=sx.Frequency(value_2pi_ghz=EL_2PI_GHZ),
        levels=3,
    )


def test_hamiltonian_matches_reference(reference_transmon: sx.Transmon) -> None:
    hamiltonian = reference_transmon.hamiltonian_2pi_ghz()
    assert hamiltonian.shape == (3, 3)
    assert np.max(np.abs(hamiltonian.imag)) == 0.0
    np.testing.assert_allclose(hamiltonian.real, HAMILTONIAN, rtol=0, atol=1e-12)


def test_f01_matches_reference(reference_transmon: sx.Transmon) -> None:
    assert reference_transmon.f01.ghz == pytest.approx(F01_GHZ, rel=0, abs=1e-12)


def test_anharmonicity_matches_reference(reference_transmon: sx.Transmon) -> None:
    assert reference_transmon.anharmonicity.ghz == pytest.approx(
        ANHARMONICITY_GHZ, rel=0, abs=1e-9
    )


def test_transmon_coupling_is_tridiagonal(transmon: sx.Transmon) -> None:
    """The charge drive only couples neighbouring levels in the eigenbasis."""
    coupling = transmon.drive_operator_eigenbasis()
    offdiag = coupling - np.diag(np.diag(coupling))
    far = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex)
    assert np.max(np.abs(offdiag * far)) < 1e-12
    assert abs(coupling[0, 1]) > 0.1
    assert abs(coupling[1, 2]) > 0.1


def test_two_level_is_diagonal_at_its_frequency(two_level: sx.TwoLevel) -> None:
    hamiltonian = two_level.hamiltonian_2pi_ghz()
    np.testing.assert_allclose(
        hamiltonian, np.diag([0.0, two_level.frequency.value_2pi_ghz]), atol=0
    )


def test_levels_changes_dimension() -> None:
    for levels in (2, 3, 4):
        device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=levels)
        assert device.hamiltonian_2pi_ghz().shape == (levels, levels)


def test_eigen_decomposition_pins_the_eigenvector_phases() -> None:
    """The gauge must be a property of the code, not of the LAPACK run.

    `np.linalg.eigh` fixes each eigenvector only up to a phase, and that phase
    has historically differed between otherwise identical devices (the XEB
    gauge defect).  `eigen_decomposition` is the one place the convention
    lives: the largest-|component| of every eigenvector is real and positive.
    """
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=5)
    _, vectors = device.eigenbasis()
    pivot = np.argmax(np.abs(vectors), axis=0)
    for column, row in enumerate(pivot):
        value = vectors[row, column]
        assert abs(value.imag) < 1e-12, (column, value)
        assert value.real > 0.0, (column, value)


def test_repeated_decompositions_agree_bit_for_bit() -> None:
    """Two devices that should be identical must not differ by a sign."""
    first = sx.Transmon(ec=sx.ghz(0.225), ej=sx.ghz(18.781706), levels=5)
    second = sx.Transmon(ec=sx.ghz(0.225), ej=sx.ghz(18.781706), levels=5)
    np.testing.assert_allclose(
        first.drive_operator_eigenbasis(), second.drive_operator_eigenbasis(), atol=0
    )
    # And the gauge is the same across nearby devices, which is what the old
    # bare `eigh` could not promise (it flipped on a 1 Hz change in ej).
    neighbour = sx.Transmon(ec=sx.ghz(0.225), ej=sx.ghz(18.781700), levels=5)
    assert (
        np.sign(first.drive_operator_eigenbasis()[0, 1].imag)
        == np.sign(neighbour.drive_operator_eigenbasis()[0, 1].imag)
    )


def test_engine_and_device_share_one_eigen_decomposition() -> None:
    """`Rabi._operators` must consume the device's basis, not redo `eigh`."""
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=5)
    experiment = sx.Rabi(device, amplitudes=[0.01], duration=100.0)
    frequency = device.eigenvalues_2pi_ghz()[1] - device.eigenvalues_2pi_ghz()[0]
    _, engine_drive = experiment._operators(frequency)
    np.testing.assert_allclose(
        engine_drive, device.drive_operator_eigenbasis(), atol=1e-12
    )
