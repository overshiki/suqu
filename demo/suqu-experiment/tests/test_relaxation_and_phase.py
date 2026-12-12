"""Two device capabilities pinned against analytic expectations.

* the ``|2> -> |1>`` relaxation channel, with a configurable
  ``f_decay_ratio``, so a state in the second excited level decays the way a
  transmon does rather than only ``|1> -> |0>``, and
* a per-pulse drive phase, so successive pulses can address different axes of
  the Bloch sphere (a second pi/2 after a phase shift, phase-coded gates).

Both are pinned here against analytic expectations.
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment.ir import Program, decode_matrix
from suqu_experiment.pulse import Envelope, Sequence
from suqu_experiment.run import Engine


def _transmon(**kwargs: object) -> sx.Transmon:
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, **kwargs)


# -- the |2> -> |1> relaxation channel ------------------------------------
def test_t1_emits_two_ordered_lowering_channels() -> None:
    device = _transmon(t1_ns=1000.0)
    channels = device.collapse_operators()
    assert len(channels) == 2, "a 3-level transmon needs |1>->|0> and |2>->|1>"
    # gamma_10 = 1/T1 exactly; gamma_21 = f_decay_ratio / T1.
    assert np.max(np.abs(channels[0])) ** 2 == pytest.approx(1e-3)
    assert np.max(np.abs(channels[1])) ** 2 == pytest.approx(2e-3)


def test_second_excited_state_decays_at_the_configured_ratio() -> None:
    """``|2>`` survival must be ``exp(-f*t/T1)``, not ``exp(-t/T1)``."""
    device = _transmon(t1_ns=1000.0)
    times = [0.0, 250.0, 500.0, 1000.0]
    program = Program()
    static = program.literal_matrix(np.diag(device.eigenvalues_2pi_ghz()))
    program.evolve(
        static_hamiltonian_operand=static,
        collapse_operators=device.collapse_operators(),
        time_points=times,
        initial_state=[0.0, 0.0, 1.0],
    )
    program.store("e", program.last_index)
    densities = Engine().run(program).values["e"]["densities"]
    for when, rho in zip(times, densities):
        survived = float(np.real(np.diag(decode_matrix(rho))[2]))
        assert survived == pytest.approx(np.exp(-2.0 * when / 1000.0), abs=2e-4)


def test_ground_state_is_stable_under_relaxation() -> None:
    device = _transmon(t1_ns=500.0)
    program = Program()
    static = program.literal_matrix(np.diag(device.eigenvalues_2pi_ghz()))
    program.evolve(
        static_hamiltonian_operand=static,
        collapse_operators=device.collapse_operators(),
        time_points=[0.0, 2000.0],
        initial_state=[1.0, 0.0, 0.0],
    )
    program.store("e", program.last_index)
    rho = decode_matrix(Engine().run(program).values["e"]["densities"][-1])
    assert float(np.real(np.diag(rho)[0])) == pytest.approx(1.0, abs=1e-9)


def test_decay_ratio_must_be_positive() -> None:
    with pytest.raises(ValueError, match="f_decay_ratio"):
        _transmon(t1_ns=1000.0, f_decay_ratio=0.0)


def test_two_level_devices_keep_a_single_channel() -> None:
    device = sx.TwoLevel(frequency=sx.ghz(5.0), t1_ns=1000.0)
    assert len(device.collapse_operators()) == 1


# -- per-pulse drive phase (virtual Z) ------------------------------------
def test_envelope_phase_rotates_the_drive_axis() -> None:
    for phase, expected in ((0.0, 0.5), (np.pi / 2, 0.5j), (np.pi, -0.5)):
        seq = Sequence([Envelope("constant", 20.0, amplitude=1.0, phase=phase)])
        sample = seq.samples(np.array([10.0]), 1.0, frame="rotating")[0]
        assert sample == pytest.approx(expected, abs=1e-12)


def test_successive_pulses_keep_their_own_phase() -> None:
    seq = Sequence(
        [
            Envelope("constant", 20.0, amplitude=1.0, phase=0.0),
            Envelope("constant", 20.0, amplitude=1.0, start=40.0, phase=np.pi),
        ]
    )
    first, second = seq.samples(np.array([10.0, 50.0]), 1.0, frame="rotating")
    assert first == pytest.approx(0.5, abs=1e-12)
    assert second == pytest.approx(-0.5, abs=1e-12)


def test_phase_pi_rotates_an_equal_superposition_to_its_negative() -> None:
    """A pi phase is a Z rotation: it must flip the sign of the |1> amplitude."""
    device = sx.TwoLevel(frequency=sx.ghz(5.0))
    drive = device.drive_operator()
    amplitude = np.pi / (2.0 * 20.0)  # half-pi
    times = np.arange(0.0, 20.01, 0.5)
    results = {}
    for phase in (0.0, np.pi):
        seq = Sequence(
            [Envelope("constant", 20.0, amplitude=amplitude, phase=phase)],
            initial_state=[1.0, 0.0],
        )
        program = Program()
        static = program.literal_matrix(np.zeros((2, 2), dtype=complex))
        driven = program.literal_matrix(drive)
        program.evolve(
            static_hamiltonian_operand=static,
            drive_operands=[driven],
            drive_samples=[seq.samples(times, device.f01.value_2pi_ghz, frame="rotating")],
            time_points=list(times),
            initial_state=[1.0, 0.0],
        )
        program.store("e", program.last_index)
        ket = Engine().run(program).values["e"]["states"][-1]
        results[phase] = np.array([sx.decode_complex(value) for value in ket])

    # Same populations (a Z rotation preserves them) but opposite |1> sign.
    assert abs(results[0.0][1]) == pytest.approx(abs(results[np.pi][1]), abs=1e-9)
    assert np.angle(results[np.pi][1] / results[0.0][1]) == pytest.approx(np.pi, abs=1e-6)
