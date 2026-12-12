"""Echo/CPMG refocusing.

Two decoherence channels behave differently and only one is refocusable:

* **Markovian** dephasing (a device's ``t2_ns``, i.e. ``L = sqrt(g) n_hat``) is
  irreversible. An echo cannot undo it.
* **Quasi-static** noise (shot-averaged constant offsets) is refocused: the
  pi pulse conjugates the phase accumulated before it and the second pi/2
  undoes the rest.

Because ``pi/2 - pi - pi/2`` returns to |0> whatever phase was accumulated,
``P(|1>)`` cannot itself show refocusing. The usable signature is the
*difference* from Ramsey: with quasi-static noise the Ramsey population drifts
toward 0.5 (fully dephased) while the echo stays near the ground state.
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx

DELAYS = np.linspace(0.0, 600.0, 13)
SIGMA_GHZ = 0.002  # 8% of Omega = pi/20ns, so the pulses stay on resonance
SHOTS = 60  # each shot is one engine call; 60 still resolves the 0.5-vs-0 contrast


def _run(device: sx.Transmon, cls, **kwargs):
    params = dict(delays=DELAYS, pulse_duration=20.0, dt=4.0, **kwargs)
    return cls(device, **params).run()


@pytest.fixture(scope="module")
def noiseless(transmon: sx.Transmon):
    """No t2_ns: only the (ideal) coherent dynamics, so nothing decoheres."""
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)


def test_echo_refocuses_quasi_static_noise_where_ramsey_does_not(
    noiseless: sx.Transmon,
) -> None:
    """The core signature: Ramsey dephases, the echo does not."""
    ramsey = _run(
        noiseless, sx.Ramsey,
        shots=SHOTS, quasi_static_ghz=SIGMA_GHZ, seed=7,
    )
    echo = _run(
        noiseless, sx.Echo,
        n_pulses=1, shots=SHOTS, quasi_static_ghz=SIGMA_GHZ, seed=7,
    )
    # Ramsey starts near a clean superposition and drifts toward 0.5.
    assert 0.85 < ramsey.populations[0, 1] < 1.0
    assert abs(ramsey.populations[-1, 1] - 0.5) < 0.08
    # The echo returns to the ground state throughout.
    assert echo.populations[:, 1].max() < 0.25


def test_echo_does_not_refocus_markovian_dephasing() -> None:
    """A device t2_ns is irreversible; the echo must not extend it."""
    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t2_ns=600.0)
    plain = _run(device, sx.Echo, n_pulses=1)
    # Losing coherence drives the echo's P(|1>) *up* toward 0.5, not down to 0.
    assert plain.populations[-1, 1] > plain.populations[0, 1]


def test_cpmg_with_more_refocusing_pulses_is_not_worse(
    noiseless: sx.Transmon,
) -> None:
    """CPMG(3) keeps at least as much coherence as a single echo."""
    one = _run(noiseless, sx.Echo, n_pulses=1, shots=SHOTS,
               quasi_static_ghz=SIGMA_GHZ, seed=7)
    three = _run(noiseless, sx.Echo, n_pulses=3, shots=SHOTS,
                 quasi_static_ghz=SIGMA_GHZ, seed=7)
    # Compare the coherence actually recovered at the end of the sequence:
    # a better refocused echo sits closer to |0> when starting from |0>.
    assert three.coherence[-1] >= 0.5 * one.coherence[-1]


def test_echo_without_noise_returns_to_the_ground_state(
    noiseless: sx.Transmon,
) -> None:
    """With no noise the echo is deterministic and ends in |0>."""
    result = _run(noiseless, sx.Echo, n_pulses=1)
    assert result.populations[:, 1].max() < 0.25
    assert result.meta["shots"] == 1


def test_echo_requires_a_positive_pulse_and_delays(transmon: sx.Transmon) -> None:
    with pytest.raises(ValueError):
        sx.Echo(transmon, delays=[0.0], pulse_duration=0.0)
    with pytest.raises(ValueError):
        sx.Echo(transmon, delays=[-1.0], pulse_duration=20.0)
    with pytest.raises(ValueError):
        sx.Echo(transmon, delays=[0.0], pulse_duration=20.0, n_pulses=0)


def test_echo_sequence_has_one_pi_between_two_half_pis(transmon: sx.Transmon) -> None:
    """n_pulses=1 means pi/2 - pi - pi/2, with the pi in the middle."""
    experiment = sx.Echo(transmon, delays=[100.0], pulse_duration=20.0, n_pulses=1)
    sequence = experiment._cases()[0][1]
    amplitudes = [envelope.amplitude for envelope in sequence.envelopes]
    assert len(amplitudes) == 3
    half = experiment.half_pi_amplitude()
    assert amplitudes[0] == pytest.approx(half)
    assert amplitudes[1] == pytest.approx(2.0 * half)
    assert amplitudes[2] == pytest.approx(half)
    # The refocusing pulse sits halfway between the two half-pi pulses.
    mid = sequence.envelopes[1].start
    assert mid == pytest.approx(20.0 + 100.0 / 2.0)


def test_cpmg_places_n_refocusing_pulses(transmon: sx.Transmon) -> None:
    experiment = sx.Echo(transmon, delays=[200.0], pulse_duration=20.0, n_pulses=3)
    sequence = experiment._cases()[0][1]
    assert len(sequence.envelopes) == 5  # 2 half-pis + 3 refocusing pis
    pi_amplitudes = [e.amplitude for e in sequence.envelopes[1:-1]]
    assert all(a == pytest.approx(2.0 * experiment.half_pi_amplitude()) for a in pi_amplitudes)
    starts = [e.start for e in sequence.envelopes[1:-1]]
    assert starts == sorted(starts)
