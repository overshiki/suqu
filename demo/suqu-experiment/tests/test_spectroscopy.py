"""Spectroscopy: sweeping the drive frequency must peak at the device f01."""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx


def _spectrum(device: sx.Device, freqs: np.ndarray, **kwargs) -> np.ndarray:
    experiment = sx.Spectroscopy(device, frequencies=freqs, **kwargs)
    return experiment.steady_state(experiment.run())


def test_spectroscopy_peaks_at_f01(transmon: sx.Transmon) -> None:
    f01 = transmon.f01.ghz
    freqs = np.linspace(f01 - 0.03, f01 + 0.03, 161)
    excited = _spectrum(transmon, freqs, duration=200.0, amplitude=0.02, dt=0.5)
    peak = freqs[int(np.argmax(excited))]
    # A 0.375 MHz grid must locate f01 far closer than one step.
    assert abs(peak - f01) < 0.5e-3
    # It is a resonance, not a monotonic ramp: the edges are far below the peak.
    assert excited.max() > 10.0 * max(excited[0], excited[-1])


def test_spectroscopy_peak_tracks_a_detuned_device() -> None:
    """A device with a different Ej must peak at *its own* f01."""
    reference = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    detuned = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(12.0), levels=3)
    assert abs(detuned.f01.ghz - reference.f01.ghz) > 0.1
    freqs = np.linspace(detuned.f01.ghz - 0.03, detuned.f01.ghz + 0.03, 161)
    excited = _spectrum(detuned, freqs, duration=200.0, amplitude=0.02, dt=0.5)
    peak = freqs[int(np.argmax(excited))]
    assert abs(peak - detuned.f01.ghz) < 0.5e-3


def test_spectroscopy_excitation_is_small_off_resonance(transmon: sx.Transmon) -> None:
    """A far-detuned drive leaves the qubit near the ground state."""
    f01 = transmon.f01.ghz
    freqs = np.linspace(f01 - 0.3, f01 + 0.3, 7)
    excited = _spectrum(transmon, freqs, duration=200.0, amplitude=0.02, dt=0.5)
    assert excited[0] < 1e-3 and excited[-1] < 1e-3


def test_spectroscopy_requires_traces(transmon: sx.Transmon) -> None:
    """Opting out of traces is rejected up front, not deep inside steady_state."""
    with pytest.raises(ValueError, match="keep_traces=True"):
        sx.Spectroscopy(
            transmon, frequencies=[transmon.f01.ghz], duration=100.0,
            keep_traces=False,
        )


def test_spectroscopy_validates_inputs(transmon: sx.Transmon) -> None:
    with pytest.raises(ValueError):
        sx.Spectroscopy(transmon, frequencies=[], duration=100.0)
    with pytest.raises(ValueError):
        sx.Spectroscopy(transmon, frequencies=[5.0], duration=100.0, amplitude=0.0)
    with pytest.raises(ValueError):
        sx.Spectroscopy(transmon, frequencies=[5.0], duration=100.0, average_from=1.0)


def test_resonance_requires_the_frame_to_follow_the_drive(transmon: sx.Transmon) -> None:
    """The peak must come from the per-point frame rotation, not from a ramp.

    Holding the frame fixed while sweeping the drive frequency removes the
    resonance entirely (flat response), which pins the mechanism.
    """
    from suqu_experiment.experiment import Spectroscopy

    f01 = transmon.f01.ghz
    frequencies = np.linspace(f01 - 0.03, f01 + 0.03, 61)

    swept = Spectroscopy(transmon, frequencies=frequencies, duration=200.0, amplitude=0.02, dt=0.5)
    swept_p1 = swept.steady_state(swept.run())

    class FixedFrame(Spectroscopy):
        def _rotation_frequency_2pi_ghz(self, _value: float) -> float:
            return transmon.f01.value_2pi_ghz

    fixed = FixedFrame(transmon, frequencies=frequencies, duration=200.0, amplitude=0.02, dt=0.5)
    fixed_p1 = fixed.steady_state(fixed.run())

    swept_contrast = swept_p1.max() / max(swept_p1[0], swept_p1[-1])
    fixed_contrast = fixed_p1.max() / max(fixed_p1[0], fixed_p1[-1])
    assert swept_contrast > 100.0, "swept frame must show a sharp resonance"
    assert fixed_contrast < 2.0, "a fixed frame must be flat: no resonance"
    assert frequencies[int(np.argmax(swept_p1))] == pytest.approx(f01, abs=2e-3)
