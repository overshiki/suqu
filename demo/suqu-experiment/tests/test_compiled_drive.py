"""Compare the compiler carrier/frame path with the demo's hand-built programs.

``run_compiled_drive`` emits ``carrier_ghz``/``phase``/``frame`` in a
``--drive`` spec, runs ``suquc``, and executes the emitted IR.  These tests
check that:

* the rotating-frame compiler program reproduces the demo's hand-built
  rotating-frame program,
* the lab-frame compiler program (sampled at a resolved carrier density)
  reproduces the demo's hand-built lab-frame program once the lab Fock-basis
  states are expressed in the device eigenbasis,
* the two compiler frames agree with each other at the RWA level, and
* the compiler's stored ``observable`` matches the decoded final state.
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx


def make_device() -> sx.Transmon:
    return sx.Transmon(
        ec=sx.Frequency(0.22),
        ej=sx.Frequency(15.0),
        el=sx.Frequency(1e-6),
        levels=3,
    )


class _SinglePulse(sx.Experiment):
    """Small hand-built single-pulse experiment built from Envelope/Sequence."""

    name = "single_pulse"

    def __init__(
        self,
        device: sx.Transmon,
        *,
        shape: str,
        duration: float,
        amplitude: float,
        phase: float = 0.0,
        drag: float = 0.0,
        frame: str = "rotating",
        dt: float | None = None,
    ) -> None:
        super().__init__(device, frame=frame, dt=dt)
        self._envelope = sx.Envelope(
            shape,
            duration,
            amplitude=amplitude,
            drag=drag,
            phase=phase,
        )

    @property
    def sweep_name(self) -> str:
        return "pulse"

    def _cases(self) -> list[tuple[float, sx.Sequence]]:
        return [(0.0, sx.Sequence([self._envelope]))]


def eigen_populations(device: sx.Transmon, fock_state: np.ndarray) -> np.ndarray:
    _, eigenvectors = sx.eigen_decomposition(device.hamiltonian_2pi_ghz())
    amplitudes = eigenvectors.conj().T @ fock_state
    return np.abs(amplitudes) ** 2


def test_build_drive_spec_carries_carrier_phase_and_frame() -> None:
    spec = sx.build_drive_spec(
        duration=20.0,
        sample_dt=0.01,
        carrier_ghz=4.9295,
        phase=0.7,
        frame="lab",
        shape="cosine",
        peak_amp=0.5,
        drag_coeff=0.2,
    )
    assert spec["carrier_ghz"] == pytest.approx(4.9295)
    assert spec["phase"] == pytest.approx(0.7)
    assert spec["frame"] == "lab"
    assert spec["shape"] == "cosine"
    assert spec["peak_amp"] == pytest.approx(0.5)
    assert spec["drag_coeff"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        sx.build_drive_spec(duration=20.0, sample_dt=0.1, frame="other")
    with pytest.raises(ValueError):
        sx.build_drive_spec(duration=20.0, sample_dt=0.1, carrier_ghz=-1.0)


def test_compiled_rotating_matches_demo_rabi() -> None:
    device = make_device()
    duration = 20.0
    amplitude = 0.5
    dt = 0.1
    demo = sx.Rabi(
        device,
        amplitudes=[amplitude],
        duration=duration,
        frame="rotating",
        dt=dt,
    ).run()
    compiled = sx.run_compiled_drive(
        device,
        frame="rotating",
        duration=duration,
        sample_dt=dt,
        shape="square",
        peak_amp=amplitude,
    )
    assert compiled.drive["frame"] == "rotating"
    assert compiled.drive["carrier_ghz"] == pytest.approx(device.f01.ghz)
    np.testing.assert_allclose(compiled.time_points, demo.time_points, atol=1e-12)
    np.testing.assert_allclose(
        compiled.final_populations, demo.populations[0], atol=1e-10
    )
    _, eigenvectors = sx.eigen_decomposition(device.hamiltonian_2pi_ghz())
    number_eigenbasis = eigenvectors.conj().T @ np.diag(np.arange(3.0)) @ eigenvectors
    expected_observable = np.vdot(
        compiled.final_state, number_eigenbasis @ compiled.final_state
    )
    assert compiled.final_observable == pytest.approx(expected_observable, abs=1e-8)


def test_compiled_lab_matches_demo_rabi() -> None:
    device = make_device()
    duration = 20.0
    amplitude = 0.5
    dt = 0.05
    demo = sx.Rabi(
        device,
        amplitudes=[amplitude],
        duration=duration,
        frame="lab",
        dt=dt,
    ).run()
    compiled = sx.run_compiled_drive(
        device,
        frame="lab",
        duration=duration,
        sample_dt=dt,
        shape="square",
        peak_amp=amplitude,
    )
    assert compiled.drive["frame"] == "lab"
    assert compiled.drive["carrier_ghz"] == pytest.approx(device.f01.ghz)
    compiled_populations = eigen_populations(device, compiled.final_state)
    np.testing.assert_allclose(compiled_populations, demo.populations[0], atol=1e-9)
    expected_observable = sum(
        float(level) * abs(amplitude_) ** 2
        for level, amplitude_ in enumerate(compiled.final_state)
    )
    assert compiled.final_observable.real == pytest.approx(expected_observable, abs=1e-9)
    assert abs(compiled.final_observable.imag) < 1e-9


def test_compiled_rotating_matches_demo_cosine_phase() -> None:
    device = make_device()
    duration = 20.0
    amplitude = 0.25
    phase = 0.7
    dt = 0.1
    demo = _SinglePulse(
        device,
        shape="cosine",
        duration=duration,
        amplitude=amplitude,
        phase=phase,
        frame="rotating",
        dt=dt,
    ).run()
    compiled = sx.run_compiled_drive(
        device,
        frame="rotating",
        duration=duration,
        sample_dt=dt,
        shape="cosine",
        peak_amp=amplitude,
        phase=phase,
    )
    np.testing.assert_allclose(
        compiled.final_populations, demo.populations[0], atol=1e-10
    )


def test_compiled_lab_matches_demo_cosine_phase() -> None:
    device = make_device()
    duration = 20.0
    amplitude = 0.25
    phase = 0.7
    dt = 0.05
    demo = _SinglePulse(
        device,
        shape="cosine",
        duration=duration,
        amplitude=amplitude,
        phase=phase,
        frame="lab",
        dt=dt,
    ).run()
    compiled = sx.run_compiled_drive(
        device,
        frame="lab",
        duration=duration,
        sample_dt=dt,
        shape="cosine",
        peak_amp=amplitude,
        phase=phase,
    )
    compiled_populations = eigen_populations(device, compiled.final_state)
    np.testing.assert_allclose(compiled_populations, demo.populations[0], atol=2e-4)


def test_compiled_lab_and_rotating_agree_at_rwa_level() -> None:
    device = make_device()
    duration = 20.0
    amplitude = 0.25
    phase = 0.7
    lab = sx.run_compiled_drive(
        device,
        frame="lab",
        duration=duration,
        shape="cosine",
        peak_amp=amplitude,
        phase=phase,
    )
    rotating = sx.run_compiled_drive(
        device,
        frame="rotating",
        duration=duration,
        shape="cosine",
        peak_amp=amplitude,
        phase=phase,
    )
    lab_populations = eigen_populations(device, lab.final_state)
    np.testing.assert_allclose(lab_populations, rotating.final_populations, atol=1e-2)
    # The default lab grid must resolve at least 20 samples per carrier period.
    samples_per_period = 1.0 / (
        lab.drive["carrier_ghz"] * lab.drive["sample_dt"]
    )
    assert samples_per_period >= 20.0 - 1e-9
    assert lab.time_points[-1] == pytest.approx(duration)
    assert rotating.drive["sample_dt"] == pytest.approx(0.1)


def test_compiled_drive_uses_device_f01_and_detuning() -> None:
    device = make_device()
    out = sx.run_compiled_drive(
        device,
        frame="rotating",
        duration=20.0,
        peak_amp=0.1,
        detuning_ghz=0.05,
        sample_dt=0.1,
    )
    assert out.drive["carrier_ghz"] == pytest.approx(device.f01.ghz + 0.05)
    explicit = sx.run_compiled_drive(
        device,
        frame="rotating",
        duration=20.0,
        peak_amp=0.1,
        carrier_ghz=sx.ghz(device.f01.ghz + 0.05),
        sample_dt=0.1,
    )
    np.testing.assert_allclose(
        out.final_populations, explicit.final_populations, atol=1e-12
    )
