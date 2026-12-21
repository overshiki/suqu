"""Pulse envelopes and sampled sequences.

The engine consumes *sampled* complex drive values, so everything here reduces
to "given a time grid, what is the complex coefficient of the drive operator at
each point".  Two frames are supported:

* ``lab``: the sample carries the carrier, ``A * env(t) * cos(omega * t)``.
* ``rotating``: the sample is the bare envelope scaled by the exact
  rotating-wave factor ``1/2``; the carrier is removed by rotating the
  Hamiltonian instead (see ``experiment.Experiment._operators``).

The compiler front end accepts the same choice directly in ``suquc --drive``
(``carrier_ghz``/``phase``/``frame``); ``compiled_drive.run_compiled_drive``
wraps it for Python callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .units import to_ns

__all__ = ["Envelope", "Sequence", "SHAPES"]

SHAPES = ("constant", "cosine", "gaussian", "square", "triangle")


@dataclass
class Envelope:
    """A baseband envelope on ``[0, duration]`` (all times in ns)."""

    shape: str = "constant"
    duration: float = 20.0
    amplitude: float = 1.0
    sigma: float | None = None
    drag: float = 0.0
    start: float = 0.0
    #: Virtual-Z phase of this pulse's drive axis, in radians. Applied in the
    #: rotating frame (see ``Sequence.samples``), so it costs nothing to change
    #: and is the standard way to express Z rotations and XEB phase codes.
    phase: float = 0.0

    def __post_init__(self) -> None:
        """Normalize times to ns and reject unknown shapes/non-positive widths."""
        object.__setattr__(self, "duration", to_ns(self.duration))
        object.__setattr__(self, "start", to_ns(self.start))
        if self.shape not in SHAPES:
            raise ValueError(f"unknown shape {self.shape!r}; choose from {SHAPES}")
        if self.duration <= 0:
            raise ValueError("envelope duration must be positive")
        if self.sigma is not None and self.sigma <= 0:
            raise ValueError("sigma must be positive")

    @property
    def stop(self) -> float:
        """End time of the envelope in ns (start + duration)."""
        return self.start + self.duration

    def _baseband(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the unphased, un-DRAGed shape on local times in [0, duration]."""
        duration = self.duration
        if self.shape == "constant":
            # Bound by the envelope window; otherwise a delayed pulse would be
            # applied from t=0 and never switch off.
            return ((t >= 0.0) & (t <= duration)).astype(float)
        if self.shape == "square":
            return ((t >= 0.0) & (t <= duration)).astype(float)
        if self.shape == "cosine":
            return np.where(
                (t >= 0.0) & (t <= duration),
                0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration)),
                0.0,
            )
        if self.shape == "triangle":
            peak = duration / 2.0
            tri = 1.0 - np.abs(t - peak) / peak
            return np.clip(tri, 0.0, None) * ((t >= 0.0) & (t <= duration))
        # gaussian
        sigma = self.sigma if self.sigma is not None else duration / 4.0
        mu = duration / 2.0
        gauss = np.exp(-0.5 * ((t - mu) / sigma) ** 2)
        return np.where((t >= 0.0) & (t <= duration), gauss, 0.0)

    def samples(self, t: np.ndarray, *, drag_scale: float = 0.0) -> np.ndarray:
        """Complex envelope value at absolute times ``t`` (ns)."""
        t = np.asarray(t, dtype=float)
        local = t - self.start
        baseband = self._baseband(local)
        if self.drag and drag_scale:
            d = np.gradient(baseband, t) if t.size > 1 else np.zeros_like(baseband)
            baseband = baseband + 1j * self.drag * d / drag_scale
        return self.amplitude * baseband


@dataclass
class Sequence:
    """A sequence of envelopes plus an optional initial state."""

    envelopes: Sequence[Envelope] = field(default_factory=list)
    initial_state: list[complex] | None = None

    def __post_init__(self) -> None:
        """Copy the envelope list and normalize any explicit initial state."""
        self.envelopes = list(self.envelopes)
        if self.initial_state is not None:
            self.initial_state = [complex(value) for value in self.initial_state]

    @property
    def duration(self) -> float:
        """Total sequence duration: the latest envelope stop (0 if empty)."""
        return max((envelope.stop for envelope in self.envelopes), default=0.0)

    def envelope(self, t: np.ndarray, *, drag_scale: float = 0.0) -> np.ndarray:
        """Sum active envelopes at absolute times ``t`` (with per-pulse phases)."""
        t = np.asarray(t, dtype=float)
        total = np.zeros_like(t, dtype=complex)
        # A sample drives the interval that follows it, so a sample sitting on a
        # pulse's stop must not fire: otherwise the pulse drives one extra step
        # past its end, and two contiguous pulses both drive the shared
        # boundary (item 61). The sample at the *end of the whole sequence* is
        # the exception -- nothing starts there, and the last interval needs it.
        final_stop = self.duration
        for envelope in self.envelopes:
            active = (t >= envelope.start) & (
                (t < envelope.stop) | ((t == envelope.stop) & (envelope.stop == final_stop))
            )
            if np.any(active):
                # Each pulse carries its own virtual-Z phase.
                total[active] += envelope.samples(t[active], drag_scale=drag_scale) * complex(
                    np.exp(1j * envelope.phase)
                )
        return total

    def samples(
        self, t: np.ndarray, frequency_2pi_ghz: float, *, frame: str, drag_scale: float = 0.0
    ) -> list[complex]:
        """Sampled drive coefficients at times ``t`` (ns).

        ``frequency_2pi_ghz`` is the carrier in 2*pi*GHz, matching the
        Hamiltonian units and the nanosecond time axis. ``drag_scale`` is the
        anharmonicity (2*pi*GHz) that converts the envelope's time derivative
        into the quadrature DRAG correction; 0 disables it.
        """
        envelope = self.envelope(t, drag_scale=drag_scale)
        if frame == "lab":
            carrier = np.cos(frequency_2pi_ghz * t)
            return [complex(value) for value in envelope * carrier]
        if frame == "rotating":
            # Exact rotating-wave factor: A cos(omega t) X -> (A/2) X.
            # ``phase`` is the standard virtual-Z: it rotates the frame of the
            # drive axis without emitting a different pulse, so successive
            # pulses can be given independent phases (Ramsey's second pi/2,
            # XEB's phase codes).
            # Phase is applied per envelope in ``Sequence.envelope`` so that
            # successive pulses can differ; do not apply it a second time here.
            return [complex(0.5 * value) for value in envelope]
        raise ValueError(f"unknown frame {frame!r}")
