"""Experiment layer: experiment description -> Suqu IR -> results.

Design notes that the tests pin down:

* The engine integrates ``d|psi>/dt = -i H(t)|psi>`` in whatever units the
  Hamiltonian and ``time_points`` use.  Suqu's compiler emits Hamiltonians in
  *2*pi*GHz*, which pairs with *nanoseconds*: phase = 2*pi * f_GHz * t_ns.
* For a two-level system with coupling ``c`` the population oscillates as
  ``P1 = sin^2(c * T)`` -- there is no extra 2*pi in the integrator.
* The compiler's ``--drive`` front end understands the RF carrier and the
  frame choice (``carrier_ghz``, ``phase``, ``frame``); see
  ``suqu_experiment.compiled_drive.run_compiled_drive`` for a one-argument
  ``frame="lab" | "rotating"`` path through ``suquc --drive``.  This
  Experiment layer still hand-builds its own IR for amplitude/frequency
  sweeps, using the same two frames:

  - ``frame="lab"``: H in the lab frame, samples carry ``cos(omega t)``.  The
    engine interpolates samples linearly, so the carrier needs many points per
    period (expensive but exact; the compiler enforces >=20 samples per
    period).
  - ``frame="rotating"`` (default): H rotated by the drive frequency and
    samples are the bare baseband envelope with the exact rotating-wave factor
    ``1/2``.  Cheap, and it reproduces the lab-frame Rabi *frequency*
    (``A*|X01|/2``) -- this equality is what the cross-frame test checks.
* Operators are expressed in the *eigenbasis* of the static Hamiltonian
  (``basis="eigen"``, default) so that a resonant drive addresses |0> <-> |1>
  cleanly; ``basis="fock"`` drives the bare charge operator instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

from .ir import Program, decode_complex
from .pulse import Envelope, Sequence as PulseSequence
from .results import ExperimentResult
from .run import Engine
from .device import Device, Frequency, eigen_decomposition
from .units import require_2pi_ghz, require_ns, to_2pi_ghz, to_ns

__all__ = ["Experiment", "ExperimentResult", "Rabi"]

# Upper bound on integrator time points, to keep result JSON sane.
MAX_POINTS = 4001

# The engine subdivides each output interval into this many RK4 substeps.
SUBSTEPS_PER_INTERVAL = 200


def _default_dt(duration_ns: float, *, max_rate: float = 0.0) -> float:
    """A time step fine enough for the remaining dynamics, capped by MAX_POINTS.

    The engine subdivides every output interval into a fixed number of RK4
    substeps, so the *substep* (``dt / SUBSTEPS_PER_INTERVAL``) must stay small
    compared with the fastest phase in the Hamiltonian.  ``max_rate`` is that
    rate (rad/ns): the largest residual |H| element or collapse-operator scale.
    A substep satisfying ``h * max_rate <= 0.25`` keeps RK4 well inside its
    stability region.
    """
    dt = min(0.5, duration_ns / 200.0)
    if max_rate > 0.0:
        # Largest interval whose substep is still resolved.
        dt = min(dt, 0.25 * SUBSTEPS_PER_INTERVAL / max_rate)
    if duration_ns / dt > MAX_POINTS - 1:
        dt = duration_ns / (MAX_POINTS - 1)
    return max(dt, 1e-3)


def _decode_matrix(rows: Any) -> np.ndarray:
    """Decode an engine JSON matrix (rows of canonical scalars) to complex."""
    return np.array([[decode_complex(value) for value in row] for row in rows], dtype=complex)


class Experiment(ABC):
    """Base class: describes a family of driven evolutions over a sweep."""

    name = "experiment"

    def __init__(
        self,
        device: Device,
        *,
        frame: str = "rotating",
        basis: str = "eigen",
        keep_traces: bool = False,
        dt: float | None = None,
        engine: Engine | None = None,
        detuning: Frequency | float = 0.0,
        shots: int = 1,
        quasi_static_ghz: float = 0.0,
        seed: int = 0,
    ) -> None:
        """Configure device, frame, basis, time step, engine and noise options."""
        if shots < 1:
            raise ValueError("shots must be at least 1")
        if quasi_static_ghz < 0.0:
            raise ValueError("quasi_static_ghz must be non-negative")
        if frame not in ("rotating", "lab"):
            raise ValueError("frame must be 'rotating' or 'lab'")
        if basis not in ("eigen", "fock"):
            raise ValueError("basis must be 'eigen' or 'fock'")
        self.device = device
        self.frame = frame
        self.basis = basis
        self.keep_traces = keep_traces
        self.dt = dt
        self._engine = engine or Engine()
        #: Drive-frame offset from f01, in 2*pi*GHz. A non-zero detuning makes
        #: the |0>-|1> transition precess in the rotating frame, which is what
        #: produces Ramsey fringes. Bare floats are 2*pi*GHz, like Hamiltonians.
        self.detuning = to_2pi_ghz(detuning)
        #: Quasi-static noise: each shot redraws a fixed frequency offset.
        self.shots = int(shots)
        self.quasi_static_ghz = float(quasi_static_ghz)
        self.seed = int(seed)

    # -- subclasses provide these ----------------------------------------
    @property
    @abstractmethod
    def sweep_name(self) -> str:
        """Human-readable axis label for the sweep coordinate."""
        ...

    @abstractmethod
    def _cases(self) -> list[tuple[float, PulseSequence]]:
        """Return ``(sweep_value, pulse sequence)`` for every sweep point."""

    # -- helpers ---------------------------------------------------------
    def _rate_probe_value(self) -> float:
        """Sweep value used when estimating the integrator step (0.0 by default)."""
        return 0.0

    def _drag_scale(self) -> float:
        """Anharmonicity (2*pi*GHz) that scales the DRAG quadrature correction.

        ``Envelope.drag`` multiplies the envelope's time derivative; this is the
        divisor, so the correction is ``drag / anharmonicity`` in units of the
        envelope's own derivative (pysuqu's convention).  Zero disables DRAG.
        """
        values = self.device.eigenvalues_2pi_ghz()
        if values.size < 3:
            return 0.0
        return float(abs((values[2] - values[1]) - (values[1] - values[0])))

    def _rotation_frequency_2pi_ghz(self, _sweep_value: float) -> float:
        """Angular frequency the rotating frame follows, for one sweep point.

        This is the *single* place frame rotation is decided.  The residual
        precession is then ``E_n - omega_rot * n``, so an experiment that needs
        a frequency sweep overrides this and nothing else.
        """
        return self.device.f01.value_2pi_ghz + self.detuning

    def _operators(
        self, rotation_2pi_ghz: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(static_hamiltonian, drive_operator)`` for the chosen frame/basis."""
        hamiltonian = self.device.hamiltonian_2pi_ghz()
        drive = self.device.drive_operator()
        if self.basis == "eigen":
            values, vectors = eigen_decomposition(hamiltonian)
            hamiltonian = np.diag(values).astype(complex)
            drive = vectors.conj().T @ drive @ vectors
        if self.frame == "rotating":
            n = np.arange(self.device.levels, dtype=float)
            # Residual precession after rotating at omega_rot.
            hamiltonian = hamiltonian - np.diag(rotation_2pi_ghz * n)
        return hamiltonian, drive

    def _dynamics_rate(self) -> float:
        """Largest rate (rad/ns) that the time step must resolve.

        Takes the biggest residual Hamiltonian element and every collapse
        operator scale, so both coherent rotation and decay are represented.
        """
        static, drive = self._operators(
            self._rotation_frequency_2pi_ghz(self._rate_probe_value())
        )
        rate = float(np.abs(static).max()) if static.size else 0.0
        if drive.size:
            rate = max(rate, float(np.abs(drive).max()))
        for op in self.device.collapse_operators():
            rate = max(rate, float(np.abs(op).max()))
        return rate

    def _time_grid(self, sequence: PulseSequence) -> np.ndarray:
        """Uniform output grid over the sequence using the resolved step size."""
        duration = sequence.duration
        dt = (
            self.dt
            if self.dt is not None
            else _default_dt(duration, max_rate=self._dynamics_rate())
        )
        count = max(1, int(round(duration / dt)))
        return np.linspace(0.0, duration, count + 1)

    def _initial_state(self, sequence: PulseSequence) -> list[complex]:
        """The starting ket for a case.

        The engine interprets a ``null`` initial state as the *ground state of
        the static Hamiltonian*.  That is the wrong default here: in the
        rotating frame the static Hamiltonian is ``E_k - k*omega``, whose lowest
        level is the highest state whenever the anharmonicity is negative.  So we
        always pass an explicit ket, defaulting to ``|0>``.
        """
        if sequence.initial_state is not None:
            state = sequence.initial_state
        else:
            state = [0.0] * self.device.levels
            state[0] = 1.0
        if len(state) != self.device.levels:
            raise ValueError(
                f"initial state has {len(state)} amplitudes but the device has {self.device.levels} levels"
            )
        return list(state)

    def _build_program(
        self, cases: Sequence[tuple[float, PulseSequence]]
    ) -> tuple[Program, list[int], list[np.ndarray]]:
        """Assemble one IR program: one Evolve per sweep case, each stored as case_i."""
        program = Program()
        evolve_indices: list[int] = []
        grids: list[np.ndarray] = []
        collapse = [program.literal_matrix(op) for op in self.device.collapse_operators()]
        for index, (value, sequence) in enumerate(cases):
            frequency = self._rotation_frequency_2pi_ghz(value)
            static, drive = self._operators(frequency)
            static_index = program.literal_matrix(static)
            drive_index = program.literal_matrix(drive)
            times = self._time_grid(sequence)
            samples = sequence.samples(
                times, frequency, frame=self.frame, drag_scale=self._drag_scale()
            )
            # A pulsed drive's phase is expressed as a *Hermitian* quadrature
            # pair: cos(phi)*X + sin(phi)*Y. Emitting one complex coefficient
            # against a single operator would make H anti-Hermitian and the
            # evolution non-unitary, so split the complex envelope instead.
            # The device's ``drive_operator`` is Y-like and its quadrature
            # partner is X-like, so a phase-0 pulse (whose envelope is purely
            # real) must be emitted against the *quadrature* operator. Emitting
            # Re against ``drive`` would rotate about Y instead of X, which is
            # invisible to populations but wrong on the Bloch sphere.
            in_phase = [complex(value.real) for value in samples]
            # -Im, because ``drive`` is -Y: this makes H ∝ cos(phi)X+sin(phi)Y.
            quadrature = [complex(-value.imag) for value in samples]
            quadrature_index = program.literal_matrix(
                self.device.quadrature_operator_eigenbasis()
            )
            # IR boundary: enforce the canonical 2*pi*GHz / ns pair.  A bare
            # float is accepted (already ns) but a Frequency here is a bug.
            time_points = [require_ns(float(t), whats="time_points") for t in times]
            evolve_index = program.evolve(
                static_hamiltonian_operand=static_index,
                drive_operands=[quadrature_index, drive_index],
                drive_samples=[in_phase, quadrature],
                time_points=time_points,
                initial_state=self._initial_state(sequence),
                collapse_operands=collapse,
            )
            evolve_indices.append(evolve_index)
            grids.append(times)
            program.store(f"case_{index}", evolve_index)
        return program, evolve_indices, grids

    # -- execution -------------------------------------------------------
    def _run_once(self) -> ExperimentResult:
        """Execute the sweep once and decode populations/coherence/traces."""
        cases = self._cases()
        program, evolve_indices, grids = self._build_program(cases)
        result = self._engine.run(program)

        populations = np.zeros((len(cases), self.device.levels))
        #: |rho_01| at the end of each case. P1 alone cannot distinguish an
        #: echo's refocused coherence from a plain |0> return, so echo
        #: experiments are read through the coherence instead.
        coherence = np.zeros(len(cases))
        #: Final density matrix per case when the run was open-system
        #: (collapse operators present), else None. This is what
        #: ``measure.expectation`` needs for Tr(O rho).
        densities: list[np.ndarray] | None = []
        traces: list[np.ndarray] | None = [] if self.keep_traces else None
        for row in range(len(cases)):
            payload = result.values[f"case_{row}"]
            kind = payload["kind"]
            if kind == "evolution":
                kets = np.array(
                    [[decode_complex(value) for value in ket] for ket in payload["states"]],
                    dtype=complex,
                )
                populations[row] = np.abs(kets[-1]) ** 2
                if self.device.levels > 1:
                    coherence[row] = abs(kets[-1][0] * np.conj(kets[-1][1]))
                if densities is not None:
                    densities.append(np.outer(kets[-1], kets[-1].conj()))
                if traces is not None:
                    traces.append(np.abs(kets) ** 2)
            elif kind == "density_evolution":
                rhos = [_decode_matrix(rho) for rho in payload["densities"]]
                populations[row] = np.real(np.diag(rhos[-1]))
                if self.device.levels > 1:
                    coherence[row] = abs(rhos[-1][0, 1])
                if densities is not None:
                    densities.append(rhos[-1])
                if traces is not None:
                    traces.append(np.array([np.real(np.diag(rho)) for rho in rhos]))
            else:  # pragma: no cover - defensive
                raise RuntimeError(f"unexpected evolve result kind: {kind}")

        trace_array = None
        if traces is not None and len({t.shape for t in traces}) == 1:
            trace_array = np.array(traces)

        return ExperimentResult(
            name=self.name,
            sweep=np.array([value for value, _ in cases], dtype=float),
            sweep_name=self.sweep_name,
            populations=populations,
            time_points=grids[0],
            meta={
                "frame": self.frame,
                "basis": self.basis,
                "dt": float(grids[0][1] - grids[0][0]) if grids[0].size > 1 else 0.0,
                "engine": str(self._engine.binary),
                "elapsed_s": result.elapsed_s,
                "levels": self.device.levels,
            },
            traces=trace_array,
            coherence=coherence,
            densities=densities,
        )

    def run(self) -> ExperimentResult:
        """Run the experiment, averaging over ``shots`` quasi-static offsets.

        Quasi-static noise is modelled as a fixed (non-Markovian) frequency
        offset drawn once per shot from N(0, quasi_static_ghz^2). Refocusing
        pulses cancel such offsets, which Lindblad dephasing cannot be undone
        by - so this is how an echo's advantage is represented. With
        ``shots == 1`` and zero width this is exactly the deterministic run.
        """
        base = self.detuning
        engine_s = 0.0
        try:
            if self.shots == 1 and self.quasi_static_ghz == 0.0:
                result = self._run_once()
                result.meta["shots"] = 1
                result.meta["quasi_static_ghz"] = 0.0
                return result
            rng = np.random.default_rng(self.seed)
            accum: np.ndarray | None = None
            result: ExperimentResult | None = None
            for _ in range(self.shots):
                offset = (
                    0.0
                    if self.quasi_static_ghz == 0.0
                    else float(rng.normal(0.0, self.quasi_static_ghz))
                )
                self.detuning = base + Frequency.from_ghz(offset).value_2pi_ghz
                result = self._run_once()
                accum = result.populations if accum is None else accum + result.populations
                # Engine time is per shot: accumulate it so meta["elapsed_s"]
                # reports the whole averaged run, not just the last shot.
                engine_s += float(result.meta.get("elapsed_s", 0.0))
            assert result is not None and accum is not None
            result.populations = accum / float(self.shots)
            result.meta["shots"] = self.shots
            result.meta["quasi_static_ghz"] = self.quasi_static_ghz
            result.meta["elapsed_s"] = engine_s
            return result
        finally:
            self.detuning = base


class Rabi(Experiment):
    """Drive-amplitude Rabi oscillation: constant pulse, sweep amplitude."""

    name = "Rabi"

    def __init__(
        self,
        device: Device,
        *,
        amplitudes: Sequence[float] | np.ndarray,
        duration: float,
        envelope: str = "constant",
        sigma: float | None = None,
        drag: float = 0.0,
        transition: str = "f01",
        **kwargs: Any,
    ) -> None:
        """Validate sweep/transition options and expose the amplitude grid."""
        self.amplitudes = np.asarray(amplitudes, dtype=float)
        if self.amplitudes.ndim != 1 or self.amplitudes.size == 0:
            raise ValueError("amplitudes must be a non-empty 1-D sequence")
        self.duration = to_ns(duration)
        self.envelope = envelope
        self.sigma = sigma
        self.drag = drag
        #: Which transition the drive addresses. The frame frequency and the
        #: start level both follow from this.
        self.transition = transition
        if transition not in ("f01", "f12"):
            raise ValueError(f"transition must be 'f01' or 'f12', got {transition!r}")
        if transition == "f12" and device.levels < 3:
            raise ValueError("an f12 drive needs a device with at least 3 levels")
        super().__init__(device, **kwargs)

    @property
    def sweep_name(self) -> str:
        """Axis label for the drive-amplitude sweep."""
        return "drive amplitude (2\u03c0\u00b7GHz)"

    def _transition_levels(self) -> tuple[int, int]:
        """``(lower, upper)`` levels this drive addresses."""
        return (0, 1) if self.transition == "f01" else (1, 2)

    def _rotation_frequency_2pi_ghz(self, _sweep_value: float) -> float:
        """Rotate at the addressed transition so the drive stays resonant."""
        lower, upper = self._transition_levels()
        values = self.device.eigenvalues_2pi_ghz()
        return float(values[upper] - values[lower]) + self.detuning

    def _initial_state(self, sequence: PulseSequence) -> list[complex]:
        """Start in the lower level of the addressed transition."""
        if sequence.initial_state is not None:
            return super()._initial_state(sequence)
        state = [0.0] * self.device.levels
        state[self._transition_levels()[0]] = 1.0
        return state

    def _cases(self) -> list[tuple[float, PulseSequence]]:
        """One constant pulse case per drive amplitude."""
        return [
            (
                float(amplitude),
                PulseSequence(
                    [
                        Envelope(
                            self.envelope,
                            self.duration,
                            amplitude=float(amplitude),
                            sigma=self.sigma,
                            drag=self.drag,
                        )
                    ]
                ),
            )
            for amplitude in self.amplitudes
        ]


class Ramsey(Experiment):
    """Ramsey interferometry: pi/2 - free evolution tau - pi/2, sweep tau.

    The two pulses are compiled into one sampled sequence per tau, so a whole
    fringe is a single ``evolve`` per sweep point. With a detuning ``df`` the
    excited-state probability follows ``sin^2(pi*df*tau)`` (plus dephasing), so
    the fringe period in tau is ``1/df``.
    """

    name = "Ramsey"

    def __init__(
        self,
        device: Device,
        *,
        delays: Sequence[float] | np.ndarray,
        pulse_duration: float = 20.0,
        envelope: str = "constant",
        transition: str = "f01",
        amplitude: float | None = None,
        second_phase: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Validate the delay sweep and the two-pulse Ramsey sequence options."""
        if transition not in ("f01", "f12"):
            raise ValueError(f"unknown transition {transition!r}; expected 'f01' or 'f12'")
        self.transition = transition
        self.amplitude_override = None if amplitude is None else float(amplitude)
        self.second_phase = float(second_phase)
        self.delays = np.asarray(delays, dtype=float)
        if self.delays.ndim != 1 or self.delays.size == 0:
            raise ValueError("delays must be a non-empty 1-D sequence")
        if np.any(self.delays < 0.0):
            raise ValueError("delays must be non-negative")
        self.pulse_duration = to_ns(pulse_duration)
        if self.pulse_duration <= 0.0:
            raise ValueError("pulse_duration must be positive")
        if envelope not in ("constant", "square", "gaussian"):
            raise ValueError(f"unsupported envelope {envelope!r}")
        self.envelope = envelope
        super().__init__(device, **kwargs)

    @property
    def sweep_name(self) -> str:
        """Axis label for the Ramsey delay sweep."""
        return "delay \u03c4 (ns)"

    def _rotation_frequency_2pi_ghz(self, _sweep_value: float) -> float:
        """Rotate at the addressed transition, so its drive stays resonant."""
        values = self.device.eigenvalues_2pi_ghz()
        return float(values[self._upper] - values[self._lower]) + self.detuning

    @property
    def _lower(self) -> int:
        """Lower level index of the addressed transition."""
        return 0 if self.transition == "f01" else 1

    @property
    def _upper(self) -> int:
        """Upper level index of the addressed transition."""
        return 1 if self.transition == "f01" else 2

    def half_pi_amplitude(self) -> float:
        """Peak amplitude of a pi/2 rotation on the selected transition."""
        if self.amplitude_override is not None:
            return self.amplitude_override
        coupling = abs(self.device.drive_operator_eigenbasis()[self._lower, self._upper])
        if coupling == 0.0:
            raise ValueError(
                f"device has no |{self._lower}>-|{self._upper}> coupling; "
                "cannot build a pi/2 pulse"
            )
        # P = sin^2(A*coupling*T/2); a pi/2 rotation needs A*coupling*T/2 = pi/4.
        return float(np.pi / (2.0 * coupling * self.pulse_duration))

    def _cases(self) -> list[tuple[float, PulseSequence]]:
        """Two half-pi pulses separated by each swept delay."""
        amplitude = self.half_pi_amplitude()
        start = [0.0] * self.device.levels
        start[self._lower] = 1.0
        pulses: list[PulseSequence] = []
        for delay in self.delays:
            first = Envelope(self.envelope, self.pulse_duration, amplitude=amplitude)
            second = Envelope(
                self.envelope,
                self.pulse_duration,
                amplitude=amplitude,
                start=self.pulse_duration + float(delay),
                phase=self.second_phase,
            )
            pulses.append(PulseSequence([first, second], initial_state=list(start)))
        return list(zip((float(delay) for delay in self.delays), pulses))

    def _time_grid(self, sequence: PulseSequence) -> np.ndarray:
        """Grid that lands exactly on every pulse boundary.

        A grid step that straddles a boundary makes the sampled pulse area
        depend on the step size, which shifts the rotation angle and hence the
        fringe amplitude. Anchoring the grid on the boundaries keeps each
        pulse's sampled area equal to its analytic one even when two pulses
        meet at a single time.
        """
        duration = sequence.duration
        dt = (
            self.dt
            if self.dt is not None
            else _default_dt(duration, max_rate=self._dynamics_rate())
        )
        boundaries = {0.0, float(duration)}
        for envelope in sequence.envelopes:
            boundaries.add(float(envelope.start))
            boundaries.add(float(envelope.stop))
        edges: list[float] = []
        for start, stop in zip(sorted(boundaries)[:-1], sorted(boundaries)[1:]):
            if stop - start <= 0.0:
                continue
            steps = max(1, int(round((stop - start) / dt)))
            edges.extend(np.linspace(start, stop, steps + 1)[:-1].tolist())
        edges.append(float(duration))
        return np.array(edges, dtype=float)


class Spectroscopy(Experiment):
    """Drive-frequency spectroscopy: find `f01` by sweeping the drive frequency.

    A long, weak pulse is applied while the rotating frame follows the *drive*
    frequency, so the residual precession is exactly the drive-qubit
    detuning.  The |1> population then oscillates at the generalised Rabi
    frequency ``sqrt(Omega^2 + delta^2)``, which is smallest on resonance, so
    the **time-averaged** excited population peaks at the qubit frequency.
    Averaging the trace (rather than reading a single final sample) makes the
    observable independent of the pulse area, which is what an experiment
    without a calibrated Rabi rate would actually record.
    """

    name = "Spectroscopy"

    def __init__(
        self,
        device: Device,
        *,
        frequencies: Sequence[float] | np.ndarray,
        duration: float,
        amplitude: float = 0.01,
        envelope: str = "constant",
        sigma: float | None = None,
        average_from: float = 0.5,
        start_level: int = 0,
        monitored_level: int = 1,
        **kwargs: Any,
    ) -> None:
        """Validate frequency sweep, pulse settings and monitored levels."""
        self.frequencies = np.asarray(frequencies, dtype=float)
        if self.frequencies.ndim != 1 or self.frequencies.size == 0:
            raise ValueError("frequencies must be a non-empty 1-D sequence")
        if not 0.0 <= average_from < 1.0:
            raise ValueError("average_from must be in [0, 1)")
        self.duration = to_ns(duration)
        self.amplitude = float(amplitude)
        if self.amplitude <= 0.0:
            raise ValueError("amplitude must be positive")
        self.envelope = envelope
        self.sigma = sigma
        self.average_from = float(average_from)
        # f12 spectroscopy starts in |1> and watches |2>; f01 starts in |0>.
        if not 0 <= start_level < device.levels:
            raise ValueError(f"start_level {start_level} is outside the device")
        if not 0 <= monitored_level < device.levels:
            raise ValueError(f"monitored_level {monitored_level} is outside the device")
        if monitored_level == start_level:
            raise ValueError("monitored_level must differ from start_level")
        self.start_level = int(start_level)
        self.monitored_level = int(monitored_level)
        # The observable is a time average, not the final sample, so traces are
        # mandatory. Refuse an explicit opt-out instead of silently overriding
        # it and failing later inside steady_state().
        if kwargs.get("keep_traces") is False:
            raise ValueError(
                "Spectroscopy averages the trace over time, so it needs "
                "keep_traces=True (the default); pass True or omit the argument"
            )
        kwargs["keep_traces"] = True
        super().__init__(device, **kwargs)

    @property
    def sweep_name(self) -> str:
        """Axis label for the drive-frequency sweep."""
        return "drive frequency (GHz)"

    def _rate_probe_value(self) -> float:
        """Use the farthest sweep point, where residual precession is largest."""
        # The extreme of the sweep has the largest residual precession.
        return float(self.frequencies[-1] if abs(self.frequencies[-1]) > abs(self.frequencies[0]) else self.frequencies[0])

    def _rotation_frequency_2pi_ghz(self, sweep_value: float) -> float:
        """Rotate at the *drive* frequency; the residual is then the detuning.

        This is the only place spectroscopy touches the frame, so a sweep of
        ``sweep_value`` is exactly a sweep of the drive frequency.
        """
        return require_2pi_ghz(
            Frequency.from_ghz(float(sweep_value)), whats="drive frequency"
        )

    def _cases(self) -> list[tuple[float, PulseSequence]]:
        """One fixed weak pulse per drive frequency, starting in start_level."""
        return [
            (
                float(frequency),
                PulseSequence(
                    [
                        Envelope(
                            self.envelope,
                            self.duration,
                            amplitude=self.amplitude,
                            sigma=self.sigma,
                        )
                    ],
                    initial_state=[
                        1.0 if index == self.start_level else 0.0
                        for index in range(self.device.levels)
                    ],
                ),
            )
            for frequency in self.frequencies
        ]

    def steady_state(self, result) -> np.ndarray:
        """Average |1> population over the tail of each trace."""
        traces = result.traces
        if traces is None:
            raise ValueError("Spectroscopy needs traces; construct with keep_traces=True")
        averaged = []
        for trace in traces:
            populations = np.abs(np.asarray(trace)[:, self.monitored_level]) ** 2
            start = int(self.average_from * (len(populations) - 1))
            averaged.append(float(np.mean(populations[start:])))
        return np.array(averaged)


class T1(Experiment):
    """Relaxation: prepare |1>, idle for a delay, measure the surviving |1>.

    The decay comes entirely from the device's Lindblad collapse operators, so
    the engine returns density matrices rather than kets.  Fitting the decaying
    population recovers the configured T1.
    """

    name = "T1"

    #: A sequence needs a positive duration, so a nominal zero delay is realised
    #: as this floor (0.01 ns: far below any T1, and above the unit guard's
    #: "this looks like seconds" threshold).
    MIN_DELAY_NS = 0.01

    def __init__(
        self,
        device: Device,
        *,
        delays: Sequence[float] | np.ndarray,
        envelope: str = "constant",
        **kwargs: Any,
    ) -> None:
        """Require a relaxing device and a non-negative delay grid."""
        self.delays = np.asarray(delays, dtype=float)
        if self.delays.ndim != 1 or self.delays.size == 0:
            raise ValueError("delays must be a non-empty 1-D sequence")
        if np.any(self.delays < 0.0):
            raise ValueError("delays must be non-negative")
        if not device.collapse_operators():
            raise ValueError(
                "T1 needs a relaxing device; construct the Transmon with t1_ns set"
            )
        self.envelope = envelope
        super().__init__(device, **kwargs)

    @property
    def sweep_name(self) -> str:
        """Axis label for the relaxation delay sweep."""
        return "delay (ns)"

    def _cases(self) -> list[tuple[float, PulseSequence]]:
        """Prepare |1> and idle for each delay (floored to avoid empty sequences)."""
        excited = [0.0, 1.0] + [0.0] * (self.device.levels - 2)
        cases = []
        for delay in self.delays:
            length = max(float(delay), self.MIN_DELAY_NS)
            cases.append(
                (
                    float(delay),
                    PulseSequence(
                        [Envelope(self.envelope, length, amplitude=0.0)],
                        initial_state=excited[: self.device.levels],
                    ),
                )
            )
        return cases


class Echo(Experiment):
    """Hahn echo (1 refocusing pulse) and CPMG (n refocusing pulses).

    Sequence: pi/2 -- tau -- pi -- tau -- pi/2, with ``n_pulses`` pi pulses
    inserted as ``pi/2 -- (tau/n) -- pi -- (tau/n) -- ... -- pi/2``.

    Two distinct decoherence channels matter here, and only one of them is
    refocused by the echo:

    * Markovian (Lindblad, ``t2_ns``): the pi pulse leaves ``|rho_01|``
      unchanged, so the echo does not extend the coherence time.  This is the
      physically correct behaviour, not a bug.
    * Quasi-static detuning noise: constant within one shot, random between
      shots.  The echo cancels it to first order, which is what ``shots`` with
      ``quasi_static_ghz`` models.
    """

    #: A sequence needs positive durations; see ``T1.MIN_DELAY_NS``.
    MIN_DELAY_NS = 0.01

    def __init__(
        self,
        device: Device,
        *,
        delays: Sequence[float] | np.ndarray,
        pulse_duration: float = 20.0,
        n_pulses: int = 1,
        envelope: str = "constant",
        **kwargs: Any,
    ) -> None:
        """Validate delay grid, pulse duration and refocusing-pulse count."""
        self.delays = np.asarray(delays, dtype=float)
        if self.delays.ndim != 1 or self.delays.size == 0:
            raise ValueError("delays must be a non-empty 1-D sequence")
        if np.any(self.delays < 0.0):
            raise ValueError("delays must be non-negative")
        if int(n_pulses) < 1:
            raise ValueError("n_pulses must be at least 1")
        self.pulse_duration = require_ns(pulse_duration, whats="pulse_duration")
        if self.pulse_duration <= 0.0:
            raise ValueError("pulse_duration must be positive")
        self.n_pulses = int(n_pulses)
        self.envelope = envelope
        super().__init__(device, **kwargs)

    @property
    def sweep_name(self) -> str:
        """Axis label for the echo delay sweep."""
        return "delay (ns)"

    def half_pi_amplitude(self) -> float:
        """Calibrated peak amplitude for a pi/2 rotation on |0>-|1>."""
        coupling = abs(self.device.drive_operator_eigenbasis()[0, 1])
        if coupling == 0.0:
            raise ValueError("device has no |0>-|1> coupling")
        return float(np.pi / (2.0 * coupling * self.pulse_duration))

    def _cases(self) -> list[tuple[float, PulseSequence]]:
        """pi/2 -- (tau/(n+1)) -- [pi -- gap]^n -- pi/2 for each delay."""
        amplitude = self.half_pi_amplitude()
        pi_amplitude = 2.0 * amplitude
        cases = []
        for delay in self.delays:
            total = max(float(delay), self.MIN_DELAY_NS)
            gaps = total / (self.n_pulses + 1)
            envelopes = [Envelope(self.envelope, self.pulse_duration, amplitude=amplitude)]
            for _ in range(self.n_pulses):
                envelopes.append(
                    Envelope(
                        self.envelope,
                        self.pulse_duration,
                        amplitude=pi_amplitude,
                        start=envelopes[-1].stop + gaps,
                    )
                )
            envelopes.append(
                Envelope(
                    self.envelope,
                    self.pulse_duration,
                    amplitude=amplitude,
                    start=envelopes[-1].stop + gaps,
                )
            )
            cases.append(
                (
                    float(delay),
                    PulseSequence(envelopes, initial_state=[1.0] + [0.0] * (self.device.levels - 1)),
                )
            )
        return cases

