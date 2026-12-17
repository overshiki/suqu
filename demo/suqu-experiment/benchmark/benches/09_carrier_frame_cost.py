"""09 - carrier/frame cost: lab-frame sampling versus the rotating RWA frame.

Single-qubit case: the compiler's own ``suquc --drive`` path (through
``suqu_experiment.run_compiled_drive``) drives a resonant 20 ns Rabi pulse in
both frames.  The compiler chooses the lab sample grid so there are at least
20 samples per RF period; the rotating program uses the same envelope grid
with the carrier removed.

Two-qubit case: one ``evolve`` per computational basis ket (4 evolutions in one
program), first for the literal two-6-level-transmon Hilbert space
(D = 6*6 = 36), and then a dense scaling control at D = 243 (five 3-level
transmons, 3**5 = 243).  The D = 243 control uses a 2 ns pulse so a full run
stays measurable; wall time scales linearly with the number of time points
(the engine takes 200 RK4 substeps per interval in both frames).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from _bench import Bench, transmon
from _harness import Case

MIN_SAMPLES_PER_PERIOD = 20.0
# The demo benchmark reference: f01 ~= 4.9295 GHz, alpha ~= -0.202 GHz.
PULSE_NS = 20.0
TWO_QUBIT_LEVELS = 6
DENSE_LEVELS = 3
DENSE_MODES = 5


def _local_charge(levels: int) -> np.ndarray:
    ladder = np.zeros((levels, levels), dtype=complex)
    for level in range(1, levels):
        ladder[level - 1, level] = math.sqrt(level)
    return -0.5j * (ladder - ladder.conj().T)


def _tensor(operators: list[np.ndarray]) -> np.ndarray:
    result = np.array([[1.0 + 0.0j]])
    for operator in operators:
        result = np.kron(result, operator)
    return result


def _sample_dt(duration_ns: float, carrier_ghz: float, frame: str) -> float:
    target = 0.1
    if frame == "lab" and carrier_ghz > 0.0:
        target = min(target, 1.0 / (MIN_SAMPLES_PER_PERIOD * carrier_ghz))
    intervals = max(1, int(math.ceil(duration_ns / target - 1.0e-12)))
    return duration_ns / intervals


def _two_qubit_setup(levels: int, modes: int) -> dict[str, Any]:
    device = transmon(levels=levels)
    local_h = device.hamiltonian_2pi_ghz()
    local_q = _local_charge(levels)
    identity = np.eye(levels, dtype=complex)
    local_n = np.diag(np.arange(levels)).astype(complex)
    dimension = levels**modes
    hamiltonian = sum(
        _tensor([local_h if j == k else identity for j in range(modes)])
        for k in range(modes)
    )
    charge = _tensor([local_q] + [identity] * (modes - 1))
    total_number = sum(
        _tensor([local_n if j == k else identity for j in range(modes)])
        for k in range(modes)
    )
    base = levels ** (modes - 2)
    basis_indices = [0, base, levels * base, (levels + 1) * base]
    return {
        "device": device,
        "f01_ghz": float(device.f01.ghz),
        "dimension": dimension,
        "hamiltonian": hamiltonian,
        "charge": charge,
        "total_number": total_number,
        "basis_indices": basis_indices,
    }


def _two_qubit_callable(
    levels: int,
    modes: int,
    frame: str,
    duration_ns: float,
    amplitude: float,
    sample_dt: float,
):
    setup = _two_qubit_setup(levels, modes)
    levels_count = levels
    dimension = setup["dimension"]
    f01_ghz = setup["f01_ghz"]
    intervals = int(round(duration_ns / sample_dt))
    times = np.arange(intervals + 1, dtype=float) * sample_dt
    envelope = 0.5 * (1.0 - np.cos(2.0 * np.pi * times / duration_ns))
    if frame == "lab":
        static = setup["hamiltonian"]
        drive_operators = [setup["charge"]]
        samples = [amplitude * envelope * np.cos(2.0 * np.pi * f01_ghz * times)]
        initial_states = [
            np.eye(dimension, dtype=complex)[:, index]
            for index in setup["basis_indices"]
        ]
    else:
        energy, vectors = np.linalg.eigh(setup["hamiltonian"])
        ket_total_number = vectors.conj().T @ setup["total_number"] @ vectors
        static = np.diag(energy) - 2.0 * np.pi * f01_ghz * ket_total_number
        rotated_charge = vectors.conj().T @ setup["charge"] @ vectors
        quadrature_x = rotated_charge + rotated_charge.conj().T
        quadrature_y = 1.0j * (rotated_charge.conj().T - rotated_charge)
        drive_operators = [quadrature_x, quadrature_y]
        samples = [0.5 * amplitude * envelope, np.zeros_like(envelope)]
        initial_states = [
            vectors.conj().T[:, index] for index in setup["basis_indices"]
        ]

    def run():
        import suqu_experiment as sx
        from suqu_experiment.ir import Program

        program = Program()
        static_operand = program.literal_matrix(static)
        drive_operands = [
            program.literal_matrix(operator) for operator in drive_operators
        ]
        for position, initial_state in enumerate(initial_states):
            evolution = program.evolve(
                static_hamiltonian_operand=static_operand,
                drive_operands=drive_operands,
                drive_samples=samples,
                time_points=times,
                initial_state=list(initial_state),
            )
            program.store(f"u{position}", evolution)
        return sx.Engine().run(program)

    context = {
        "dimension": dimension,
        "frame": frame,
        "duration_ns": duration_ns,
        "sample_dt_ns": sample_dt,
        "n_times": intervals + 1,
        "n_cases": 4,
        "evolutions": 4,
        "mode_count": modes,
        "levels": levels_count,
    }
    return Case(
        label=f"two-qubit D={dimension} {frame} ({duration_ns:g} ns)",
        run=run,
        context=context,
    )


class CarrierFrameCostBench(Bench):
    default_budget_s = 1200.0

    def name(self) -> str:
        return "carrier_frame_cost"

    def cases(self):
        import suqu_experiment as sx

        device = sx.Transmon(
            ec=sx.ghz(0.22),
            ej=sx.ghz(15.0),
            el=sx.ghz(1.0e-5),
            levels=3,
        )
        carrier_ghz = float(device.f01.ghz)
        for frame in ("rotating", "lab"):
            sample_dt = _sample_dt(PULSE_NS, carrier_ghz, frame)
            intervals = int(round(PULSE_NS / sample_dt))
            yield Case(
                label=f"single-qubit 20 ns Rabi {frame}",
                run=lambda frame=frame: sx.run_compiled_drive(
                    device,
                    frame=frame,
                    duration=PULSE_NS,
                    shape="cosine",
                    peak_amp=0.25,
                    phase=0.0,
                ).result,
                context={
                    "dimension": 3,
                    "frame": frame,
                    "duration_ns": PULSE_NS,
                    "sample_dt_ns": sample_dt,
                    "n_times": intervals + 1,
                    "n_cases": 1,
                    "evolutions": 1,
                    "compiler_path": True,
                },
            )

        for frame in ("rotating", "lab"):
            sample_dt = _sample_dt(PULSE_NS, 4.907507488245868, frame)
            yield _two_qubit_callable(
                TWO_QUBIT_LEVELS,
                2,
                frame,
                PULSE_NS,
                0.25,
                sample_dt,
            )

        dense_duration = 2.0
        dense_carrier = 4.929546317254213
        for frame in ("rotating", "lab"):
            sample_dt = _sample_dt(dense_duration, dense_carrier, frame)
            yield _two_qubit_callable(
                DENSE_LEVELS,
                DENSE_MODES,
                frame,
                dense_duration,
                0.25,
                sample_dt,
            )


BENCH = CarrierFrameCostBench()
