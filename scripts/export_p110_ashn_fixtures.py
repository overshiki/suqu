#!/usr/bin/env python3
"""Export independent NumPy/SciPy fixtures for P110 AshN IR lowering.

The lowering emits the calibrated AshN effective pair model as literal 4x4
matrices driven by sampled local/calibrated controls in an existing IR v1
Evolve operation.  Every reference state below is computed independently with
SciPy DOP853 integration of the documented effective model:

    H_rot(t) = g (XX+YY)/2 + Delta(t) (ZI+IZ)/2
               + Omega1(t) XI/2 + Omega2(t) IX/2
               + local phase-controlled single-qubit calibrated drives

with q0 left tensor q1 right, angular units 2*pi*GHz (rad/ns), durations in
ns, and U(tau)=exp(-i int H dt).  The lab-frame reference uses

    H_lab(t) = omega_c (ZI+IZ)/2 + H_rot,lab(t)

where local drive phases advance by omega_c t.  The calibrated B/AshN pair
pulse controls are active only during their scheduled pulse windows; local
single-qubit pulses use their calibrated envelopes; synchronized channels in
one block run concurrently and the block duration is the maximum active
duration.  No pysuqu, QuTiP, or project engine output is used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402

PI = float(np.pi)
TWO_PI = 2.0 * PI

I2 = np.eye(2, dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

XI = np.kron(X, I2)
YI = np.kron(Y, I2)
IX = np.kron(I2, X)
IY = np.kron(I2, Y)
ZI = np.kron(Z, I2)
IZ = np.kron(I2, Z)
XX = np.kron(X, X)
YY = np.kron(Y, Y)

HALF_XI = 0.5 * XI
HALF_YI = 0.5 * YI
HALF_IX = 0.5 * IX
HALF_IY = 0.5 * IY
HALF_EXCHANGE = 0.5 * (XX + YY)
HALF_DETUNING = 0.5 * (ZI + IZ)


def cjson(value: complex) -> dict:
    return {"re": float(np.real(value)), "im": float(np.imag(value))}


def json_vector(vector: np.ndarray) -> list:
    return [cjson(complex(value)) for value in vector]


def calibration_document(frame: str) -> dict:
    # Calibrated cosine envelopes with duration 20/40 ns and peak 0.025 GHz:
    # area = 0.025 * 20 * 1/2 = 0.25 cyclic -> exp(-i pi/4 X) ideal PiHalf;
    # 0.025 * 40 * 1/2 = 0.5 cyclic -> exp(-i pi/2 X) ideal Pi.
    envelope_pi_half = {
        "shape": "cosine",
        "duration_ns": 20.0,
        "peak_amp": 0.025,
        "sigma": 5.0,
    }
    envelope_pi = {
        "shape": "cosine",
        "duration_ns": 40.0,
        "peak_amp": 0.025,
        "sigma": 10.0,
    }
    return {
        "frame": frame,
        "levels": [2, 2],
        "qubits": {
            "Q0": {
                "mode": 0,
                "frequency_ghz": 4.0,
                "pi_half": dict(envelope_pi_half),
                "pi": dict(envelope_pi),
            },
            "Q1": {
                "mode": 1,
                "frequency_ghz": 4.0,
                "pi_half": dict(envelope_pi_half),
                "pi": dict(envelope_pi),
            },
        },
        "pairs": {
            "P01": {
                "qubits": ["Q0", "Q1"],
                "resonance_ghz": 4.0,
                "exchange_over_2pi_ghz": 0.00625,
                "b": {
                    "omega1_over_2pi_ghz": 0.0139875,
                    "omega2_over_2pi_ghz": 0.0,
                    "detuning_over_2pi_ghz": 0.0,
                    "duration_ns": 40.0,
                },
                "ashn": {
                    "omega1_over_2pi_ghz": 0.01,
                    "omega2_over_2pi_ghz": 0.005,
                    "detuning_over_2pi_ghz": 0.0,
                    "duration_ns": 30.0,
                },
            }
        },
    }


def baseband(envelope: dict, local_ns: float) -> float:
    shape = envelope["shape"]
    duration = float(envelope["duration_ns"])
    if shape == "cosine":
        return 0.5 * (1.0 - math.cos(TWO_PI * local_ns / duration))
    if shape == "square":
        return 1.0
    if shape == "gaussian":
        sigma = float(envelope.get("sigma", duration / 4.0))
        return math.exp(-0.5 * ((local_ns - 0.5 * duration) / sigma) ** 2)
    if shape == "triangle":
        t = min(max(local_ns / duration, 0.0), 1.0)
        return 1.0 - abs(2.0 * t - 1.0)
    raise ValueError(f"unsupported envelope shape {shape!r}")


def controls_from_pair(pair: dict, profile: str) -> dict:
    raw = pair[profile]
    return {
        "omega1": TWO_PI * float(raw["omega1_over_2pi_ghz"]),
        "omega2": TWO_PI * float(raw["omega2_over_2pi_ghz"]),
        "detuning": TWO_PI * float(raw["detuning_over_2pi_ghz"]),
        "duration": float(raw["duration_ns"]),
    }


def controls_from_operation(op: dict) -> dict:
    source = op.get("parameters", op)
    return {
        "omega1": TWO_PI * float(source["omega1_over_2pi_ghz"]),
        "omega2": TWO_PI * float(source["omega2_over_2pi_ghz"]),
        "detuning": TWO_PI * float(source["detuning_over_2pi_ghz"]),
        "duration": float(source["duration_ns"]),
    }


def split_blocks(operations: list) -> list[list[dict]]:
    blocks: list[list[dict]] = []
    current: list[dict] = []
    for op in operations:
        current.append(op)
        if op["op"] == "Ashn.Barrier":
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def instruction_event(op: dict, calibration: dict, pair: dict) -> dict | None:
    name = op["op"]
    if name in ("Ashn.Barrier", "Ashn.Measure"):
        return None
    if name == "Ashn.Idle":
        return {"kind": "idle", "duration": float(op["duration_ns"])}
    if name in ("Ashn.PiHalf", "Ashn.Pi"):
        qubit = op["qubits"][0]
        gate_key = "pi_half" if name == "Ashn.PiHalf" else "pi"
        envelope = calibration["qubits"][qubit][gate_key]
        return {
            "kind": "single",
            "qubit": qubit,
            "envelope": envelope,
            "phase": float(op.get("phase_rad", 0.0)),
            "duration": float(envelope["duration_ns"]),
        }
    if name == "Ashn.B":
        controls = controls_from_pair(pair, "b")
        return {"kind": "pair", "controls": controls, "duration": controls["duration"]}
    if name == "Ashn.AshN":
        controls = controls_from_operation(op)
        return {"kind": "pair", "controls": controls, "duration": controls["duration"]}
    raise ValueError(f"unsupported operation {name!r}")


class Model:
    def __init__(self, calibration: dict):
        self.calibration = calibration
        self.frame = calibration["frame"]
        self.pair = calibration["pairs"]["P01"]
        self.q0, self.q1 = self.pair["qubits"]
        self.exchange = TWO_PI * float(self.pair["exchange_over_2pi_ghz"])
        self.carrier = TWO_PI * float(self.pair["resonance_ghz"])

    def sample_single(self, event: dict, absolute_t: float) -> tuple[int, float, float]:
        side = 0 if event["qubit"] == self.q0 else 1
        local = absolute_t - event["start"]
        envelope = event["envelope"]
        duration = float(envelope["duration_ns"])
        if local < 0.0 or local >= duration:
            return side, 0.0, 0.0
        cyclic = float(envelope["peak_amp"]) * baseband(envelope, local)
        angular = TWO_PI * cyclic
        return side, angular * math.cos(event["phase"]), angular * math.sin(event["phase"])

    def hamiltonian(self, absolute_t: float, active: list[dict]) -> np.ndarray:
        x0 = y0 = x1 = y1 = 0.0
        exchange = detuning = 0.0
        for event in active:
            kind = event["kind"]
            if kind == "single":
                local_t = absolute_t
                side, cx, cy = self.sample_single(event, local_t)
                if side == 0:
                    x0 += cx
                    y0 += cy
                else:
                    x1 += cx
                    y1 += cy
            elif kind == "pair":
                controls = event["controls"]
                exchange += self.exchange
                detuning += controls["detuning"]
                x0 += controls["omega1"]
                x1 += controls["omega2"]
        if self.frame == "lab":
            theta = self.carrier * absolute_t
            c = math.cos(theta)
            s = math.sin(theta)
            x0, y0 = x0 * c - y0 * s, x0 * s + y0 * c
            x1, y1 = x1 * c - y1 * s, x1 * s + y1 * c
            static = 0.5 * self.carrier * (ZI + IZ)
        else:
            static = np.zeros((4, 4), dtype=complex)
        return (
            static
            + x0 * HALF_XI
            + y0 * HALF_YI
            + x1 * HALF_IX
            + y1 * HALF_IY
            + exchange * HALF_EXCHANGE
            + detuning * HALF_DETUNING
        )

    def simulate(self, program: dict) -> tuple[np.ndarray, dict[str, float], list[str]]:
        blocks = split_blocks(program["operations"])
        state = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        clock = 0.0
        measured: list[str] = []
        for block in blocks:
            events: list[dict] = []
            for op in block:
                if op["op"] == "Ashn.Measure":
                    measured = list(op["qubits"])
                    continue
                event = instruction_event(op, self.calibration, self.pair)
                if event is None:
                    continue
                if event["kind"] == "idle":
                    block_duration_candidate = event["duration"]
                    # Idle is represented as a time-only interval; it affects
                    # block duration but adds no drive.
                    events.append(
                        {"kind": "idle", "start": clock, "end": clock + event["duration"]}
                    )
                    continue
                duration = float(event["duration"])
                event["start"] = clock
                event["end"] = clock + duration
                events.append(event)
            durations = [
                float(op["duration_ns"]) if op["op"] == "Ashn.Idle" else None
                for op in block
            ]
            durations = [d for d in durations if d is not None]
            event_end_times = [float(e["end"] - clock) for e in events if e["kind"] != "idle"]
            event_end_times += durations
            block_duration = max(event_end_times) if event_end_times else 0.0
            if block_duration <= 0.0:
                continue
            block_end = clock + block_duration
            breakpoints = sorted(
                {clock, block_end}
                | {float(e["end"]) for e in events if clock < float(e["end"]) < block_end}
            )
            for start, end in zip(breakpoints[:-1], breakpoints[1:]):
                if end <= start:
                    continue
                midpoint = 0.5 * (start + end)
                active = [
                    e
                    for e in events
                    if e["kind"] != "idle"
                    and float(e["start"]) <= start + 1.0e-12
                    and midpoint < float(e["end"])
                ]
                if not active:
                    continue

                def rhs(t: float, y: np.ndarray) -> np.ndarray:
                    return -1j * (self.hamiltonian(t, active) @ y)

                solution = solve_ivp(
                    rhs,
                    (start, end),
                    state,
                    method="DOP853",
                    rtol=1.0e-12,
                    atol=1.0e-14,
                )
                if not solution.success:
                    raise RuntimeError(solution.message)
                state = solution.y[:, -1]
            clock = block_end
        probabilities: dict[str, float] = {}
        if measured:
            width = len(measured)
            for outcome in range(1 << width):
                bits = format(outcome, f"0{width}b")
                label = (
                    f"measurement_{measured[0]}_{int(bits)}"
                    if width == 1
                    else f"measurement_{'_'.join(measured)}_{bits}"
                )
                probability = 0.0
                for index, amplitude in enumerate(state):
                    index_bits = format(index, "02b")
                    match = True
                    for position, qubit in enumerate(measured):
                        global_bit = 0 if qubit == self.q0 else 1
                        if index_bits[global_bit] != bits[position]:
                            match = False
                            break
                    if match:
                        probability += float(abs(amplitude) ** 2)
                probabilities[label] = probability
        return state, probabilities, measured


def u3_matrix(theta: float, phi: float, lam: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=complex,
    )


def make_case(
    name: str,
    frame: str,
    operations: list,
    tolerance: float,
    *,
    format_id: str = "ashn-json",
    abstract_matrix: np.ndarray | None = None,
) -> dict:
    calibration = calibration_document(frame)
    program = {"version": 1, "operations": operations}
    if format_id == "suqu-json":
        model = Model(calibration)
        # For abstract single-qubit gates, use the ideal target matrix after
        # calibrated ideal PiHalf/Pi envelopes; this checks the P109+P110 chain.
        reference_state = abstract_matrix @ np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        probabilities = {
            "measurement_Q0_0": float(abs(reference_state[0]) ** 2 + abs(reference_state[1]) ** 2),
            "measurement_Q0_1": float(abs(reference_state[2]) ** 2 + abs(reference_state[3]) ** 2),
        }
        measured = ["Q0"]
    else:
        model = Model(calibration)
        reference_state, probabilities, measured = model.simulate(program)
    return {
        "name": name,
        "format": format_id,
        "target": "ashn",
        "frame": frame,
        "calibration_name": frame,
        "program": program,
        "measured": measured,
        "expected_final_state": json_vector(reference_state),
        "expected_probabilities": probabilities,
        "state_tolerance": tolerance,
        "probability_tolerance": tolerance,
    }


def build_fixture() -> dict:
    cases = [
        make_case(
            "b_calibrated_rotating",
            "rotating",
            [
                {"op": "Ashn.B", "qubits": ["Q0", "Q1"]},
                {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                {"op": "Ashn.Measure", "qubits": ["Q0", "Q1"]},
            ],
            2.0e-6,
        ),
        make_case(
            "ashn_parameterized_rotating",
            "rotating",
            [
                {
                    "op": "Ashn.AshN",
                    "qubits": ["Q0", "Q1"],
                    "omega1_over_2pi_ghz": 0.01,
                    "omega2_over_2pi_ghz": 0.005,
                    "detuning_over_2pi_ghz": 0.002,
                    "duration_ns": 30.0,
                },
                {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                {"op": "Ashn.Measure", "qubits": ["Q0", "Q1"]},
            ],
            2.0e-6,
        ),
        make_case(
            "single_pi_half_rotating",
            "rotating",
            [
                {"op": "Ashn.PiHalf", "qubits": ["Q0"], "phase_rad": 0.2},
                {"op": "Ashn.Barrier", "qubits": ["Q0"]},
                {"op": "Ashn.Measure", "qubits": ["Q0"]},
            ],
            2.0e-6,
        ),
        make_case(
            "mixed_synchronized_rotating",
            "rotating",
            [
                {"op": "Ashn.PiHalf", "qubits": ["Q0"], "phase_rad": 0.2},
                {"op": "Ashn.Pi", "qubits": ["Q1"], "phase_rad": -0.3},
                {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                {
                    "op": "Ashn.AshN",
                    "qubits": ["Q0", "Q1"],
                    "omega1_over_2pi_ghz": 0.008,
                    "omega2_over_2pi_ghz": 0.004,
                    "detuning_over_2pi_ghz": -0.0015,
                    "duration_ns": 35.0,
                },
                {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                {"op": "Ashn.Measure", "qubits": ["Q0", "Q1"]},
            ],
            2.0e-6,
        ),
        make_case(
            "idle_rotating",
            "rotating",
            [
                {"op": "Ashn.PiHalf", "qubits": ["Q0"], "phase_rad": 0.1},
                {"op": "Ashn.Barrier", "qubits": ["Q0"]},
                {"op": "Ashn.Idle", "qubits": ["Q0"], "duration_ns": 15.0},
                {"op": "Ashn.Barrier", "qubits": ["Q0"]},
                {"op": "Ashn.Measure", "qubits": ["Q0"]},
            ],
            2.0e-6,
        ),
        make_case(
            "b_calibrated_lab",
            "lab",
            [
                {"op": "Ashn.B", "qubits": ["Q0", "Q1"]},
                {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                {"op": "Ashn.Measure", "qubits": ["Q0", "Q1"]},
            ],
            1.0e-4,
        ),
        make_case(
            "single_pi_half_lab",
            "lab",
            [
                {"op": "Ashn.PiHalf", "qubits": ["Q0"], "phase_rad": 0.2},
                {"op": "Ashn.Barrier", "qubits": ["Q0"]},
                {"op": "Ashn.Measure", "qubits": ["Q0"]},
            ],
            1.0e-4,
        ),
    ]

    # Abstract single-qubit gate through the full generic CLI path:
    # suqu-json -> P109 single-qubit pass -> P110 lowering -> engine.
    theta, phi, lam = 0.7, 0.2, -0.3
    single = np.kron(u3_matrix(theta, phi, lam), I2)
    cases.append(
        make_case(
            "abstract_u3_rotating",
            "rotating",
            [
                {
                    "op": "Abstract.U3",
                    "qubits": ["Q0"],
                    "theta": theta,
                    "phi": phi,
                    "lambda": lam,
                },
                {"op": "Abstract.Barrier", "qubits": ["Q0"]},
                {"op": "Abstract.Measure", "qubits": ["Q0"]},
            ],
            5.0e-5,
            format_id="suqu-json",
            abstract_matrix=single,
        )
    )

    multiple_pair_calibration = calibration_document("rotating")
    multiple_pair_calibration["qubits"]["Q2"] = {
        "mode": 2,
        "frequency_ghz": 4.0,
        "pi_half": multiple_pair_calibration["qubits"]["Q0"]["pi_half"],
        "pi": multiple_pair_calibration["qubits"]["Q0"]["pi"],
    }
    multiple_pair_calibration["pairs"]["P12"] = {
        "qubits": ["Q1", "Q2"],
        "resonance_ghz": 4.0,
        "exchange_over_2pi_ghz": 0.00625,
        "b": dict(multiple_pair_calibration["pairs"]["P01"]["b"]),
        "ashn": dict(multiple_pair_calibration["pairs"]["P01"]["ashn"]),
    }
    unsupported_levels_calibration = calibration_document("rotating")
    unsupported_levels_calibration["levels"] = [3, 3]

    rejections = [
        {
            "name": "foreign_target",
            "format": "ashn-json",
            "target": "qcis",
            "frame": "rotating",
            "program": {
                "version": 1,
                "operations": [
                    {"op": "Ashn.B", "qubits": ["Q0", "Q1"]},
                    {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                    {"op": "Ashn.Measure", "qubits": ["Q0", "Q1"]},
                ],
            },
            "expected_stderr": "compilation error",
        },
        {
            "name": "unknown_physical_operation",
            "format": "ashn-json",
            "target": "ashn",
            "frame": "rotating",
            "program": {
                "version": 1,
                "operations": [{"op": "Ashn.Bogus", "qubits": ["Q0"]}],
            },
            "expected_stderr": "unknown AshN physical operation",
        },
        {
            "name": "missing_calibration",
            "format": "ashn-json",
            "target": "ashn",
            "frame": "rotating",
            "program": {
                "version": 1,
                "operations": [{"op": "Ashn.Barrier", "qubits": ["Q0"]}],
            },
            "skip_calibration": True,
            "expected_stderr": "requires --calibration",
        },
        {
            "name": "multiple_pairs_in_program",
            "format": "ashn-json",
            "target": "ashn",
            "frame": "rotating",
            "program": {
                "version": 1,
                "operations": [
                    {"op": "Ashn.B", "qubits": ["Q0", "Q1"]},
                    {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1"]},
                    {"op": "Ashn.B", "qubits": ["Q1", "Q2"]},
                    {"op": "Ashn.Barrier", "qubits": ["Q0", "Q1", "Q2"]},
                    {"op": "Ashn.Measure", "qubits": ["Q0"]},
                ],
            },
            "calibration": multiple_pair_calibration,
            "expected_stderr": "only one configured AshN pair",
        },
        {
            "name": "unsupported_levels",
            "format": "ashn-json",
            "target": "ashn",
            "frame": "rotating",
            "program": {"version": 1, "operations": []},
            "calibration": unsupported_levels_calibration,
            "expected_stderr": "levels",
        },
    ]

    return {
        "schema": "suqu.p110.ashn-lowering.v1",
        "tolerance": {
            "rotating_state_absolute": 2.0e-6,
            "lab_state_absolute": 1.0e-4,
            "probability_absolute": 1.0e-4,
            "abstract_u3_state_absolute": 5.0e-5,
        },
        "calibrations": {
            "rotating": calibration_document("rotating"),
            "lab": calibration_document("lab"),
        },
        "provenance": trusted_provenance(
            "Independent SciPy DOP853 integration of the documented AshN "
            "effective pair Hamiltonian and calibrated local envelopes; "
            "ideal U3 arithmetic for the abstract single-qubit end-to-end case."
        ),
        "cases": cases,
        "rejections": rejections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output or (
        Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p110_ashn_lowering.json"
    )
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p110 ashn lowering fixture drift: {output}")
        print(f"p110 ashn lowering fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
