"""AshN B/SU(4) compilation + simulation scaling (9 and 36 logical qubits).

The AshN effective-pair lowering in ``suquc --target ashn`` is deliberately
pair-local (a calibrated 2x2 pair model).  This benchmark therefore uses
pair-factorised workloads: a 9-qubit register is four disjoint calibrated pairs
plus one single-qubit block (the single block uses a calibration pair with its
partner idle), and a 36-qubit register is eighteen disjoint pairs.  Each block
is compiled through ``suquc --format suqu-json --target ...`` and executed by
``suqu_engine``; the reported case time is the sum over all blocks.

The comparison target is the existing QCIS path: the same abstract
``suqu-json`` block is compiled with ``--target qcis`` using a matching
two-qubit QCIS calibration and coupled circuit, then simulated.
"""

from __future__ import annotations

import suqu_experiment as sx
from _harness import Case


class _BenchRun:
    def __init__(self, elapsed_s: float, blocks: int) -> None:
        self.elapsed_s = elapsed_s
        self.blocks = blocks


def _device() -> sx.Transmon:
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)


def _pairs(n_qubits: int) -> list[tuple[str, str]]:
    names = [f"Q{i:02d}" for i in range(1, n_qubits + 1)]
    pairs = [
        (names[i], names[i + 1]) for i in range(0, n_qubits - 1, 2)
    ]
    if n_qubits % 2 == 1:
        # Odd register: the final single-qubit block borrows the last pair
        # with an idle partner so the AshN pair model still has a calibration.
        pairs.append((names[-2], names[-1]))
    return pairs


def _blocks(n_qubits: int) -> list[tuple[str, str]]:
    names = [f"Q{i:02d}" for i in range(1, n_qubits + 1)]
    blocks = [
        (names[i], names[i + 1]) for i in range(0, n_qubits - 1, 2)
    ]
    if n_qubits % 2 == 1:
        blocks.append(("", names[-1]))
    return blocks


def _ashn_calibration(n_qubits: int) -> dict:
    device = _device()
    devices = {f"Q{i:02d}": device for i in range(1, n_qubits + 1)}
    pair_map = {
        f"P{index:02d}": pair
        for index, pair in enumerate(_pairs(n_qubits), start=1)
    }
    return sx.build_ashn_calibration(
        devices,
        pairs=pair_map,
        exchange_over_2pi_ghz=0.025,
        b_duration_ns=10.0,
        pi_half_duration_ns=5.0,
        pi_duration_ns=10.0,
        peak_amp=0.1,
    )


def _qcis_calibration(q0: str, q1: str | None) -> tuple[dict, dict | None]:
    device = _device()
    if q1 is None:
        calibration = sx.build_qcis_calibration(
            {q0: device},
            default_duration_ns=5.0,
            default_shape="cosine",
        )
        return calibration, None
    coupler = sx.QcisCoupler(
        "G01",
        (q0, q1),
        1,
        sx.make_envelope("cosine", 5.0, 0.001),
    )
    calibration = sx.build_qcis_calibration(
        {q0: device, q1: device},
        default_duration_ns=5.0,
        default_shape="cosine",
        couplers=[coupler],
    )
    circuit = {
        "structure_index": [1, 1],
        "capacitance": [[85e-15, -2e-15], [-2e-15, 95e-15]],
        "inductance": [[1e20, 1e20], [1e20, 1e20]],
        "resistance": [[10000.0, 10500.0], [10500.0, 11000.0]],
        "flux": [[0.0, 0.0], [0.0, 0.0]],
        "trunc_ener_level": [2, 2],
        "junc_ratio": [[1.2, 1.0], [1.0, 1.1]],
    }
    return calibration, circuit


def _program(q0: str, q1: str, gate: str) -> sx.AbstractProgram:
    program = sx.AbstractProgram()
    if not q0:
        program.u3(q1, 0.7, 0.2, -0.3)
    elif gate == "B":
        program.b(q0, q1)
    else:
        program.weil(q0, q1, 0.6, 0.3, 0.1)
    targets = (q0, q1) if q0 else (q1,)
    return program.barrier(*targets).measure(*targets)


def _prepared_ashn(n_qubits: int, gate: str):
    calibration = _ashn_calibration(n_qubits)
    items = []
    for q0, q1 in _blocks(n_qubits):
        items.append((_program(q0, q1, gate), calibration, None))
    return items


def _prepared_qcis(n_qubits: int, gate: str):
    items = []
    for q0, q1 in _blocks(n_qubits):
        if q0:
            calibration, circuit = _qcis_calibration(q0, q1)
        else:
            calibration, circuit = _qcis_calibration(q1, None)
        items.append((_program(q0, q1, gate), calibration, circuit))
    return items


def _run_prepared(target: str, items) -> _BenchRun:
    total = 0.0
    for program, calibration, circuit in items:
        result = sx.suqu.run_program(
            program,
            format="suqu-json",
            target=target,
            calibration=calibration,
            circuit=circuit,
        )
        total += float(result.result.elapsed_s)
    return _BenchRun(elapsed_s=total, blocks=len(items))


class AshNCompilationBench:
    """9- and 36-qubit pair-factorised AshN vs QCIS compilation/simulation."""

    def name(self) -> str:
        return "10_ashn_compilation"

    def budget_s(self) -> float:
        return 240.0

    def cases(self) -> list[Case]:
        cases: list[Case] = []
        for n_qubits in (9, 36):
            blocks = len(_blocks(n_qubits))
            for gate in ("B", "SU4"):
                for target, prepare in (
                    ("ashn", _prepared_ashn),
                    ("qcis", _prepared_qcis),
                ):
                    items = prepare(n_qubits, gate)
                    cases.append(
                        Case(
                            label=f"{target} {n_qubits}q {gate} ({blocks} blocks)",
                            run=lambda t=target, p=items: _run_prepared(t, p),
                            context={
                                "n_cases": blocks,
                                "n_qubits": n_qubits,
                                "n_blocks": blocks,
                                "gate": gate,
                                "target": target,
                            },
                        )
                    )
        return cases


BENCH = AshNCompilationBench()
