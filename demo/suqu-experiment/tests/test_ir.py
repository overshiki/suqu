"""IR builder tests: every implemented operation, and validation that matches
the engine's own rules.

The final section deliberately reassembles into raw JSON the exact programs the
builder rejects and sends them to ``suqu_engine``, so the builder's rules are
pinned against the engine rather than against my reading of it.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment.ir import Program, decode_matrix, decode_vector, level_product
from suqu_experiment.run import Engine, find_engine, suqu_error_message


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def run_single(build) -> sx.SuquResult:
    program = Program()
    build(program)
    return Engine().run(program)


def engine_rejects(program_json: dict) -> tuple[int, str]:
    """Run raw JSON through the engine and return (returncode, stderr)."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "program.json"
        path.write_text(json.dumps(program_json))
        result = subprocess.run(
            [str(find_engine()), str(path)], text=True, capture_output=True
        )
    return result.returncode, result.stderr


# --------------------------------------------------------------------------
# 1. literal_matrix and store_result
# --------------------------------------------------------------------------
def test_literal_matrix_and_store() -> None:
    result = run_single(lambda p: p.store("z", p.literal_matrix(np.diag([1.0, -1.0]))))
    assert decode_matrix(result.values["z"]).tolist() == [[1, 0], [0, -1]]


def test_literal_matrix_encodes_real_and_complex() -> None:
    matrix = np.array([[1.0, 0.0], [0.0, 2.0j]])
    program = Program()
    index = program.literal_matrix(matrix)
    raw = program.to_json()["operations"][index]["matrix"]
    # Real entries stay plain numbers; complex entries use {re, im}.
    assert raw[0][0] == 1.0
    assert raw[1][1] == {"re": 0.0, "im": 2.0}


def test_literal_matrix_rejects_non_square_and_non_2d() -> None:
    with pytest.raises(ValueError):
        Program().literal_matrix(np.zeros(3))
    with pytest.raises(ValueError):
        Program().literal_matrix(np.zeros((2, 3)))


def test_store_rejects_unknown_slot() -> None:
    with pytest.raises(ValueError, match="does not exist"):
        Program().store("x", 5)


def test_store_rejects_duplicate_label() -> None:
    program = Program()
    slot = program.literal_matrix(np.eye(2))
    program.store("dup", slot)
    with pytest.raises(ValueError, match="already used"):
        program.store("dup", slot)


# --------------------------------------------------------------------------
# 2. build_operator: all six kinds, with the documented definitions
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kind, expected",
    [
        ("identity", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("number", [[0, 0, 0], [0, 1, 0], [0, 0, 2]]),
        ("annihilation", [[0, 1, 0], [0, 0, np.sqrt(2)], [0, 0, 0]]),
        ("creation", [[0, 0, 0], [1, 0, 0], [0, np.sqrt(2), 0]]),
        ("phase", [[0, 1, 0], [1, 0, np.sqrt(2)], [0, np.sqrt(2), 0]]),
        ("charge", [[0, -0.5j, 0], [0.5j, 0, -0.5j * np.sqrt(2)], [0, 0.5j * np.sqrt(2), 0]]),
    ],
)
def test_build_operator_kinds(kind: str, expected: list) -> None:
    result = run_single(lambda p: p.store("op", p.build_operator(kind=kind, nlevel=[3])))
    actual = decode_matrix(result.values["op"])
    np.testing.assert_allclose(actual, np.array(expected, dtype=complex), atol=1e-12)


def test_charge_is_hermitian_and_matches_documented_normalisation() -> None:
    """charge = -i(a - a^dag)/2, so its (0,1) element is -i/2 (schema section 4)."""
    result = run_single(lambda p: p.store("c", p.build_operator(kind="charge", nlevel=[2])))
    actual = decode_matrix(result.values["c"])
    np.testing.assert_allclose(actual, np.array([[0, -0.5j], [0.5j, 0]]), atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)


# --------------------------------------------------------------------------
# 3. Tensor ordering: subsystem 0 is the slowest-varying index
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode, expected_diag",
    [
        (0, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
        (1, [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]),
        (2, [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
    ],
)
def test_tensor_ordering(mode: int, expected_diag: list) -> None:
    result = run_single(
        lambda p: p.store("n", p.build_operator(kind="number", nlevel=[2, 3, 2], qubit_index=mode))
    )
    diag = np.diag(decode_matrix(result.values["n"]).real)
    np.testing.assert_allclose(diag, expected_diag)


# --------------------------------------------------------------------------
# 4. matmul / scale / add / expectation
# --------------------------------------------------------------------------
def test_matmul_scale_add() -> None:
    program = Program()
    number = program.build_operator(kind="number", nlevel=[3])
    doubled = program.scale(number, 2.0)
    summed = program.add([doubled, number])
    squared = program.matmul([number, number])
    program.store("sum", summed)
    program.store("square", squared)
    result = Engine().run(program)
    np.testing.assert_allclose(np.diag(decode_matrix(result.values["sum"]).real), [0, 3, 6])
    np.testing.assert_allclose(np.diag(decode_matrix(result.values["square"]).real), [0, 1, 4])


def test_literal_matrix_rejects_rectangular() -> None:
    """The IR has no rectangular matrix literal, so the builder refuses early."""
    program = Program()
    with pytest.raises(ValueError, match="square"):
        program.literal_matrix(np.zeros((2, 3)))


def test_build_operator_rejects_out_of_range_qubit_index() -> None:
    program = Program()
    with pytest.raises(ValueError, match="outside nlevel"):
        program.build_operator(kind="number", nlevel=[2], qubit_index=1)


def test_add_rejects_incompatible_shapes() -> None:
    program = Program()
    left = program.literal_matrix(np.zeros((2, 2)))
    right = program.literal_matrix(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="shape"):
        program.add([left, right])


def test_evolve_closed_system_pi_pulse() -> None:
    """H = 0 and a two-level coupling 0.157 give sin^2(0.157*20) = 1."""
    program = Program()
    static = program.literal_matrix(np.zeros((2, 2)))
    drive = program.literal_matrix(np.array([[0, 0.5j], [-0.5j, 0]]))
    times = np.arange(0.0, 21.0, 1.0)
    program.evolve(
        static_hamiltonian_operand=static,
        drive_operands=[drive],
        drive_samples=[[0.157] * len(times)],
        time_points=times,
        initial_state=[1.0, 0.0],
    )
    program.store("evolution", program.last_index)
    payload = Engine().run(program).values["evolution"]
    assert payload["kind"] == "evolution"
    final = decode_vector(payload["states"][-1])
    assert abs(final[1]) ** 2 == pytest.approx(1.0, abs=1e-6)


def test_evolve_open_system_amplitude_damping() -> None:
    """collapse L = sigma_minus gives rho11 = exp(-t) and unit trace."""
    program = Program()
    static = program.literal_matrix(np.zeros((2, 2)))
    lowering = program.literal_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    times = [0.0, 1.0, 2.0]
    program.evolve(
        static_hamiltonian_operand=static,
        drive_operands=[],
        drive_samples=[],
        time_points=times,
        initial_state=[0.0, 1.0],
        collapse_operands=[lowering],
    )
    program.store("density", program.last_index)
    payload = Engine().run(program).values["density"]
    assert payload["kind"] == "density_evolution"
    for time, rho in zip(payload["time_points"], payload["densities"]):
        matrix = decode_matrix(rho)
        assert matrix[1, 1].real == pytest.approx(np.exp(-time))
        assert np.trace(matrix).real == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 6. Builder validation: each rule, and agreement with the engine
# --------------------------------------------------------------------------
def test_level_product_validation() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        level_product([])
    with pytest.raises(ValueError, match="must be positive"):
        level_product([0])
    with pytest.raises(ValueError, match="must be positive"):
        level_product([2, -1])
    assert level_product([2, 3]) == 6


def test_build_operator_rejects_bad_kind_and_mode() -> None:
    program = Program()
    with pytest.raises(ValueError, match="unknown operator kind"):
        program.build_operator(kind="bogus", nlevel=[2])
    with pytest.raises(ValueError, match="outside nlevel"):
        program.build_operator(kind="number", nlevel=[2], qubit_index=3)


def test_evolve_validation() -> None:
    program = Program()
    static = program.literal_matrix(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="at least two time points"):
        program.evolve(
            static_hamiltonian_operand=static, drive_operands=[], drive_samples=[],
            time_points=[1.0], initial_state=None,
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        program.evolve(
            static_hamiltonian_operand=static, drive_operands=[], drive_samples=[],
            time_points=[1.0, 1.0], initial_state=None,
        )
    drive = program.literal_matrix(np.eye(2))
    with pytest.raises(ValueError, match="drive sample series"):
        program.evolve(
            static_hamiltonian_operand=static, drive_operands=[drive],
            drive_samples=[[1.0, 2.0, 3.0]], time_points=[0.0, 1.0], initial_state=None,
        )
    with pytest.raises(ValueError, match="sample series"):
        program.evolve(
            static_hamiltonian_operand=static, drive_operands=[drive],
            drive_samples=[], time_points=[0.0, 1.0], initial_state=None,
        )


def test_operand_must_refer_backwards() -> None:
    with pytest.raises(ValueError, match="does not exist"):
        Program().expectation(state=0, operator=0)


@pytest.mark.parametrize(
    "name, program_json, engine_fragment",
    [
        (
            "unknown kind",
            {"version": 1, "operations": [
                {"op": "build_operator", "kind": "bogus", "nlevel": [2], "qubit_index": 0, "index": 0}]},
            "unknown operator kind",
        ),
        (
            "qubit_index out of range",
            {"version": 1, "operations": [
                {"op": "build_operator", "kind": "number", "nlevel": [2], "qubit_index": 3, "index": 0}]},
            "outside nlevel",
        ),
        (
            "empty nlevel",
            {"version": 1, "operations": [{"op": "identity", "nlevel": [], "index": 0}]},
            "nlevel must not be empty",
        ),
        (
            "non-positive level",
            {"version": 1, "operations": [{"op": "identity", "nlevel": [0], "index": 0}]},
            "must be positive",
        ),
        (
            "forward operand",
            {"version": 1, "operations": [
                {"op": "store_result", "label": "x", "operand": 0, "index": 0}]},
            "earlier slot",
        ),
        (
            "index mismatch",
            {"version": 1, "operations": [{"op": "identity", "nlevel": [2], "index": 5}]},
            "array position",
        ),
    ],
)
def test_builder_rules_match_the_engine(name: str, program_json: dict, engine_fragment: str) -> None:
    """For each rule the builder enforces, the engine rejects the same program.

    This pins the builder to the engine's behaviour instead of to my reading of
    the schema: if the engine's rules change, this test fails.
    """
    returncode, stderr = engine_rejects(program_json)
    assert returncode != 0, f"engine unexpectedly accepted {name}"
    assert engine_fragment in suqu_error_message(stderr)
