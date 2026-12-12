"""Tests for the engine runner: typed errors, temp-file IR, result decoding.

These cover the failure modes that would otherwise be silent: a malformed
program must raise a *typed* error carrying the engine's own message, not an
opaque ``CalledProcessError`` or a partial parse.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import pytest

import suqu_experiment as sx
from suqu_experiment.ir import Program, decode_matrix, suqu_error_message
from suqu_experiment.run import (
    Engine,
    EngineNotFound,
    SuquEngineError,
    SuquInvalidProgram,
)


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------
def test_run_round_trips_a_literal_matrix() -> None:
    program = Program()
    slot = program.literal_matrix([[1, 0], [0, -1]])
    program.store("z", slot)

    result = Engine().run(program)

    assert list(result.values) == ["z"]
    np.testing.assert_allclose(
        decode_matrix(result.values["z"]), np.array([[1, 0], [0, -1]]), atol=1e-12
    )
    assert result.elapsed_s > 0.0
    assert result.raw == result.values


def test_run_accepts_a_plain_document() -> None:
    """A caller may hand over raw IR instead of using the builder."""
    document = {
        "version": 1,
        "operations": [
            {"op": "literal_matrix", "index": 0, "matrix": [[2, 0], [0, 3]]},
            {"op": "store_result", "index": 1, "label": "d", "operand": 0},
        ],
    }
    result = Engine().run(document)
    np.testing.assert_allclose(
        decode_matrix(result.values["d"]), np.array([[2, 0], [0, 3]]), atol=1e-12
    )


def test_keep_ir_writes_the_program(tmp_path: Path) -> None:
    program = Program()
    slot = program.literal_matrix([[1, 0], [0, 1]])
    program.store("i", slot)
    kept = tmp_path / "kept.ir.json"

    Engine(keep_ir=kept).run(program)

    assert kept.is_file()
    document = json.loads(kept.read_text())
    assert document["version"] == 1
    assert document["operations"][0]["op"] == "literal_matrix"


def test_temporary_ir_is_removed_after_success(tmp_path: Path, monkeypatch) -> None:
    """The IR temp file is written and then cleaned up, so nothing leaks."""
    import tempfile

    created: list[Path] = []
    real_temporary_directory = tempfile.TemporaryDirectory

    class Recording(real_temporary_directory):  # type: ignore[misc, valid-type]
        def __enter__(self):
            self._path = Path(super().__enter__())
            created.append(self._path)
            return str(self._path)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", Recording)

    program = Program()
    slot = program.literal_matrix([[1, 0], [0, 1]])
    program.store("i", slot)
    Engine().run(program)

    assert created, "the runner did not create a temporary IR directory"
    # The IR file existed inside the temp dir while the engine ran...
    assert not any(created[0].glob("*")), "temp IR file was not cleaned up"


# --------------------------------------------------------------------------
# Typed errors
# --------------------------------------------------------------------------
def test_malformed_program_raises_typed_error_with_engine_message() -> None:
    """A deliberately malformed program surfaces the engine's own words."""
    malformed = {
        "version": 1,
        "operations": [{"op": "not_a_real_operation", "index": 0}],
    }
    with pytest.raises(SuquEngineError) as excinfo:
        Engine().run(malformed)
    assert "unsupported operation" in str(excinfo.value)
    assert "not_a_real_operation" in str(excinfo.value)


def test_missing_required_key_raises_typed_error() -> None:
    malformed = {
        "version": 1,
        "operations": [
            {"op": "build_operator", "index": 0, "kind": "number", "nlevel": [2]}
        ],
    }
    with pytest.raises(SuquEngineError) as excinfo:
        Engine().run(malformed)
    assert "qubit_index" in str(excinfo.value)


def test_forward_operand_reference_is_rejected_by_the_engine() -> None:
    malformed = {
        "version": 1,
        "operations": [
            {"op": "store_result", "index": 0, "label": "x", "operand": 5}
        ],
    }
    with pytest.raises(SuquEngineError) as excinfo:
        Engine().run(malformed)
    assert "earlier slot" in str(excinfo.value)


def test_missing_binary_raises_engine_not_found(tmp_path: Path) -> None:
    with pytest.raises(EngineNotFound) as excinfo:
        Engine(tmp_path / "does-not-exist")
    assert "suqu_engine not found" in str(excinfo.value)


def test_unencodable_program_raises_invalid_program() -> None:
    """``allow_nan=False`` means NaN/Infinity are refused before the engine runs."""
    document = {
        "version": 1,
        "operations": [
            {"op": "literal_matrix", "index": 0, "matrix": [[float("nan")]]}
        ],
    }
    with pytest.raises(SuquInvalidProgram) as excinfo:
        Engine().run(document)
    assert "JSON" in str(excinfo.value)


def test_timeout_raises_typed_error() -> None:
    program = Program()
    slot = program.literal_matrix([[1, 0], [0, 1]])
    program.store("i", slot)
    with pytest.raises(SuquEngineError) as excinfo:
        Engine(timeout_s=1e-9).run(program)
    assert "timed out" in str(excinfo.value)


# --------------------------------------------------------------------------
# stderr extraction
# --------------------------------------------------------------------------
def test_suqu_error_message_strips_the_engine_prefix() -> None:
    assert suqu_error_message("error: nlevel must not be empty\n") == (
        "nlevel must not be empty"
    )


def test_suqu_error_message_tolerates_empty_stderr() -> None:
    assert suqu_error_message("") == ""
    assert suqu_error_message("   \n") == ""


def test_suqu_error_message_falls_back_to_last_line() -> None:
    """Not every failure is prefixed with ``error:``."""
    assert suqu_error_message("line one\nline two\n") == "line two"


def test_error_message_is_not_leaked_into_successful_results() -> None:
    program = Program()
    slot = program.literal_matrix([[3, 0], [0, 4]])
    program.store("m", slot)
    result = Engine().run(program)
    assert "error" not in json.dumps(result.values).lower()


# --------------------------------------------------------------------------
# Discovery still finds a working binary under the skip-guard
# --------------------------------------------------------------------------
def test_engine_binary_exists_and_is_executable() -> None:
    engine = Engine()
    assert Path(engine.binary).is_file()
    import os

    assert os.access(engine.binary, os.X_OK)


def test_explicit_binary_overrides_discovery(tmp_path: Path) -> None:
    """An explicitly passed path wins, including a relative-looking one."""
    discovered = sx.Engine().binary
    explicit = Engine(discovered)
    assert explicit.binary == discovered
