"""Typed builder for Suqu IR (version 1).

Every operation carries ``index`` equal to its position in the array, and all
operands refer strictly backwards.  The engine requires *all* keys of an
operation to be present (a missing key is a hard error, not a default), so this
builder always emits the full key set with ``null``/``[]`` where a value is
unused.

The validation here mirrors the engine's own checks, so a malformed program is
rejected in Python with a clear message instead of costing a subprocess round
trip and a terse C++ error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "IR_VERSION",
    "OPERATOR_KINDS",
    "Program",
    "decode_complex",
    "decode_matrix",
    "decode_vector",
    "encode_complex",
    "encode_matrix",
    "encode_vector",
    "level_product",
    "suqu_error_message",
]

IR_VERSION = 1

#: Operator kinds accepted by ``build_operator`` (see ``sparse_local_operator``
#: in ``cpp/src/engine.cpp``).  ``number`` is the occupation ``a^dag a``;
#: ``charge`` is ``-i(a - a^dag)/2``; ``phase`` is ``a + a^dag``.
OPERATOR_KINDS = (
    "identity",
    "number",
    "annihilation",
    "creation",
    "phase",
    "charge",
)

#: Largest tensor dimension the engine will agree to build, mirroring the
#: ``Eigen::Index`` overflow guard in ``checked_level_product``.
_MAX_LEVEL_PRODUCT = 2**62


def level_product(nlevel: Sequence[int]) -> int:
    """Total dimension of the tensor space, validating like the engine does."""
    levels = list(nlevel)
    if not levels:
        raise ValueError("nlevel must not be empty")
    total = 1
    for level in levels:
        if int(level) != level:
            raise ValueError(f"nlevel entries must be integers, got {level!r}")
        level = int(level)
        if level <= 0:
            raise ValueError(f"nlevel entries must be positive, got {level}")
        if total > _MAX_LEVEL_PRODUCT // level:
            raise ValueError("nlevel product is too large for the engine")
        total *= level
    return total


def encode_complex(value: complex) -> float | dict[str, float]:
    """Real shorthand for zero imaginary part, ``{"re","im"}`` otherwise."""
    value = complex(value)
    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        raise ValueError(f"IR scalars must be finite, got {value!r}")
    if value.imag == 0.0:
        return float(value.real)
    return {"re": float(value.real), "im": float(value.imag)}


def decode_complex(value: Any) -> complex:
    """Decode a real number or {"re","im"} object into a complex number."""
    if isinstance(value, (int, float)):
        return complex(value)
    if isinstance(value, dict):
        return complex(value.get("re", 0.0), value.get("im", 0.0))
    raise TypeError(f"not a Suqu scalar: {value!r}")


def encode_vector(vector: Sequence[complex] | np.ndarray) -> list[Any]:
    """Encode a vector as a flat JSON array of canonical scalars."""
    return [encode_complex(entry) for entry in np.ravel(np.asarray(vector, dtype=complex))]


def encode_matrix(matrix: Sequence[Sequence[complex]] | np.ndarray) -> list[list[Any]]:
    """Encode a finite 2-D matrix as nested JSON arrays of canonical scalars."""
    array = np.asarray(matrix, dtype=complex)
    if array.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {array.shape}")
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError("matrix entries must be finite")
    return [[encode_complex(entry) for entry in row] for row in array]


def decode_vector(values: Iterable[Any]) -> list[complex]:
    """Decode a JSON vector into a Python list of complex numbers."""
    return [decode_complex(value) for value in values]


def decode_matrix(rows: Iterable[Iterable[Any]]) -> np.ndarray:
    """Decode nested JSON arrays into a complex NumPy matrix."""
    return np.array([[decode_complex(entry) for entry in row] for row in rows], dtype=complex)


@dataclass
class Program:
    """An IR program being assembled.

    Operand indices are validated as they are added: an operation may only
    refer to slots that already exist, which is exactly the engine's
    "all operands refer backward" rule.
    """

    operations: list[dict[str, Any]] = field(default_factory=list)

    # Shape/label bookkeeping, kept in sync by ``_record``. The engine is the
    # final authority on shapes; these exist to fail fast with a clear message
    # instead of shipping a large program that the engine rejects.
    _shapes: dict[int, tuple[int, int]] = field(default_factory=dict)
    _labels: set[str] = field(default_factory=set)

    # -- low level --------------------------------------------------------
    @property
    def last_index(self) -> int:
        """Slot index of the most recently emitted operation (-1 if empty)."""
        return len(self.operations) - 1

    def _add(self, payload: dict[str, Any]) -> int:
        """Append an operation with its positional index and update shape bookkeeping."""
        index = len(self.operations)
        payload = dict(payload)
        payload["index"] = index
        self.operations.append(payload)
        self._record(index, payload)
        return index

    def _record(self, index: int, payload: dict[str, Any]) -> None:
        """Track the (rows, cols) shape of every slot that has one."""
        op = payload["op"]
        if op == "literal_matrix":
            rows = len(payload["matrix"])
            cols = len(payload["matrix"][0]) if rows else 0
            self._shapes[index] = (rows, cols)
        elif op in ("identity",):
            size = level_product(payload["nlevel"])
            self._shapes[index] = (size, size)
        elif op in ("build_operator",):
            size = level_product(payload["nlevel"])
            self._shapes[index] = (size, size)
        elif op in ("matmul", "add"):
            first = self._shapes.get(payload["operands"][0])
            self._shapes[index] = first
        elif op in ("scale", "truncate"):
            self._shapes[index] = self._shapes.get(payload["operand"])

    def shape_of(self, operand: int) -> tuple[int, int] | None:
        """Known ``(rows, cols)`` for an operand slot, or ``None`` if unknown."""
        return self._shapes.get(int(operand))

    def _require(self, operand: int, *, what: str) -> int:
        """Assert ``operand`` refers to an already-emitted operation."""
        operand = int(operand)
        if operand < 0 or operand >= len(self.operations):
            raise ValueError(
                f"{what} refers to slot {operand}, which does not exist yet "
                f"(program has {len(self.operations)} operations)"
            )
        return operand

    def to_json(self) -> dict[str, Any]:
        """Return the complete IR document (version 1, operations array)."""
        return {"version": IR_VERSION, "operations": list(self.operations)}

    def to_text(self, *, indent: int | None = None) -> str:
        """Serialize the IR document to strict JSON (NaN/Infinity rejected)."""
        return json.dumps(self.to_json(), allow_nan=False, indent=indent)

    # -- producers --------------------------------------------------------
    def literal_matrix(self, matrix: Sequence[Sequence[complex]] | np.ndarray) -> int:
        """Emit a literal (small) square matrix, e.g. a hand-built Hamiltonian.

        Only square matrices are accepted: the engine's ``literal_matrix``
        produces a *matrix* value, and every operation that consumes one
        (``evolve``, ``expectation``, ``matmul``) requires a square operator.
        Kets are supplied through ``evolve(initial_state=...)`` instead, because
        the IR has no vector literal.
        """
        array = np.asarray(matrix)
        if array.ndim != 2:
            raise ValueError(f"literal_matrix must be 2-D, got shape {array.shape}")
        if array.shape[0] != array.shape[1]:
            raise ValueError(
                f"literal_matrix must be square, got shape {array.shape}; "
                "the IR has no rectangular matrix literal"
            )
        return self._add({"op": "literal_matrix", "matrix": encode_matrix(matrix)})

    def build_operator(
        self,
        *,
        kind: str,
        nlevel: Sequence[int],
        qubit_index: int = 0,
    ) -> int:
        """Embed a single-mode Fock operator in the ``nlevel`` tensor space.

        ``qubit_index`` selects the mode; subsystem 0 is the leftmost/slowest
        tensor factor, matching the engine's convention.
        """
        if kind not in OPERATOR_KINDS:
            raise ValueError(
                f"unknown operator kind {kind!r}; expected one of {OPERATOR_KINDS}"
            )
        levels = _clean_nlevel(nlevel)
        qubit_index = int(qubit_index)
        if qubit_index < 0 or qubit_index >= len(levels):
            raise ValueError(
                f"qubit_index {qubit_index} is outside nlevel of length {len(levels)}"
            )
        return self._add(
            {
                "op": "build_operator",
                "kind": kind,
                "nlevel": levels,
                "qubit_index": qubit_index,
            }
        )

    def evolve(
        self,
        *,
        static_hamiltonian_operand: int,
        drive_operands: Sequence[int] = (),
        drive_samples: Sequence[Sequence[complex]] = (),
        time_points: Sequence[float],
        initial_state: Sequence[complex] | None,
        collapse_operands: Sequence[int] = (),
        collapse_operators: Sequence[Sequence[Sequence[complex]]] = (),
    ) -> int:
        """Time-evolve from ``initial_state`` (or the ground state when ``None``).

        With no collapse operators the engine integrates the Schrodinger
        equation and returns kets; with any, it integrates the Lindblad master
        equation and returns density matrices. Collapse operators may be given
        literally (``collapse_operators``) or as references to earlier matrix
        slots (``collapse_operands``); both are concatenated.
        """
        times = [float(point) for point in time_points]
        if len(times) < 2:
            raise ValueError("evolve needs at least two time points")
        if not np.all(np.isfinite(times)):
            raise ValueError("evolve time_points must be finite")
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("evolve time_points must be strictly increasing")

        static = self._require(static_hamiltonian_operand, what="static_hamiltonian_operand")
        drives = [self._require(op, what="drive_operands") for op in drive_operands]
        collapses = [self._require(op, what="collapse_operands") for op in collapse_operands]

        if len(drive_samples) != len(drives):
            raise ValueError(
                f"{len(drives)} drive operators but {len(drive_samples)} sample series"
            )
        for series in drive_samples:
            if len(series) != len(times):
                raise ValueError(
                    f"drive sample series has {len(series)} points, time grid has {len(times)}"
                )
        if initial_state is not None and len(np.ravel(initial_state)) == 0:
            raise ValueError("initial_state must not be empty (use None for the ground state)")

        static_shape = self.shape_of(static)
        if static_shape and static_shape[0] != static_shape[1]:
            raise ValueError(
                f"static_hamiltonian_operand must be square, got shape {static_shape}"
            )
        if static_shape:
            dimension = static_shape[0]
            for label, index in [("drive", op) for op in drives] + [
                ("collapse", op) for op in collapses
            ]:
                operator_shape = self.shape_of(index)
                if operator_shape and operator_shape != static_shape:
                    raise ValueError(
                        f"{label} operator at slot {index} has shape {operator_shape}, "
                        f"expected {static_shape}"
                    )
            if initial_state is not None:
                size = int(np.ravel(initial_state).size)
                if size != dimension:
                    raise ValueError(
                        f"initial_state has {size} entries but the Hamiltonian "
                        f"dimension is {dimension}"
                    )

        return self._add(
            {
                "op": "evolve",
                # A literal matrix is never used here; the key must still exist.
                "static_hamiltonian": None,
                "static_hamiltonian_operand": static,
                "drive_operators": [],
                "drive_operands": drives,
                "drive_samples": [encode_vector(series) for series in drive_samples],
                "time_points": times,
                "initial_state": None if initial_state is None else encode_vector(initial_state),
                "collapse_operators": [encode_matrix(op) for op in collapse_operators],
                "collapse_operands": collapses,
            }
        )

    def expectation(self, *, state: int, operator: int) -> int:
        """``<psi|O|psi>`` for a ket, or per-time ``<psi(t)|O|psi(t)>``.

        The engine rejects a density-matrix state here, so a
        ``density_evolution`` operand has to be post-processed in Python.
        """
        state_index = self._require(state, what="expectation state")
        operator_index = self._require(operator, what="expectation operator")
        op_shape = self.shape_of(operator_index)
        if op_shape and op_shape[0] != op_shape[1]:
            raise ValueError(
                f"expectation operator must be square, got shape {op_shape}"
            )
        return self._add(
            {"op": "expectation", "state": state_index, "operator": operator_index}
        )

    def matmul(self, operands: Sequence[int]) -> int:
        """Matrix product of two or more earlier matrices."""
        checked = [self._require(op, what="matmul operands") for op in operands]
        if not checked:
            raise ValueError("matmul requires at least one operand")
        for left, right in zip(checked, checked[1:]):
            left_shape = self.shape_of(left)
            right_shape = self.shape_of(right)
            if left_shape and right_shape and left_shape[1] != right_shape[0]:
                raise ValueError(
                    f"matmul dimension mismatch: {left_shape} @ {right_shape}"
                )
        return self._add({"op": "matmul", "operands": checked})

    def scale(self, operand: int, factor: complex) -> int:
        """Multiply an earlier matrix value by a complex scalar."""
        return self._add(
            {
                "op": "scale",
                "operand": self._require(operand, what="scale operand"),
                "factor": encode_complex(factor),
            }
        )

    def add(self, operands: Sequence[int]) -> int:
        """Sum earlier matrix values after checking their recorded shapes agree."""
        checked = [self._require(op, what="add operands") for op in operands]
        if not checked:
            raise ValueError("add requires at least one operand")
        shapes = [self.shape_of(op) for op in checked]
        known = [shape for shape in shapes if shape]
        if len(set(known)) > 1:
            raise ValueError(f"add dimension mismatch: operands have shapes {known}")
        return self._add({"op": "add", "operands": checked})

    def store(self, label: str, operand: int) -> int:
        """Attach a unique result label to an earlier value for engine output."""
        if not label:
            raise ValueError("result label must be non-empty")
        if label in self._labels:
            raise ValueError(f"result label {label!r} is already used in this program")
        self._labels.add(label)
        return self._add(
            {
                "op": "store_result",
                "label": label,
                "operand": self._require(operand, what="store_result operand"),
            }
        )


def _clean_nlevel(nlevel: Sequence[int]) -> list[int]:
    """Normalize a level list and run the same positivity/overflow checks as the engine."""
    levels = [int(level) for level in nlevel]
    level_product(levels)  # validates positivity and overflow
    return levels


def suqu_error_message(stderr: str) -> str:
    """Extract the engine's message from its stderr, dropping the prefix."""
    text = (stderr or "").strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("error:"):
            return line[len("error:") :].strip()
    return lines[-1]
