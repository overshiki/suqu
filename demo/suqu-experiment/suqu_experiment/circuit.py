"""Circuit-derived device parameters, cross-checked through ``suquc``.

The demo's :class:`~suqu_experiment.device.Transmon` is specified by
``(Ec, Ej, El)`` in 2*pi*GHz.  The Suqu compiler works the other way: it takes
physical elements (capacitance, junction resistance, inductance) and derives
``Ec``/``Ej``/``El``.  This module inverts those relations so a device can be
sent through the real compiler and the resulting Hamiltonian compared with the
hand-built one.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .run import find_compiler

#: Constants used by the compiler (``suqu/lib/circuit.ml``); kept in sync so the
#: inversion is exact rather than approximate.
HBAR = 1.0545718176461565e-34
E_CHARGE = 1.602176634e-19
PHI0 = HBAR * math.pi / E_CHARGE
#: The compiler's junction-resistance prefactor (``convert_resistance_to_ej0``).
EJ0_PREFACTOR = 280e-9 * 1000.0

__all__ = [
    "CircuitError",
    "circuit_from_terms",
    "compiler_hamiltonian",
]


class CircuitError(RuntimeError):
    """The compiler could not be located or rejected the circuit."""


def circuit_from_terms(ec: float, ej: float, el: float) -> dict[str, Any]:
    """Invert a grounded single-node transmon's ``(Ec, Ej, El)`` to elements.

    ``ec``, ``ej`` and ``el`` are angular frequencies in 2*pi*GHz, matching the
    device module.  ``el`` must be positive; use a very large inductance to
    approximate the transmon limit.
    """
    for name, value in (("ec", ec), ("ej", ej), ("el", el)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite, got {value!r}")
    capacitance = E_CHARGE**2 / (2.0 * ec * 1e9 * HBAR)
    resistance = EJ0_PREFACTOR / (2.0 * E_CHARGE * 1e9 * ej)
    inductance = (PHI0 / 2.0 / math.pi) ** 2 / (el * HBAR * 1e9)
    return {
        "structure_index": [1],
        "capacitance": [[capacitance]],
        "inductance": [[inductance]],
        "resistance": [[resistance]],
        "flux": [[0.0]],
        "trunc_ener_level": [3],
        "junc_ratio": [[1.0]],
    }


def compiler_hamiltonian(
    circuit: dict[str, Any],
    *,
    levels: int = 3,
    compiler: str | Path | None = None,
) -> np.ndarray:
    """Run ``suquc --hamiltonian`` and return the truncated Hamiltonian.

    The returned matrix is the ``nlevel``-truncated Hamiltonian in 2*pi*GHz,
    i.e. exactly what :meth:`Transmon.hamiltonian_2pi_ghz` produces, so the two
    can be compared directly.
    """
    circuit = dict(circuit)
    circuit["trunc_ener_level"] = [int(levels)]
    executable = find_compiler(compiler)
    with tempfile.TemporaryDirectory() as directory:
        circuit_path = Path(directory) / "circuit.json"
        ir_path = Path(directory) / "program.ir.json"
        circuit_path.write_text(json.dumps(circuit), encoding="utf-8")
        completed = subprocess.run(
            [str(executable), str(circuit_path), "--hamiltonian", "-o", str(ir_path)],
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise CircuitError(
                f"suquc failed ({completed.returncode}): {completed.stderr.strip()}"
            )
        program = json.loads(ir_path.read_text(encoding="utf-8"))
    return _hamiltonian_from_program(program)


def _hamiltonian_from_program(program: dict[str, Any]) -> np.ndarray:
    """Execute a compiled program and return its ``hamiltonian_2pi_GHz`` matrix.

    The compiler emits the Hamiltonian as IR operations (operator builders,
    products, a truncation), not as a literal matrix, so the engine has to run
    it -- which is the honest check anyway: it exercises the same path a user
    would.
    """
    from .ir import Program  # local import keeps module import cheap
    from .run import Engine

    result = Engine().run(program)
    rows = result.values.get("hamiltonian_2pi_GHz")
    if rows is None:
        raise CircuitError("compiled program has no hamiltonian_2pi_GHz result")
    from .ir import decode_matrix

    return decode_matrix(rows)
