"""Smoke tests for the runnable scripts in ``demo/suqu-experiment/scripts``.

Each script is driven through ``main`` with fewer points and an output
directory under ``tmp_path``; the headline number it reports is checked against
an independently known value (the analytic pi amplitude, the requested
detuning, the dispersive formula, second-order perturbation theory), and the
figure has to be written.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import _common  # noqa: E402  (needs the path entry above)
import ac_stark_shift  # noqa: E402
import dispersive_shift  # noqa: E402
import find_pi_amplitude_by_rabi  # noqa: E402
import ramsey_scan  # noqa: E402


def _check_figure(numbers: dict) -> None:
    path = Path(numbers["figure"])
    assert path.is_file(), path
    assert path.stat().st_size > 1000, path


def test_find_pi_amplitude_by_rabi(tmp_path: Path) -> None:
    numbers = find_pi_amplitude_by_rabi.main(["--points", "9", "--out", str(tmp_path)])
    analytic = numbers["a_pi_analytic"]
    assert abs(numbers["a_pi_fit"] - analytic) / analytic < 5.0e-3
    assert numbers["r_squared"] > 0.999
    _check_figure(numbers)
    assert (tmp_path / "find_pi_amplitude_by_rabi.png").is_file()


def test_ramsey_scan(tmp_path: Path) -> None:
    numbers = ramsey_scan.main(["--points", "17", "--out", str(tmp_path)])
    assert abs(numbers["detuning_mhz"] - numbers["requested_mhz"]) / numbers[
        "requested_mhz"
    ] < 1.0e-2
    assert numbers["r_squared"] > 0.99
    _check_figure(numbers)


def test_dispersive_shift(tmp_path: Path) -> None:
    numbers = dispersive_shift.main(["--points", "9", "--out", str(tmp_path)])
    assert numbers["worst_relative"] < 3.0e-2
    # The two-level estimate ignores the 1->2 transition and misses by >5x here.
    assert np.all(np.abs(numbers["formula_mhz"]) < np.abs(numbers["naive_mhz"]))
    _check_figure(numbers)


def test_ac_stark_shift(tmp_path: Path) -> None:
    numbers = ac_stark_shift.main(["--points", "9", "--out", str(tmp_path)])
    exact = numbers["shift_mhz"]
    assert abs(numbers["second_order_mhz"] - exact) / abs(exact) < 2.0e-2
    # A drive below the qubit pulls the transition down; the two-level estimate
    # says up, because it cannot see the 1->2 transition sitting closer.
    assert exact < 0.0 < numbers["two_level_mhz"]
    _check_figure(numbers)


def test_label_dressed_uses_overlap_not_energy() -> None:
    vectors = np.eye(3)[:, [1, 0, 2]]
    assert _common.label_dressed(vectors) == [1, 0, 2]
    with pytest.raises(ValueError):
        _common.label_dressed(np.ones((3, 3)))


def test_missing_binary_is_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    @_common.cli
    def failing(argv: list[str] | None = None) -> int:
        raise _common.sx.EngineNotFound("no suqu_engine here")

    assert failing([]) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "SUQU_ENGINE" in err
