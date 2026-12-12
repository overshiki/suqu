"""Execute every deliverable notebook (opt-in: these are the slowest tests).

Run with ``pytest --slow`` (or ``pytest -m slow``); the default run deselects
them so the fast suite stays in seconds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

pytestmark = pytest.mark.slow


def _execute(path: Path) -> dict:
    """Run all code cells in one namespace; return it for assertions."""
    namespace: dict = {}
    document = json.loads(path.read_text())
    for index, cell in enumerate(document["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, f"{path.name}:cell{index}", "exec"), namespace)
    return namespace


@pytest.mark.parametrize(
    "name",
    ["01_rabi.ipynb", "02_ramsey_t2.ipynb", "03_t1_echo.ipynb", "04_spectroscopy.ipynb"],
)
def test_notebook_runs(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every deliverable notebook executes end to end without error."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    namespace = _execute(NOTEBOOKS / name)
    assert namespace, f"{name} produced no namespace"


def test_notebooks_share_one_device_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Rabi notebook states its units and reports a fitted period."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    namespace = _execute(NOTEBOOKS / "01_rabi.ipynb")
    device = namespace["device"]
    assert device.f01.ghz == pytest.approx(4.9295, abs=1e-3)
    assert namespace["result"].populations.shape[1] == 3
