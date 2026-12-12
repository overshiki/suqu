"""08 - the four deliverable notebooks, executed end to end.

Purpose: the notebooks are the user-facing artifact, so their real cost
matters. Each is executed in a fresh namespace exactly as Jupyter would run the
code cells. This is the slowest bench, hence the generous budget.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

from _bench import Bench, demo_root
from _harness import Case

NOTEBOOKS = (
    "01_rabi.ipynb",
    "02_ramsey_t2.ipynb",
    "03_t1_echo.ipynb",
    "04_spectroscopy.ipynb",
)


def _run_notebook(path: Path) -> int:
    """Execute every code cell in one shared namespace; return the cell count."""
    document = json.loads(path.read_text())
    namespace: dict[str, Any] = {}
    executed = 0
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if not source.strip():
            continue
        # Swallow notebook prints: the benchmark report is about timings.
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f"{path.name}:cell{executed}", "exec"), namespace)
        executed += 1
    return executed


class Notebooks(Bench):
    """Each deliverable notebook, run start to finish."""

    default_budget_s = 120.0

    def name(self) -> str:
        return "deliverable notebooks (executed end to end)"

    def cases(self):
        directory = demo_root() / "notebooks"
        for name in NOTEBOOKS:
            path = directory / name
            if not path.exists():  # pragma: no cover - defensive
                continue

            def run(path=path) -> int:
                return _run_notebook(path)

            yield Case(name, run, {"n_cases": 1})


BENCH = Notebooks()
