"""Shared plumbing for the runnable demo scripts in this directory.

Each script is meant to be runnable as-is from the repository root::

    python3 demo/suqu-experiment/scripts/find_pi_amplitude_by_rabi.py

and writes one PNG into ``demo/suqu-experiment/imgs/`` (``--out`` overrides the
directory).  This module holds only the parts they all share: the ``sys.path``
bootstrap that lets a script import ``suqu_experiment`` without installing it,
the ``--points``/``--out`` arguments, the figure-saving policy (150 dpi, no
display needed), the aligned summary table, the label rule for dressed states,
and the one-line hint for a missing engine.

The scripts are demos, not part of the library.  They use ``suqu_experiment``
for every model that library already has, and keep the physics it does not
have (the two-mode dispersive model, the rotating-frame Stark shift) local to
the script that needs it.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

#: ``demo/suqu-experiment``: the directory ``suqu_experiment`` lives in.
DEMO_ROOT = Path(__file__).resolve().parents[1]

if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

# Scripts save figures and never show them, so a headless backend is right even
# on a machine with a display.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402  (after the sys.path bootstrap, for symmetry)

import suqu_experiment as sx  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover - typing only
    from matplotlib.figure import Figure

#: Where the figures go unless ``--out`` says otherwise.
DEFAULT_OUT = DEMO_ROOT / "imgs"

#: Resolution of the saved PNGs.
DPI = 150

MISSING_BINARY = (
    "suqu binaries not found: build them with 'bash scripts/build_cpp.sh' and "
    "'dune build suqu/bin/suquc.exe', or set SUQU_ENGINE and SUQU_COMPILER"
)

__all__ = [
    "DEFAULT_OUT",
    "DEMO_ROOT",
    "DPI",
    "MISSING_BINARY",
    "add_common_arguments",
    "cli",
    "label_dressed",
    "parse_args",
    "save_figure",
    "summary_table",
    "sx",
]


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text}")
    return value


def add_common_arguments(
    parser: argparse.ArgumentParser,
    *,
    points: int,
    points_help: str = "number of sweep points",
) -> argparse.ArgumentParser:
    """Add the ``--points`` and ``--out`` options every script accepts."""
    parser.add_argument(
        "--points",
        type=_positive_int,
        default=points,
        help=f"{points_help} (default: {points})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        metavar="DIR",
        help="directory for the figure (default: demo/suqu-experiment/imgs)",
    )
    return parser


def parse_args(
    argv: Sequence[str] | None,
    description: str | None,
    *,
    points: int,
    points_help: str = "number of sweep points",
    epilog: str | None = None,
) -> argparse.Namespace:
    """Parse ``argv`` for a script with the common options."""
    parser = argparse.ArgumentParser(
        description=description,
        epilog=epilog,
    )
    add_common_arguments(parser, points=points, points_help=points_help)
    return parser.parse_args(argv)


def save_figure(fig: "Figure", out: str | os.PathLike[str], name: str) -> Path:
    """Save ``fig`` as ``<out>/<name>.png`` at :data:`DPI`, then close it."""
    import matplotlib.pyplot as plt

    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def summary_table(
    rows: Sequence[tuple[str, Any]], *, title: str | None = None
) -> str:
    """Print the measured numbers as a two-column table and return the text.

    A script's output is the point of running it as much as the figure is, so
    the numbers are aligned rather than free-form.
    """
    cells = [(str(label), _format(value)) for label, value in rows]
    if not cells:
        return ""
    label_width = max(len(label) for label, _ in cells)
    value_width = max(len(value) for _, value in cells)
    lines: list[str] = []
    if title:
        lines += [title, "-" * (label_width + 2 + value_width)]
    for label, value in cells:
        lines.append(f"{label:<{label_width}}  {value:>{value_width}}")
    text = "\n".join(lines)
    print(text)
    return text


def label_dressed(vectors: np.ndarray) -> list[int]:
    """Label each dressed state by the bare state it overlaps most with.

    ``vectors`` holds the eigenvector matrix of the coupled Hamiltonian (one
    column per dressed state, in the bare product basis, ordered by energy).
    The columns are ordered by energy but the states they describe are not:
    near an avoided crossing the character of neighbouring columns swaps, and
    label ``k`` -> level ``k`` would silently mis-assign the populations that
    the whole comparison rests on.

    Returns the bare index of each column.  Raises :class:`ValueError` if two
    columns claim the same bare state, because then the bare basis no longer
    labels these states and the caller's parameters are outside the model's
    range of validity (usually the drive is too strong, or a detuning sits on a
    resonance).
    """
    array = np.asarray(vectors)
    labels = [int(np.argmax(np.abs(column))) for column in array.T]
    if len(set(labels)) != len(labels):
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        raise ValueError(
            "dressed states do not have distinct bare labels "
            f"(bare states {repeated} are each claimed twice); "
            "move the drive or the detuning away from a resonance"
        )
    return labels


def cli(main: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a script's ``main`` so a missing binary is one line, not a traceback."""

    @functools.wraps(main)
    def wrapper(argv: Sequence[str] | None = None) -> Any:
        try:
            return main(argv)
        except sx.EngineNotFound as exc:
            detail = " ".join(str(exc).split())
            print(f"{MISSING_BINARY} ({detail})", file=sys.stderr)
            return 2

    return wrapper
