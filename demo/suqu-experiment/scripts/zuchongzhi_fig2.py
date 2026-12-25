"""Run the Zuchongzhi Fig. 2 f-LRU and e-RST calibration sweeps.

The experiment definition comes entirely from a JSON profile (see
``Fig2Profile`` in :mod:`suqu_experiment.zuchongzhi.fig2`): no Zuchongzhi chip
constants are built into this script.  The profile supplies the transmon and
resonator parameters, both gate envelopes, the calibrated f-LRU/e-RST sideband
descriptors, the flux bias, and the coarse/fine sweep grids for both panels.

Paper profile (``.ref/rqkg-dw31.pdf`` and ``.ref/supp_pub.pdf``)
----------------------------------------------------------------
The paper reports two calibration protocols on Zuchongzhi 3.2:

* **Fig. 2(a), f-LRU (data qubits).**  Prepare ``|f, 0>``, apply a single
  sideband pulse near ``|f,0> <-> |e,1>``, then let the resonator decay
  (``|e,1> -> |e,0>``).  A coarse frequency x drive-amplitude map locates the
  resonance maximum/minimum for each amplitude and fits the ac-Stark curve
  ``omega*(A) = omega_0 + c A^2``.  A fine amplitude sweep along that fitted
  curve finds the optimal drive point.  The data-qubit pulse is 496 ns with
  24 ns padding at each end (544 ns total), framed by the 304 ns readout pulse.
  Because the long pulse enters the monotonic-decay regime, the paper uses a
  target leakage reduction (95% is sufficient) rather than requiring an
  oscillation minimum.
* **Fig. 2(b), e-RST (ancilla qubits).**  Prepare ``|e, 0>``, apply a sideband
  pulse near ``|e,0> <-> |g,1>``, and let the resonator decay
  (``|g,1> -> |g,0>``).  The calibration mirrors (a): coarse map and quadratic
  ac-Stark fit, followed by a fine amplitude sweep to the first residual
  oscillation minimum.  The ancilla sequence is a 44 ns f-LRU pulse followed
  by a 44 ns e-RST pulse, total 96 ns including 4 ns padding at the start and
  end of the sequence.  This script's panel (b) runs the standalone ``ERST``
  lowering for the e-RST pulse; panel (a) runs the standalone ``LRU``
  (f-LRU) pulse, not the combined ``RST`` sequence.
* Paper simulation reference values: qubit maximum frequency 5 GHz,
  anharmonicity -250 MHz, typical bias approximately 0.125 Phi_0, drive
  amplitude approximately 0.034 Phi_0 for a 96 ns RST, target transition
  approximately 1 GHz.  These are documentation references, not constants in
  this script; enter the actual calibrated profile in the JSON file.

Conventions
-----------
* Every sweep point builds a calibration with the opt-in flux-modulated
  transmon model (``flux_modulation`` on the profile qubit) and compiles
  ``LRU Qnn`` (panel a) or ``ERST Qnn`` (panel b).  The compiled ``evolve``
  operation's deep-copied initial state is ``|f,0>`` or ``|e,0>`` using the
  ordered QCIS reset product index ``level * resonator_levels + resonator``
  (levels 0/1/2 = g/e/f).
* Populations ``P_g``, ``P_e``, ``P_f`` are summed from the final density
  diagonal.  The panel signal is ``P_f`` for panel (a) (f-LRU depletion) and
  ``P_e`` for panel (b) (e-RST residual), matching the main-text calibration
  procedure.  The Fig. 2 caption says panel (b) tracks ``|f>`` depletion; that
  is inconsistent with the main text and supplement Fig. S6, which track the
  prepared ``|e>`` state.  All three populations are exposed in the returned
  panel data and written to the CSV/NPZ outputs when ``--write-data`` is
  passed so callers can inspect either convention.
* ``omega*(A) = omega_0 + c A^2`` is fitted by ordinary least squares over the
  extracted row minima; ``residuals_ghz`` and ``rms_residual_ghz`` are saved.
  Resonance extraction uses the minimum signal per amplitude row with a
  deterministic geometric tie-break and flags minima at a frequency-window
  edge as ``out_of_window``.
* The coarse grids are evaluated row by row (amplitude outer, frequency
  inner); the fine sweep evaluates the fitted frequency for each amplitude.
  All points are run sequentially through one engine handle and one compiler
  path.  There is no hidden calibration-level sweep or averaging.

Outputs (all under ``--out``, default ``demo/suqu-experiment/imgs``)
-------------------------------------------------------------------
By default only PNG figures are written:

* ``zuchongzhi_fig2.png``: combined figure with panels (a)/(b), each showing
  the coarse signal map with extracted row minima and the fitted quadratic
  curve, plus the fine 1D sweep along the fitted resonance.
* ``zuchongzhi_fig2_panel_a.png`` / ``zuchongzhi_fig2_panel_b.png``: the same
  panels saved separately.

Pass ``--write-data`` to also write the tabular and summary artifacts:

* ``zuchongzhi_fig2_results.npz``: all arrays (coarse map, populations,
  resonances, fit values, fine sweep) keyed ``panel_a_*`` / ``panel_b_*``.
* ``zuchongzhi_fig2_panel_{a,b}_coarse.csv``,
  ``zuchongzhi_fig2_panel_{a,b}_fine.csv``,
  ``zuchongzhi_fig2_panel_{a,b}_resonances.csv``: tabular results.
* ``zuchongzhi_fig2_summary.json``: profile copy, fit parameters, resonances,
  output paths, and elapsed time.

Runtime
-------
The engine uses 200 RK4 substeps per sample interval.  On a typical workstation
a single 44 ns ancilla point takes about 0.6 s (about 0.008 s compile plus
about 0.62 s engine), while a 496 ns data point takes about 7 s.  Sequential
runs therefore take roughly 10 minutes for a 30 x 30 ancilla map and about
1.5 hours for a 30 x 30 data map, plus the fine sweeps; parallelising across
separate output directories or machines is recommended for full paper grids.
The included fixture profile has 0.5 ns sideband windows and is intended only
as a fast smoke test.

Example
-------
::

    python3 demo/suqu-experiment/scripts/zuchongzhi_fig2.py \\
        --profile tests/fixtures/p142_zuchongzhi_fig2.json \\
        --out /tmp/zuchongzhi_fig2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from _common import DEFAULT_OUT, cli, save_figure, summary_table, sx  # noqa: E402

import numpy as np  # noqa: E402

from suqu_experiment.run import find_compiler  # noqa: E402
from suqu_experiment.zuchongzhi.fig2 import (  # noqa: E402
    PANEL_E_RST,
    PANEL_F_LRU,
    PANELS,
    Fig2Profile,
    coarse_axes,
    extract_resonances,
    fine_sweep_points,
    fit_ac_stark,
    normalise_panel,
    program_text,
    run_point,
)

PANEL_LABELS = {
    PANEL_F_LRU: "a",
    PANEL_E_RST: "b",
}
SIGNAL_LABELS = {
    PANEL_F_LRU: "P_f",
    PANEL_E_RST: "P_e",
}
PANEL_TITLES = {
    PANEL_F_LRU: "Fig. 2(a) f-LRU: |f,0> -> |e,1> -> |e,0>",
    PANEL_E_RST: "Fig. 2(b) e-RST: |e,0> -> |g,1> -> |g,0>",
}
PANEL_PREFIXES = {
    PANEL_F_LRU: "panel_a",
    PANEL_E_RST: "panel_b",
}


def _panels_argument(text: str) -> tuple[str, ...]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one panel name")
    try:
        canonical = [normalise_panel(value) for value in values]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    unique: list[str] = []
    for panel in canonical:
        if panel not in unique:
            unique.append(panel)
    return tuple(unique)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Outputs: PNG figures by default; pass --write-data for NPZ, CSV, and summary JSON.",
    )
    parser.add_argument(
        "--profile",
        required=True,
        type=Path,
        metavar="JSON",
        help="Fig. 2 profile JSON file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        metavar="DIR",
        help="directory for figures (and, with --write-data, NPZ/CSV/summary; default: demo/suqu-experiment/imgs)",
    )
    parser.add_argument(
        "--write-data",
        action="store_true",
        help="also write NPZ arrays, CSV tables, and summary JSON alongside the PNGs",
    )
    parser.add_argument(
        "--panels",
        type=_panels_argument,
        default=PANELS,
        metavar="LIST",
        help="comma-separated panels: a,f_lru,b,e_rst (default: both)",
    )
    parser.add_argument(
        "--coarse-only",
        action="store_true",
        help="skip the fine 1D sweep and write only the coarse map/fit",
    )
    parser.add_argument(
        "--compiler",
        type=Path,
        default=None,
        metavar="FILE",
        help="path to suquc (default: SUQU_COMPILER or build tree)",
    )
    parser.add_argument(
        "--engine",
        type=Path,
        default=None,
        metavar="FILE",
        help="path to suqu_engine (default: SUQU_ENGINE or build tree)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-point progress lines on stderr",
    )
    return parser


def _load_profile(path: Path) -> Fig2Profile:
    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, dict) and "profile" in document and "qubit" not in document:
        document = document["profile"]
    return Fig2Profile.from_json(document, path=str(path))


def _progress(panel: str, done: int, total: int, *, quiet: bool) -> None:
    if quiet:
        return
    step = max(1, total // 10)
    if done == 1 or done == total or done % step == 0:
        print(f"panel {PANEL_LABELS[panel]}: {done}/{total} points", file=sys.stderr, flush=True)


def _run_coarse(
    profile: Fig2Profile,
    panel: str,
    compiler: Path,
    engine: Any,
    *,
    quiet: bool,
) -> dict[str, Any]:
    frequencies, amplitudes = coarse_axes(profile, panel)
    freq_array = np.asarray(frequencies, dtype=float)
    amp_array = np.asarray(amplitudes, dtype=float)
    shape = (amp_array.size, freq_array.size)
    signals = np.zeros(shape, dtype=float)
    p_g = np.zeros(shape, dtype=float)
    p_e = np.zeros(shape, dtype=float)
    p_f = np.zeros(shape, dtype=float)
    total = int(shape[0] * shape[1])
    done = 0
    # Explicit loop keeps the row/column orientation obvious: rows are amplitudes.
    for row, amplitude in enumerate(amp_array):
        for column, frequency in enumerate(freq_array):
            outcome = run_point(
                profile,
                panel,
                frequency_ghz=float(frequency),
                modulation_amplitude_phi0=float(amplitude),
                compiler=compiler,
                engine=engine,
            )
            signals[row, column] = outcome.signal
            p_g[row, column] = outcome.populations.p_g
            p_e[row, column] = outcome.populations.p_e
            p_f[row, column] = outcome.populations.p_f
            done += 1
            _progress(panel, done, total, quiet=quiet)
    resonances = extract_resonances(freq_array, amp_array, signals)
    fit = fit_ac_stark(amp_array, [item.frequency_ghz for item in resonances])
    return {
        "panel": panel,
        "signal_name": SIGNAL_LABELS[panel],
        "program": program_text(profile, panel),
        "frequencies_ghz": freq_array,
        "coarse_amplitudes_phi0": amp_array,
        "signals": signals,
        "p_g": p_g,
        "p_e": p_e,
        "p_f": p_f,
        "resonances": resonances,
        "resonance_frequencies_ghz": np.asarray(
            [item.frequency_ghz for item in resonances], dtype=float
        ),
        "resonance_min_signal": np.asarray(
            [item.min_signal for item in resonances], dtype=float
        ),
        "resonance_out_of_window": np.asarray(
            [item.out_of_window for item in resonances], dtype=bool
        ),
        "resonance_ambiguous": np.asarray(
            [item.ambiguous for item in resonances], dtype=bool
        ),
        "fit": fit,
    }


def _run_fine(
    profile: Fig2Profile,
    panel: str,
    fit: Any,
    compiler: Path,
    engine: Any,
    *,
    quiet: bool,
) -> dict[str, Any]:
    points = fine_sweep_points(profile, panel, fit)
    amplitudes = np.asarray([point.modulation_amplitude_phi0 for point in points], dtype=float)
    frequencies = np.asarray([point.frequency_ghz for point in points], dtype=float)
    signals = np.zeros(amplitudes.size, dtype=float)
    p_g = np.zeros(amplitudes.size, dtype=float)
    p_e = np.zeros(amplitudes.size, dtype=float)
    p_f = np.zeros(amplitudes.size, dtype=float)
    total = int(amplitudes.size)
    for index, point in enumerate(points):
        outcome = run_point(
            profile,
            panel,
            frequency_ghz=float(point.frequency_ghz),
            modulation_amplitude_phi0=float(point.modulation_amplitude_phi0),
            compiler=compiler,
            engine=engine,
        )
        signals[index] = outcome.signal
        p_g[index] = outcome.populations.p_g
        p_e[index] = outcome.populations.p_e
        p_f[index] = outcome.populations.p_f
        _progress(panel, index + 1, total, quiet=quiet)
    return {
        "fine_amplitudes_phi0": amplitudes,
        "fine_frequencies_ghz": frequencies,
        "fine_signals": signals,
        "fine_p_g": p_g,
        "fine_p_e": p_e,
        "fine_p_f": p_f,
    }


def _format_number(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([_format_number(value) for value in row])


def _draw_panel(ax_map: Any, ax_fine: Any, data: dict[str, Any]) -> None:
    frequencies = data["frequencies_ghz"]
    amplitudes = data["coarse_amplitudes_phi0"]
    signals = data["signals"]
    signal_name = data["signal_name"]
    panel = data["panel"]
    mesh = ax_map.pcolormesh(
        frequencies,
        amplitudes,
        signals,
        shading="nearest",
        cmap="viridis_r",
    )
    ax_map.figure.colorbar(mesh, ax=ax_map, label=f"{signal_name} final population")
    ax_map.plot(
        data["resonance_frequencies_ghz"],
        amplitudes,
        "o",
        markersize=4,
        markerfacecolor="none",
        markeredgecolor="tab:orange",
        label="row minimum",
    )
    out_of_window = data["resonance_out_of_window"]
    if np.any(out_of_window):
        ax_map.plot(
            data["resonance_frequencies_ghz"][out_of_window],
            amplitudes[out_of_window],
            "x",
            color="tab:red",
            label="edge minimum",
        )
    fit = data["fit"]
    if amplitudes.size >= 2:
        dense_amplitudes = np.linspace(
            float(np.min(amplitudes)), float(np.max(amplitudes)), 200
        )
    else:
        dense_amplitudes = amplitudes
    dense_frequencies = fit.omega0_ghz + fit.c_ghz_per_phi0_sq * dense_amplitudes**2
    ax_map.plot(
        dense_frequencies,
        dense_amplitudes,
        "-",
        color="tab:orange",
        linewidth=1.5,
        label="omega*(A) = omega0 + c A^2",
    )
    ax_map.set_title(f"{PANEL_TITLES[panel]}\ncoarse frequency-amplitude map")
    ax_map.set_xlabel("sideband frequency (GHz)")
    ax_map.set_ylabel("modulation amplitude (Phi0)")
    ax_map.legend(loc="best", fontsize=8)

    fine_amplitudes = data["fine_amplitudes_phi0"]
    fine_signals = data["fine_signals"]
    if fine_amplitudes.size:
        ax_fine.plot(
            fine_amplitudes,
            fine_signals,
            "o-",
            color="tab:blue",
            markersize=4,
        )
        best = int(np.argmin(fine_signals))
        ax_fine.plot(
            fine_amplitudes[best],
            fine_signals[best],
            "*",
            color="tab:red",
            markersize=12,
            label=(
                f"minimum: A={fine_amplitudes[best]:.6g} Phi0, "
                f"{signal_name}={fine_signals[best]:.6g}"
            ),
        )
        ax_fine.legend(loc="best", fontsize=8)
        ax_fine.set_title(
            f"{PANEL_TITLES[panel]}\nfine amplitude sweep along fitted resonance"
        )
    else:
        ax_fine.text(
            0.5,
            0.5,
            "fine sweep skipped (--coarse-only)",
            ha="center",
            va="center",
            transform=ax_fine.transAxes,
        )
        ax_fine.set_title(f"{PANEL_TITLES[panel]}\nfine amplitude sweep")
    ax_fine.set_xlabel("modulation amplitude (Phi0)")
    ax_fine.set_ylabel(f"{signal_name} final population")


def _write_plots(out: Path, panels: tuple[str, ...], results: dict[str, dict[str, Any]]) -> dict[str, Path]:
    import matplotlib.pyplot as plt

    paths: dict[str, Path] = {}
    combined, combined_axes = plt.subplots(
        len(panels),
        2,
        figsize=(11.5, 4.2 * len(panels)),
        squeeze=False,
    )
    for row, panel in enumerate(panels):
        _draw_panel(combined_axes[row, 0], combined_axes[row, 1], results[panel])
    combined.suptitle("Zuchongzhi Fig. 2 calibration", fontsize=12)
    paths["combined"] = save_figure(combined, out, "zuchongzhi_fig2")

    for panel in panels:
        figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        _draw_panel(axes[0], axes[1], results[panel])
        figure.suptitle(PANEL_TITLES[panel], fontsize=11)
        paths[PANEL_PREFIXES[panel]] = save_figure(
            figure, out, f"zuchongzhi_fig2_{PANEL_PREFIXES[panel]}"
        )
    return paths


def _npz_payload_for(prefix: str, data: dict[str, Any]) -> dict[str, Any]:
    fit = data["fit"]
    return {
        f"{prefix}_frequencies_ghz": data["frequencies_ghz"],
        f"{prefix}_coarse_amplitudes_phi0": data["coarse_amplitudes_phi0"],
        f"{prefix}_signals": data["signals"],
        f"{prefix}_p_g": data["p_g"],
        f"{prefix}_p_e": data["p_e"],
        f"{prefix}_p_f": data["p_f"],
        f"{prefix}_resonance_frequencies_ghz": data["resonance_frequencies_ghz"],
        f"{prefix}_resonance_min_signal": data["resonance_min_signal"],
        f"{prefix}_resonance_out_of_window": data["resonance_out_of_window"],
        f"{prefix}_resonance_ambiguous": data["resonance_ambiguous"],
        f"{prefix}_fit_omega0_ghz": np.asarray([fit.omega0_ghz]),
        f"{prefix}_fit_c_ghz_per_phi0_sq": np.asarray([fit.c_ghz_per_phi0_sq]),
        f"{prefix}_fit_residuals_ghz": np.asarray(fit.residuals_ghz, dtype=float),
        f"{prefix}_fit_rms_residual_ghz": np.asarray([fit.rms_residual_ghz]),
        f"{prefix}_fine_amplitudes_phi0": data["fine_amplitudes_phi0"],
        f"{prefix}_fine_frequencies_ghz": data["fine_frequencies_ghz"],
        f"{prefix}_fine_signals": data["fine_signals"],
        f"{prefix}_fine_p_g": data["fine_p_g"],
        f"{prefix}_fine_p_e": data["fine_p_e"],
        f"{prefix}_fine_p_f": data["fine_p_f"],
    }


def _write_panel_csvs(
    out: Path, prefix: str, data: dict[str, Any], fit: Any
) -> dict[str, str]:
    coarse_csv = out / f"zuchongzhi_fig2_{prefix}_coarse.csv"
    coarse_rows = []
    for row, amplitude in enumerate(data["coarse_amplitudes_phi0"]):
        for column, frequency in enumerate(data["frequencies_ghz"]):
            coarse_rows.append(
                [
                    float(amplitude),
                    float(frequency),
                    float(data["signals"][row, column]),
                    float(data["p_g"][row, column]),
                    float(data["p_e"][row, column]),
                    float(data["p_f"][row, column]),
                ]
            )
    _write_csv(
        coarse_csv,
        [
            "amplitude_phi0",
            "frequency_ghz",
            "signal",
            "p_g",
            "p_e",
            "p_f",
        ],
        coarse_rows,
    )

    resonance_csv = out / f"zuchongzhi_fig2_{prefix}_resonances.csv"
    resonance_rows = []
    for index, resonance in enumerate(data["resonances"]):
        resonance_rows.append(
            [
                float(data["coarse_amplitudes_phi0"][index]),
                float(resonance.frequency_ghz),
                float(fit.fitted_frequencies_ghz[index]),
                float(fit.residuals_ghz[index]),
                float(resonance.min_signal),
                bool(resonance.out_of_window),
                bool(resonance.ambiguous),
                " ".join(str(item) for item in resonance.tied_indices),
            ]
        )
    _write_csv(
        resonance_csv,
        [
            "amplitude_phi0",
            "resonance_frequency_ghz",
            "fitted_frequency_ghz",
            "residual_ghz",
            "min_signal",
            "out_of_window",
            "ambiguous",
            "tied_indices",
        ],
        resonance_rows,
    )

    fine_csv = out / f"zuchongzhi_fig2_{prefix}_fine.csv"
    fine_rows = [
        [
            float(data["fine_amplitudes_phi0"][index]),
            float(data["fine_frequencies_ghz"][index]),
            float(data["fine_signals"][index]),
            float(data["fine_p_g"][index]),
            float(data["fine_p_e"][index]),
            float(data["fine_p_f"][index]),
        ]
        for index in range(data["fine_amplitudes_phi0"].size)
    ]
    _write_csv(
        fine_csv,
        [
            "amplitude_phi0",
            "frequency_ghz",
            "signal",
            "p_g",
            "p_e",
            "p_f",
        ],
        fine_rows,
    )
    return {
        "coarse": str(coarse_csv),
        "resonances": str(resonance_csv),
        "fine": str(fine_csv),
    }


def _save_results(
    out: Path,
    profile: Fig2Profile,
    profile_path: Path,
    panels: tuple[str, ...],
    results: dict[str, dict[str, Any]],
    figures: dict[str, Path],
    elapsed_s: float,
    *,
    write_data: bool,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, Any] = {}
    csv_paths: dict[str, dict[str, str]] = {}
    summary_panels: dict[str, Any] = {}

    for panel in panels:
        data = results[panel]
        prefix = PANEL_PREFIXES[panel]
        fit = data["fit"]
        if write_data:
            npz_payload.update(_npz_payload_for(prefix, data))
            csv_paths[panel] = _write_panel_csvs(out, prefix, data, fit)
        summary_panels[panel] = {
            "panel_label": PANEL_LABELS[panel],
            "program": data["program"],
            "signal": data["signal_name"],
            "coarse_shape": [
                int(data["coarse_amplitudes_phi0"].size),
                int(data["frequencies_ghz"].size),
            ],
            "resonance_frequencies_ghz": [
                float(value) for value in data["resonance_frequencies_ghz"]
            ],
            "resonance_out_of_window": [
                bool(value) for value in data["resonance_out_of_window"]
            ],
            "fit": {
                "omega0_ghz": float(fit.omega0_ghz),
                "c_ghz_per_phi0_sq": float(fit.c_ghz_per_phi0_sq),
                "rms_residual_ghz": float(fit.rms_residual_ghz),
                "residuals_ghz": [float(value) for value in fit.residuals_ghz],
            },
            "fine_points": int(data["fine_amplitudes_phi0"].size),
            "best_fine_point": (
                {
                    "amplitude_phi0": float(data["fine_amplitudes_phi0"][int(np.argmin(data["fine_signals"]))]),
                    "frequency_ghz": float(data["fine_frequencies_ghz"][int(np.argmin(data["fine_signals"]))]),
                    "signal": float(np.min(data["fine_signals"])),
                }
                if data["fine_signals"].size
                else None
            ),
            "csv": csv_paths.get(panel, {}),
        }

    if not write_data:
        return {
            "npz": None,
            "summary": None,
            "csv": {},
            "figures": figures,
            "panels": summary_panels,
        }

    npz_path = out / "zuchongzhi_fig2_results.npz"
    np.savez_compressed(npz_path, **npz_payload)

    summary_path = out / "zuchongzhi_fig2_summary.json"
    summary = {
        "schema": "suqu.zuchongzhi_fig2.cli.v1",
        "profile_path": str(profile_path),
        "profile": profile.to_json(),
        "panels": {
            PANEL_LABELS[panel]: summary_panels[panel] for panel in panels
        },
        "outputs": {
            "npz": str(npz_path),
            "summary": str(summary_path),
            "figures": {key: str(path) for key, path in figures.items()},
        },
        "elapsed_s": float(elapsed_s),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "npz": npz_path,
        "summary": summary_path,
        "csv": csv_paths,
        "figures": figures,
        "panels": summary_panels,
    }


@cli
def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    profile = _load_profile(args.profile)
    compiler = find_compiler(args.compiler)
    engine = sx.Engine(args.engine)
    results: dict[str, dict[str, Any]] = {}
    try:
        for panel in args.panels:
            data = _run_coarse(profile, panel, compiler, engine, quiet=args.quiet)
            if args.coarse_only:
                data.update(
                    {
                        "fine_amplitudes_phi0": np.zeros(0, dtype=float),
                        "fine_frequencies_ghz": np.zeros(0, dtype=float),
                        "fine_signals": np.zeros(0, dtype=float),
                        "fine_p_g": np.zeros(0, dtype=float),
                        "fine_p_e": np.zeros(0, dtype=float),
                        "fine_p_f": np.zeros(0, dtype=float),
                    }
                )
            else:
                data.update(
                    _run_fine(
                        profile,
                        panel,
                        data["fit"],
                        compiler,
                        engine,
                        quiet=args.quiet,
                    )
                )
            results[panel] = data
    finally:
        engine.close()

    elapsed_s = time.perf_counter() - started
    figures = _write_plots(args.out, args.panels, results)
    saved = _save_results(
        args.out,
        profile,
        args.profile,
        args.panels,
        results,
        figures,
        elapsed_s,
        write_data=args.write_data,
    )
    rows: list[tuple[str, Any]] = []
    for panel in args.panels:
        data = results[panel]
        fit = data["fit"]
        rows.append((f"panel {PANEL_LABELS[panel]} signal", data["signal_name"]))
        rows.append((f"panel {PANEL_LABELS[panel]} omega0_ghz", fit.omega0_ghz))
        rows.append(
            (f"panel {PANEL_LABELS[panel]} c_ghz_per_phi0_sq", fit.c_ghz_per_phi0_sq)
        )
        rows.append(
            (f"panel {PANEL_LABELS[panel]} rms_residual_ghz", fit.rms_residual_ghz)
        )
        if data["fine_signals"].size:
            best = int(np.argmin(data["fine_signals"]))
            rows.append(
                (
                    f"panel {PANEL_LABELS[panel]} best_fine_amplitude_phi0",
                    float(data["fine_amplitudes_phi0"][best]),
                )
            )
            rows.append(
                (
                    f"panel {PANEL_LABELS[panel]} best_fine_signal",
                    float(data["fine_signals"][best]),
                )
            )
    rows.append(("elapsed_s", elapsed_s))
    summary_table(rows, title="Zuchongzhi Fig. 2 summary")

    return {
        "figure": str(figures["combined"]),
        "figures": {key: str(path) for key, path in figures.items()},
        "npz": str(saved["npz"]) if saved["npz"] is not None else None,
        "summary": str(saved["summary"]) if saved["summary"] is not None else None,
        "csv": saved["csv"],
        "panels": saved["panels"],
        "elapsed_s": elapsed_s,
    }


if __name__ == "__main__":
    _outcome = main()
    sys.exit(_outcome if isinstance(_outcome, int) else 0)
