"""Plotting smoke tests.

These assert structure (labels, line counts, the marked peak) rather than pixel
output, so they stay meaningful without image comparison.  A non-interactive
backend is forced before matplotlib is imported by the package.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import suqu_experiment as sx


@pytest.fixture(autouse=True)
def _close_figures() -> None:
    """Keep the figure count bounded so the suite cannot leak windows."""
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def rabi_result(transmon: sx.Transmon) -> sx.ExperimentResult:
    return sx.Rabi(
        transmon,
        amplitudes=np.linspace(0.01, 0.12, 21),
        duration=200.0,
        keep_traces=True,
    ).run()


@pytest.fixture(scope="module")
def ramsey_result(transmon: sx.Transmon) -> sx.ExperimentResult:
    device = sx.Transmon(
        ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3, t2_ns=800.0
    )
    return sx.Ramsey(
        device,
        delays=np.linspace(0.0, 2000.0, 81),
        pulse_duration=20.0,
        detuning=sx.ghz(0.002),
        dt=2.0,
    ).run()


@pytest.fixture(scope="module")
def spectroscopy_result(transmon: sx.Transmon) -> sx.ExperimentResult:
    f01 = transmon.f01.ghz
    return sx.Spectroscopy(
        transmon,
        frequencies=np.linspace(f01 - 0.03, f01 + 0.03, 41),
        duration=200.0,
        amplitude=0.02,
        dt=0.5,
    ).run()


def test_plot_populations_draws_one_line_per_level(rabi_result) -> None:
    ax = sx.plot_populations(rabi_result)
    assert ax.get_xlabel() == rabi_result.sweep_name
    assert len(ax.get_lines()) == rabi_result.populations.shape[1]
    assert ax.get_legend() is not None


def test_plot_populations_accepts_a_level_subset(rabi_result) -> None:
    ax = sx.plot_populations(rabi_result, levels=[0, 1])
    assert len(ax.get_lines()) == 2


def test_plot_rabi_overlays_the_fit(rabi_result) -> None:
    ax = sx.plot_rabi(rabi_result)
    assert len(ax.get_lines()) == 2, "data plus fit"
    assert "period" in ax.get_legend().get_texts()[1].get_text()


def test_plot_rabi_without_fit(rabi_result) -> None:
    assert len(sx.plot_rabi(rabi_result, fit=False).get_lines()) == 1


def test_plot_trace_uses_the_time_axis(rabi_result) -> None:
    ax = sx.plot_trace(rabi_result, case=0)
    assert ax.get_xlabel() == "time (ns)"
    assert len(ax.get_lines()) == 1
    # The population curve must stay within [0, 1].
    y = np.asarray(ax.get_lines()[0].get_ydata())
    assert y.min() >= -1e-9 and y.max() <= 1.0 + 1e-9


def test_plot_trace_rejects_an_out_of_range_case(rabi_result) -> None:
    with pytest.raises(ValueError):
        sx.plot_trace(rabi_result, case=10_000)


def test_plot_heatmap_shape_matches_the_sweep(rabi_result) -> None:
    ax = sx.plot_heatmap(rabi_result)
    mesh = ax.collections[0]
    assert mesh.get_array().shape[0] == rabi_result.sweep.size


def test_plot_ramsey_marks_the_fitted_t2(ramsey_result) -> None:
    ax = sx.plot_ramsey(ramsey_result)
    assert len(ax.get_lines()) == 2, "data plus damped-cosine fit"
    assert "T2" in ax.get_legend().get_texts()[1].get_text()


def test_plot_spectroscopy_marks_the_peak(spectroscopy_result) -> None:
    ax = sx.plot_spectroscopy(spectroscopy_result)
    peak = float(spectroscopy_result.sweep[
        int(np.argmax(spectroscopy_result.population(1)))
    ])
    # The vertical marker must sit on the resonant peak.
    assert any(
        line.get_xdata()[0] == pytest.approx(peak) for line in ax.get_lines()[1:]
    )


def test_spectroscopy_refuses_to_drop_its_traces(transmon: sx.Transmon) -> None:
    """The spectroscopic observable is a time average, so opt-out is an error."""
    with pytest.raises(ValueError, match="keep_traces=True"):
        sx.Spectroscopy(
            transmon, frequencies=[transmon.f01.ghz], duration=100.0,
            amplitude=0.02, dt=1.0, keep_traces=False,
        )


def test_trace_plots_require_keep_traces(transmon: sx.Transmon) -> None:
    result = sx.Rabi(
        transmon, amplitudes=[0.05, 0.10], duration=100.0, keep_traces=False
    ).run()
    assert result.traces is None
    for function in (sx.plot_trace, sx.plot_heatmap):
        with pytest.raises(ValueError, match="keep_traces"):
            function(result)


def test_plotting_into_a_supplied_axes(rabi_result) -> None:
    _, ax = plt.subplots()
    assert sx.plot_populations(rabi_result, ax=ax) is ax
    assert sx.plot_rabi(rabi_result, ax=ax) is ax


def test_plotting_does_not_open_new_figures_for_supplied_axes(rabi_result) -> None:
    before = plt.get_fignums()
    _, ax = plt.subplots()
    sx.plot_populations(rabi_result, ax=ax)
    sx.plot_rabi(rabi_result, ax=ax)
    assert len(plt.get_fignums()) == len(before) + 1
