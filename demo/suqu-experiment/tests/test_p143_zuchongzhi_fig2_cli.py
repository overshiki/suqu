"""Small-grid smoke tests for the Zuchongzhi Fig. 2 CLI script."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "p142_zuchongzhi_fig2.json"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import zuchongzhi_fig2  # noqa: E402


def _rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def test_cli_default_writes_only_pngs(tmp_path: Path) -> None:
    summary = zuchongzhi_fig2.main(
        [
            "--profile",
            str(FIXTURE),
            "--out",
            str(tmp_path),
            "--quiet",
        ]
    )
    assert summary["npz"] is None
    assert summary["summary"] is None
    assert summary["csv"] == {}
    assert {path.name for path in tmp_path.iterdir()} == {
        "zuchongzhi_fig2.png",
        "zuchongzhi_fig2_panel_a.png",
        "zuchongzhi_fig2_panel_b.png",
    }
    for path in summary["figures"].values():
        assert Path(path).stat().st_size > 1000
    assert summary["panels"]["f_lru"]["program"].startswith("LRU Q01")
    assert summary["panels"]["e_rst"]["signal"] == "P_e"
    assert summary["panels"]["f_lru"]["coarse_shape"] == [3, 3]
    assert summary["panels"]["f_lru"]["csv"] == {}


def test_cli_write_data_runs_both_panels_and_writes_outputs(tmp_path: Path) -> None:
    summary = zuchongzhi_fig2.main(
        [
            "--profile",
            str(FIXTURE),
            "--out",
            str(tmp_path),
            "--write-data",
            "--quiet",
        ]
    )
    assert Path(summary["figure"]).is_file()
    assert Path(summary["figure"]).stat().st_size > 1000
    assert set(summary["figures"]) == {"combined", "panel_a", "panel_b"}
    for path in summary["figures"].values():
        assert Path(path).is_file()
    assert Path(summary["npz"]).is_file()
    assert Path(summary["summary"]).is_file()

    npz = np.load(summary["npz"])
    assert npz["panel_a_frequencies_ghz"].shape == (3,)
    assert npz["panel_a_coarse_amplitudes_phi0"].shape == (3,)
    assert npz["panel_a_signals"].shape == (3, 3)
    assert npz["panel_b_signals"].shape == (3, 3)
    assert npz["panel_a_fine_signals"].shape == (3,)
    assert npz["panel_b_fine_signals"].shape == (3,)
    assert float(npz["panel_a_fit_omega0_ghz"][0]) == pytest.approx(1.7)
    assert np.all(np.isfinite(npz["panel_b_fit_residuals_ghz"]))

    document = json.loads(Path(summary["summary"]).read_text(encoding="utf-8"))
    assert document["schema"] == "suqu.zuchongzhi_fig2.cli.v1"
    assert sorted(document["panels"]) == ["a", "b"]
    assert document["panels"]["a"]["signal"] == "P_f"
    assert document["panels"]["b"]["signal"] == "P_e"
    assert document["panels"]["a"]["program"].startswith("LRU Q01")
    assert document["panels"]["b"]["program"].startswith("ERST Q01")

    for key, suffix in (("f_lru", "panel_a"), ("e_rst", "panel_b")):
        csv_paths = summary["csv"][key]
        header, coarse = _rows(Path(csv_paths["coarse"]))
        assert header == [
            "amplitude_phi0",
            "frequency_ghz",
            "signal",
            "p_g",
            "p_e",
            "p_f",
        ]
        assert len(coarse) == 9
        for row in coarse:
            total = float(row["p_g"]) + float(row["p_e"]) + float(row["p_f"])
            assert total == pytest.approx(1.0, abs=1.0e-9)
        _, resonances = _rows(Path(csv_paths["resonances"]))
        assert len(resonances) == 3
        assert "out_of_window" in resonances[0]
        _, fine = _rows(Path(csv_paths["fine"]))
        assert len(fine) == 3
        assert (tmp_path / f"zuchongzhi_fig2_{suffix}.png").is_file()


def test_cli_coarse_only_single_panel(tmp_path: Path) -> None:
    summary = zuchongzhi_fig2.main(
        [
            "--profile",
            str(FIXTURE),
            "--out",
            str(tmp_path),
            "--panels",
            "a",
            "--coarse-only",
            "--write-data",
            "--quiet",
        ]
    )
    assert set(summary["figures"]) == {"combined", "panel_a"}
    assert not (tmp_path / "zuchongzhi_fig2_panel_b.png").exists()
    assert not (tmp_path / "zuchongzhi_fig2_panel_b_coarse.csv").exists()
    assert list(summary["csv"]) == ["f_lru"]

    npz = np.load(summary["npz"])
    assert "panel_a_signals" in npz.files
    assert not any(key.startswith("panel_b_") for key in npz.files)
    assert npz["panel_a_fine_signals"].shape == (0,)

    document = json.loads(Path(summary["summary"]).read_text(encoding="utf-8"))
    assert list(document["panels"]) == ["a"]
    assert document["panels"]["a"]["best_fine_point"] is None
    _, fine = _rows(Path(summary["csv"]["f_lru"]["fine"]))
    assert fine == []


def test_load_profile_accepts_raw_and_wrapped_documents(tmp_path: Path) -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    wrapped = zuchongzhi_fig2._load_profile(FIXTURE)
    raw_path = tmp_path / "profile.json"
    raw_path.write_text(json.dumps(document["profile"]), encoding="utf-8")
    raw = zuchongzhi_fig2._load_profile(raw_path)
    assert raw.to_json() == wrapped.to_json()
