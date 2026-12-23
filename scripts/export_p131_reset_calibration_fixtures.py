#!/usr/bin/env python3
"""Export P131 reset/LRU calibration schema fixtures.

All numbers are arbitrary user-provided calibration inputs; the fixture only
exercises strict schema parsing, rejection, and preservation of parsed values.
No hardware constants or compiler implementation are imported.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402


def gate_envelope(peak_amp: float) -> dict:
    return {
        "shape": "cosine",
        "duration_ns": 40.0,
        "peak_amp": peak_amp,
        "drag_coeff": 0.0,
    }


def make_qubit(mode: int, f01_ghz: float, anharmonicity_ghz: float) -> dict:
    return {
        "mode": mode,
        "f01_ghz": f01_ghz,
        "anharmonicity_ghz": anharmonicity_ghz,
        "pi": gate_envelope(0.1),
        "pi_half": gate_envelope(0.05),
    }


def erf_sideband(
    *,
    frequency_ghz: float = 1.234,
    effective_coupling_ghz: float = 0.004,
    duration_ns: float = 120.0,
    padding_ns: float = 10.0,
    rise_ns: float = 5.0,
) -> dict:
    return {
        "frequency_ghz": frequency_ghz,
        "effective_coupling_ghz": effective_coupling_ghz,
        "duration_ns": duration_ns,
        "padding_ns": padding_ns,
        "shape": "erf_flat_top",
        "rise_ns": rise_ns,
    }


def table_sideband(
    *,
    frequency_ghz: float = 1.111,
    effective_coupling_ghz: float = 0.003,
    duration_ns: float = 64.0,
    padding_ns: float = 4.0,
    points: list[list[float]] | None = None,
) -> dict:
    return {
        "frequency_ghz": frequency_ghz,
        "effective_coupling_ghz": effective_coupling_ghz,
        "duration_ns": duration_ns,
        "padding_ns": padding_ns,
        "shape": "table",
        "points": points
        if points is not None
        else [[0.0, 0.0], [8.0, 1.0], [48.0, 1.0], [56.0, 0.0]],
    }


def valid_calibration() -> dict:
    q01 = make_qubit(0, 4.9, -0.25)
    q01["resonator"] = {
        "levels": 3,
        "frequency_ghz": 6.9,
        "kappa_per_ns": 0.05,
        "coupling_ghz": 0.012,
    }
    q01["lru"] = erf_sideband(
        frequency_ghz=1.234,
        effective_coupling_ghz=0.004,
        duration_ns=120.0,
        padding_ns=10.0,
        rise_ns=5.0,
    )
    q01["rst"] = {
        "f_lru": erf_sideband(
            frequency_ghz=1.2,
            effective_coupling_ghz=0.0035,
            duration_ns=52.0,
            padding_ns=4.0,
            rise_ns=4.0,
        ),
        "e_rst": table_sideband(
            frequency_ghz=1.1,
            effective_coupling_ghz=0.0025,
            duration_ns=52.0,
            padding_ns=4.0,
            points=[[0.0, 0.0], [4.0, 1.0], [40.0, 1.0], [44.0, 0.0]],
        ),
    }
    q02 = make_qubit(1, 4.7, -0.24)
    q02["resonator"] = {
        "levels": 2,
        "frequency_ghz": 6.8,
        "kappa_per_ns": 0.04,
        "coupling_ghz": 0.011,
    }
    q02["lru"] = table_sideband(
        frequency_ghz=1.11,
        effective_coupling_ghz=0.003,
        duration_ns=64.0,
        padding_ns=4.0,
    )
    return {
        "frame": "rotating",
        "qubits": {"Q01": q01, "Q02": q02},
    }


def legacy_calibration() -> dict:
    return {
        "frame": "rotating",
        "qubits": {
            "Q01": make_qubit(0, 4.9, -0.25),
        },
    }


def summarize_sideband(descriptor: dict) -> dict:
    active = descriptor["duration_ns"] - 2.0 * descriptor["padding_ns"]
    summary = {
        "frequency_ghz": descriptor["frequency_ghz"],
        "effective_coupling_ghz": descriptor["effective_coupling_ghz"],
        "duration_ns": descriptor["duration_ns"],
        "padding_ns": descriptor["padding_ns"],
        "active_duration_ns": active,
        "shape": descriptor["shape"],
    }
    if descriptor["shape"] == "erf_flat_top":
        summary["rise_ns"] = descriptor["rise_ns"]
    else:
        summary["points"] = copy.deepcopy(descriptor["points"])
    return summary


def summarize_expected(calibration: dict) -> dict:
    expected = {}
    for name, qubit in calibration["qubits"].items():
        item = {
            "resonator": copy.deepcopy(qubit.get("resonator")),
            "lru": None
            if qubit.get("lru") is None
            else summarize_sideband(qubit["lru"]),
            "rst": None
            if qubit.get("rst") is None
            else {
                "f_lru": summarize_sideband(qubit["rst"]["f_lru"]),
                "e_rst": summarize_sideband(qubit["rst"]["e_rst"]),
            },
        }
        expected[name] = item
    return expected


def base_single_qubit() -> dict:
    q01 = make_qubit(0, 4.9, -0.25)
    q01["resonator"] = {
        "levels": 3,
        "frequency_ghz": 6.9,
        "kappa_per_ns": 0.05,
        "coupling_ghz": 0.012,
    }
    q01["lru"] = erf_sideband()
    q01["rst"] = {
        "f_lru": erf_sideband(),
        "e_rst": table_sideband(),
    }
    return {"qubits": {"Q01": q01}}


def invalid_cases() -> list[dict]:
    cases: list[dict] = []

    def add(name: str, needle: str, mutate) -> None:
        calibration = base_single_qubit()
        mutate(calibration["qubits"]["Q01"])
        cases.append(
            {
                "name": name,
                "error_contains": needle,
                "calibration": calibration,
            }
        )

    add(
        "resonator_not_object",
        "must be an object",
        lambda q: q.__setitem__("resonator", []),
    )
    add(
        "resonator_unknown_field",
        "unknown calibration field",
        lambda q: q["resonator"].__setitem__("extra", 1),
    )
    for missing in ("levels", "frequency_ghz", "kappa_per_ns", "coupling_ghz"):
        add(
            f"resonator_missing_{missing}",
            "missing required calibration field",
            lambda q, field=missing: q["resonator"].pop(field),
        )
    add(
        "resonator_levels_less_than_two",
        "at least 2",
        lambda q: q["resonator"].__setitem__("levels", 1),
    )
    add(
        "resonator_levels_not_integer",
        "must be an integer",
        lambda q: q["resonator"].__setitem__("levels", 2.5),
    )
    add(
        "resonator_frequency_positive",
        "must be positive",
        lambda q: q["resonator"].__setitem__("frequency_ghz", 0.0),
    )
    add(
        "resonator_frequency_type",
        "must be a number",
        lambda q: q["resonator"].__setitem__("frequency_ghz", "6.9"),
    )
    add(
        "resonator_kappa_positive",
        "must be positive",
        lambda q: q["resonator"].__setitem__("kappa_per_ns", -0.01),
    )
    add(
        "resonator_coupling_positive",
        "must be positive",
        lambda q: q["resonator"].__setitem__("coupling_ghz", 0.0),
    )

    add("lru_not_object", "must be an object", lambda q: q.__setitem__("lru", []))
    add(
        "lru_unknown_field",
        "unknown calibration field",
        lambda q: q["lru"].__setitem__("extra", 1),
    )
    for missing in (
        "frequency_ghz",
        "effective_coupling_ghz",
        "duration_ns",
        "padding_ns",
        "shape",
    ):
        add(
            f"lru_missing_{missing}",
            "missing required calibration field",
            lambda q, field=missing: q["lru"].pop(field),
        )
    add(
        "lru_frequency_positive",
        "must be positive",
        lambda q: q["lru"].__setitem__("frequency_ghz", 0.0),
    )
    add(
        "lru_effective_coupling_positive",
        "must be positive",
        lambda q: q["lru"].__setitem__("effective_coupling_ghz", -0.001),
    )
    add(
        "lru_duration_positive",
        "must be positive",
        lambda q: q["lru"].__setitem__("duration_ns", 0.0),
    )
    add(
        "lru_padding_nonnegative",
        "must be non-negative",
        lambda q: q["lru"].__setitem__("padding_ns", -1.0),
    )
    add(
        "lru_padding_fits_duration",
        "2*padding_ns < duration_ns",
        lambda q: q["lru"].__setitem__("padding_ns", 60.0),
    )
    add(
        "lru_shape_unknown",
        "unknown shape",
        lambda q: q["lru"].__setitem__("shape", "slepian"),
    )
    add(
        "lru_erf_missing_rise_ns",
        "missing required calibration field",
        lambda q: q["lru"].pop("rise_ns"),
    )
    add(
        "lru_erf_rise_positive",
        "must be positive",
        lambda q: q["lru"].__setitem__("rise_ns", 0.0),
    )
    add(
        "lru_erf_rise_fits_active_window",
        "2*rise_ns < duration_ns - 2*padding_ns",
        lambda q: q["lru"].__setitem__("rise_ns", 50.0),
    )
    add(
        "lru_erf_points_rejected",
        "only valid for shape",
        lambda q: q["lru"].__setitem__("points", []),
    )
    add(
        "lru_table_missing_points",
        "missing required calibration field",
        lambda q: q.__setitem__("lru", table_sideband(duration_ns=64.0, padding_ns=4.0))
        or q["lru"].pop("points"),
    )
    add(
        "lru_table_rise_rejected",
        "only valid for shape",
        lambda q: q.__setitem__("lru", {**table_sideband(), "rise_ns": 2.0}),
    )
    add(
        "lru_table_shape_table",
        "only valid for",
        lambda q: q.__setitem__("lru", {**erf_sideband(), "shape": "table"}),
    )
    add(
        "lru_table_points_wrong_end",
        "must end at duration_ns",
        lambda q: q.__setitem__(
            "lru",
            table_sideband(
                duration_ns=64.0,
                padding_ns=4.0,
                points=[[0.0, 0.0], [8.0, 1.0], [50.0, 0.0]],
            ),
        ),
    )
    add(
        "lru_table_points_wrong_start",
        "must start at 0 ns",
        lambda q: q.__setitem__(
            "lru",
            table_sideband(
                duration_ns=64.0,
                padding_ns=4.0,
                points=[[1.0, 0.0], [8.0, 1.0], [56.0, 0.0]],
            ),
        ),
    )
    add(
        "lru_table_points_not_increasing",
        "strictly increasing",
        lambda q: q.__setitem__(
            "lru",
            table_sideband(
                duration_ns=64.0,
                padding_ns=4.0,
                points=[[0.0, 0.0], [8.0, 1.0], [8.0, 0.5], [56.0, 0.0]],
            ),
        ),
    )
    add(
        "lru_table_points_wrong_entry",
        "array of two finite numbers",
        lambda q: q.__setitem__(
            "lru",
            table_sideband(
                duration_ns=64.0,
                padding_ns=4.0,
                points=[[0.0, 0.0], [8.0], [56.0, 0.0]],
            ),
        ),
    )

    add(
        "rst_not_object",
        "must be an object",
        lambda q: q.__setitem__("rst", []),
    )
    add(
        "rst_unknown_field",
        "unknown calibration field",
        lambda q: q["rst"].__setitem__("extra", 1),
    )
    add(
        "rst_missing_f_lru",
        "missing required calibration field",
        lambda q: q["rst"].pop("f_lru"),
    )
    add(
        "rst_missing_e_rst",
        "missing required calibration field",
        lambda q: q["rst"].pop("e_rst"),
    )
    add(
        "rst_e_rst_invalid_sideband",
        "must be positive",
        lambda q: q["rst"]["e_rst"].__setitem__("frequency_ghz", 0.0),
    )
    return cases


def build_fixture() -> dict:
    valid = valid_calibration()
    return {
        "schema": "suqu.p131.reset_calibration.v1",
        "provenance": trusted_provenance(
            "hand-authored strict calibration schema cases for P131 "
            "(resonator and LRU/RST sideband descriptors)"
        ),
        "tolerance": {"absolute": 1e-12, "relative": 1e-12},
        "valid_calibration": valid,
        "expected_qubits": summarize_expected(valid),
        "legacy_calibration": legacy_calibration(),
        "invalid_cases": invalid_cases(),
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p131_reset_calibration.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p131 fixture drift: {output}")
        print(f"p131 reset calibration fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
