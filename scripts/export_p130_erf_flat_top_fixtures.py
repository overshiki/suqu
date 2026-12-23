#!/usr/bin/env python3
"""Export independent P130 erf flat-top envelope fixtures.

The reference samples use only Python's math.erf and the supplementary
Eq. (5) closed form; no OCaml compiler, engine output, pysuqu, or QuTiP
values are used.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402


TOLERANCE = 1e-12
ERF_WIDTH_FACTOR = 0.2123 * math.sqrt(2.0)


def erf_flat_top_values(
    duration_ns: float, rise_ns: float, peak_amp: float, times: list[float]
) -> list[float]:
    width = ERF_WIDTH_FACTOR * rise_ns
    values = []
    for t in times:
        rise = math.erf((t - rise_ns / 2.0) / width)
        fall = math.erf((t - duration_ns + rise_ns / 2.0) / width)
        values.append(peak_amp * 0.5 * (rise - fall))
    return values


def envelope_cases():
    cases = [
        {
            "name": "erf_flat_top_standard",
            "envelope": {
                "shape": "erf_flat_top",
                "duration_ns": 40.0,
                "peak_amp": 0.7,
                "drag_coeff": 0.0,
                "rise_ns": 4.0,
            },
            "sample_times_ns": [
                0.0,
                1.0,
                2.0,
                4.0,
                8.0,
                20.0,
                32.0,
                36.0,
                38.0,
                39.0,
                40.0,
            ],
        },
        {
            "name": "erf_flat_top_short_rise",
            "envelope": {
                "shape": "erf_flat_top",
                "duration_ns": 12.0,
                "peak_amp": 1.0,
                "drag_coeff": 0.0,
                "rise_ns": 1.5,
            },
            "sample_times_ns": [0.0, 0.5, 1.5, 3.0, 6.0, 9.0, 10.5, 12.0],
        },
    ]
    for case in cases:
        envelope = case["envelope"]
        case["expected_values"] = erf_flat_top_values(
            envelope["duration_ns"],
            envelope["rise_ns"],
            envelope["peak_amp"],
            case["sample_times_ns"],
        )
    return cases


def invalid_envelopes():
    base_erf = {
        "shape": "erf_flat_top",
        "duration_ns": 40.0,
        "peak_amp": 0.7,
        "drag_coeff": 0.0,
        "rise_ns": 4.0,
    }

    def erf_variant(**updates):
        value = json.loads(json.dumps(base_erf))
        for key, item in updates.items():
            if item is None:
                value.pop(key, None)
            else:
                value[key] = item
        return value

    return [
        {
            "name": "erf_missing_rise_ns",
            "error_contains": "rise_ns",
            "envelope": erf_variant(rise_ns=None),
        },
        {
            "name": "erf_zero_rise_ns",
            "error_contains": "positive",
            "envelope": erf_variant(rise_ns=0.0),
        },
        {
            "name": "erf_negative_rise_ns",
            "error_contains": "positive",
            "envelope": erf_variant(rise_ns=-1.0),
        },
        {
            "name": "erf_rise_too_large",
            "error_contains": "2*rise_ns",
            "envelope": erf_variant(duration_ns=10.0, rise_ns=5.0),
        },
        {
            "name": "erf_points_rejected",
            "error_contains": "only valid for shape",
            "envelope": erf_variant(points=[[0.0, 0.0], [40.0, 0.0]]),
        },
        {
            "name": "erf_unknown_field",
            "error_contains": "unknown calibration field",
            "envelope": erf_variant(extra_field=1.0),
        },
        {
            "name": "rise_on_cosine",
            "error_contains": "only valid for shape",
            "envelope": {
                "shape": "cosine",
                "duration_ns": 10.0,
                "peak_amp": 0.1,
                "drag_coeff": 0.0,
                "rise_ns": 1.0,
            },
        },
        {
            "name": "rise_on_table",
            "flux": True,
            "error_contains": "only valid for shape",
            "envelope": {
                "shape": "table",
                "duration_ns": 10.0,
                "peak_amp": 0.1,
                "drag_coeff": 0.0,
                "points": [[0.0, 0.0], [5.0, 1.0], [10.0, 0.0]],
                "rise_ns": 1.0,
            },
        },
    ]


def build_fixture():
    return {
        "schema": "suqu.p130.erf_flat_top.v1",
        "provenance": trusted_provenance(
            "independent Python math.erf samples of the supplementary Eq. (5) "
            "normalized erf flat-top envelope"
        ),
        "tolerance": {
            "absolute": TOLERANCE,
            "relative": TOLERANCE,
        },
        "envelope_cases": envelope_cases(),
        "invalid_envelopes": invalid_envelopes(),
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p130_erf_flat_top.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p130 fixture drift: {output}")
        print(f"p130 erf flat-top fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
