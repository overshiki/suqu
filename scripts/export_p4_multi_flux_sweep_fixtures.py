#!/usr/bin/env python3
"""Export independent multi-qubit coupler-flux-sweep references.

For each coupler-flux point (flux[2,2] of the 5-node F-G-F circuit), rebuilds
the Hamiltonian and coupling-metric bundle from the documented equations with
NumPy/SciPy — independent of pysuqu, QuTiP, caches, or Suqu output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from export_p4_multi_fixtures import build_case


TOLERANCE = {
    "relative": 2e-12,
    "absolute": 2e-11,
}


COUPLER_FLUX_POINTS = [0.095, 0.11, 0.125, 0.14]


def rebuild_at_coupler_flux(base_case, coupler_flux):
    """Recompute the metric bundle for a given flux[2,2] (coupler self-flux)."""
    case = json.loads(json.dumps(base_case))
    spec = case["spec"]
    # The coupler is the middle [1] structure mode, retained node 2 -> spec flux[2,2].
    spec["flux"][2][2] = coupler_flux
    return spec


def main():
    # The independent metric computation is shared with export_p4_multi_fixtures
    # (assemble + state identification + coupling formulas). We re-run it here by
    # delegating to the same independent functions for each flux point.
    import numpy as np
    import scipy.constants as sc
    from export_p3_hamiltonian_fixtures import assemble
    from export_p3_ej_fixtures import ej_phi

    e, hbar = sc.e, sc.hbar

    def compute(spec):
        structure = spec["structure_index"]
        cap = np.asarray(spec["capacitance"], dtype=float)
        induc = np.full((5, 5), 1e20)
        resis = np.asarray(spec["resistance"], dtype=float)
        mc = -cap.copy()
        for node in range(5):
            mc[node, node] = -mc[node].sum()
        ec_full = e**2 * np.linalg.inv(mc) / (2 * hbar * 1e9)
        mi = -1.0 / induc
        for node in range(5):
            mi[node, node] = -mi[node].sum()
        el_full = (hbar / e)**2 * mi / (4 * hbar * 1e9)
        s = np.array([
            [1.0, -1.0, 0, 0, 0], [1.0, 1.0, 0, 0, 0], [0, 0, 1.0, 0, 0],
            [0, 0, 0, 1.0, -1.0], [0, 0, 0, 1.0, 1.0],
        ])
        ec_full = s @ ec_full @ s.T
        inv_s = np.linalg.inv(s)
        el_full = inv_s.T @ el_full @ inv_s
        retained = [0, 2, 3]
        ix = np.ix_(retained, retained)
        ec, el = ec_full[ix], el_full[ix]
        ej0_full = 280e-9 * 1000.0 / resis / (2 * e * 1e9)
        nodes = [0, 2, 3]
        ej0 = np.diag([ej0_full[n, n + 1] if k == 2 else ej0_full[n, n]
                       for k, n in zip(structure, nodes)])
        flux_arr = np.asarray(spec["flux"], dtype=float)
        flux_p = np.diag([flux_arr[n, n + 1] if k == 2 else flux_arr[n, n]
                          for k, n in zip(structure, nodes)])
        ratio_p = np.eye(3)
        ej = ej_phi(ej0, flux_p, ratio_p)
        terms = assemble([3, 2, 3], [0.0, 0.0, 0.0], ec, el, ej)
        H = np.array([[complex(v) for v in row] for row in terms["hamiltonian_2pi_GHz"]], dtype=complex).real
        eigvals, eigvecs = scipy.linalg.eigh(H)
        rel = eigvals - eigvals[0]
        nlevel = [3, 2, 3]
        metric_labels = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 0, 2), (2, 0, 0)]
        qc_labels = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
        qq_labels = [(0, 0, 1), (1, 0, 0)]

        def bidx(label):
            idx, stride = 0, 1
            for lv, d in zip(reversed(label), reversed(nlevel)):
                idx += lv * stride
                stride *= d
            return idx

        search = min(4 * 3, len(eigvals))
        si = []
        for label in metric_labels:
            t = bidx(label)
            best, bv = -1, -1.0
            for i in range(search):
                f = eigvecs[t, i] ** 2
                if f > bv:
                    bv, best = f, i
            si.append(best)

        def at(k):
            return rel[si[k]] / (2 * np.pi)

        q1, q2, cf = at(1), at(2), at(3)
        q1c = abs(H[bidx(qc_labels[1]), bidx(qc_labels[0])]) / (2 * np.pi)
        q2c = abs(H[bidx(qc_labels[1]), bidx(qc_labels[2])]) / (2 * np.pi)
        qc_g = (q1c + q2c) / 2
        qq_g = abs(H[bidx(qq_labels[1]), bidx(qq_labels[0])]) / (2 * np.pi)
        d1, d2 = q1 - cf, q2 - cf
        s1, s2 = q1 + cf, q2 + cf
        qq_geff = qc_g * qc_g * (1 / d1 + 1 / d2 - 1 / s1 - 1 / s2) / 2 + qq_g
        return {
            "qubit1_f01": float(q1), "qubit2_f01": float(q2), "coupler_f01": float(cf),
            "qc_g": float(qc_g), "qq_g": float(qq_g), "qq_geff": float(qq_geff),
            "state_index": [int(x) for x in si],
        }

    base_case = build_case()
    base_spec = base_case["spec"]

    sweep_expected = []
    for flux_point in COUPLER_FLUX_POINTS:
        spec = json.loads(json.dumps(base_spec))
        spec["flux"][2][2] = flux_point
        metrics = compute(spec)
        metrics["coupler_flux"] = flux_point
        sweep_expected.append(metrics)

    fixture = {
        "schema": "suqu.p4-multi-flux-sweep-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy/SciPy Eigen-basis rebuild + coupling-metric bundle at each coupler flux",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_cache": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "base_spec": base_spec,
        "coupler_flux_points": COUPLER_FLUX_POINTS,
        "sweep_expected": sweep_expected,
        "tolerance": TOLERANCE,
    }
    return fixture


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False) + "\n"


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p4_multi_flux_sweep.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fixture = main()
    generated = normalized_json(fixture)
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        current = json.loads(generated)
        prov = dict(current["provenance"])
        for key in ("numpy_version", "scipy_version", "python_version"):
            prov.pop(key, None)
        current["provenance"] = prov
        cin = dict(checked_in)
        cprov = dict(cin["provenance"])
        for key in ("numpy_version", "scipy_version", "python_version"):
            cprov.pop(key, None)
        cin["provenance"] = cprov
        if cin != current:
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Multi-qubit flux-sweep fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent multi-qubit flux-sweep fixtures: {args.output}")


if __name__ == "__main__":
    main_cli()
