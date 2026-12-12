#!/usr/bin/env python3
"""Export independent F-G-F coupler (multi-qubit) Hamiltonian references.

The 5-node F-G-F benchmark circuit uses structure_index [2,1,2]. Expected
matrices are computed directly from the documented equations with NumPy/SciPy,
independent of pysuqu, QuTiP, test stubs, caches, or Suqu engine output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import scipy.linalg

from export_p3_hamiltonian_fixtures import assemble, matrix
from export_p3_ej_fixtures import ej_phi


TOLERANCE = {
    "relative": 2e-12,
    "absolute": 2e-11,
    "rationale": "Independent 18x18 dense Hamiltonian and eigenvalue comparison.",
}


def build_case():
    c_j = 9.8e-15
    c_q1_total = 165e-15
    c_q2_total = 165e-15
    c_qc = 23.2e-15
    c_q_ground = 5.2e-15
    c_qq = 2.1e-15
    c_coupler_total = 142e-15
    c_11 = c_q1_total - c_qc - c_qq - c_q_ground
    c_12 = c_q2_total - c_q_ground

    # 5x5 node capacitance matrix matching the benchmark's F-G-F topology.
    cap = np.zeros((5, 5))
    cap[0, 0] = c_11
    cap[1, 1] = c_12
    cap[0, 1] = cap[1, 0] = c_q_ground + c_j
    cap[0, 2] = cap[2, 0] = c_qc
    cap[0, 3] = cap[3, 0] = c_qq
    cap[2, 2] = c_coupler_total - 2 * c_qc + 6 * c_j
    cap[2, 3] = cap[3, 2] = c_qc
    cap[3, 3] = c_12
    cap[3, 4] = cap[4, 3] = c_q_ground + c_j
    cap[4, 4] = c_11

    r = 1e20
    resis = np.array([
        [r, 7400.0, r, r, r],
        [7400.0, r, r, r, r],
        [r, r, 7400.0 / 6, r, r],
        [r, r, r, r, 7400.0],
        [r, r, r, 7400.0, r],
    ])
    flux = np.zeros((5, 5))
    flux[0, 1] = flux[1, 0] = 0.11
    flux[2, 2] = 0.11
    flux[3, 4] = flux[4, 3] = 0.11
    junc_ratio = np.ones((5, 5))

    spec = {
        "structure_index": [2, 1, 2],
        "capacitance": cap.tolist(),
        "inductance": [[r] * 5 for _ in range(5)],
        "resistance": resis.tolist(),
        "flux": flux.tolist(),
        "trunc_ener_level": [3, 2, 3],
        "junc_ratio": junc_ratio.tolist(),
    }

    e, hbar = scipy.constants.e, scipy.constants.hbar
    mc = -cap.copy()
    for node in range(5):
        mc[node, node] = -mc[node].sum()
    ec_full = e**2 * np.linalg.inv(mc) / (2 * hbar * 1e9)
    # S-matrix for [2,1,2]: mode transforms (n0-n1, n1, n3-n4)
    s = np.array([
        [1.0, -1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, -1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0],
    ])
    ec_full = s @ ec_full @ s.T
    inv_s = np.linalg.inv(s)
    induc_full = -1.0 / (np.full((5, 5), r))
    for node in range(5):
        induc_full[node, node] = -induc_full[node].sum()
    el_full = (hbar / e)**2 * induc_full / (4 * hbar * 1e9)
    el_full = inv_s.T @ el_full @ inv_s
    retained = [0, 2, 3]
    ix = np.ix_(retained, retained)
    ec, el = ec_full[ix], el_full[ix]

    ej0_full = 280e-9 * 1000.0 / resis / (2 * e * 1e9)
    structure = [2, 1, 2]
    nodes = [0, 2, 3]
    ej0 = np.diag([
        ej0_full[n, n + 1] if k == 2 else ej0_full[n, n]
        for k, n in zip(structure, nodes)
    ])
    flux_p = np.diag([
        flux[n, n + 1] if k == 2 else flux[n, n]
        for k, n in zip(structure, nodes)
    ])
    ratio_p = np.diag([
        junc_ratio[n, n + 1] if k == 2 else junc_ratio[n, n]
        for k, n in zip(structure, nodes)
    ])
    ej = ej_phi(ej0, flux_p, ratio_p)

    terms = assemble([3, 2, 3], [0.0, 0.0, 0.0], ec, el, ej)
    hamiltonian = np.array(
        [[complex(v["re"], v["im"]) if isinstance(v, dict) else complex(v) for v in row]
         for row in terms["hamiltonian_2pi_GHz"]],
        dtype=complex,
    )
    eigenvalues = np.linalg.eigvalsh(hamiltonian.real)
    eigenvectors = scipy.linalg.eigh(hamiltonian.real)[1]
    rel = eigenvalues - eigenvalues[0]

    nlevel = [3, 2, 3]
    metric_labels = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 0, 2), (2, 0, 0)]
    qc_labels = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
    qq_labels = [(0, 0, 1), (1, 0, 0)]

    def basis_index(label):
        idx, stride = 0, 1
        for lv, d in zip(reversed(label), reversed(nlevel)):
            idx += lv * stride
            stride *= d
        return idx

    search_len = min(4 * 3, len(eigenvalues))
    state_index = []
    for label in metric_labels:
        target = basis_index(label)
        best, best_val = -1, -1.0
        for i in range(search_len):
            f = eigenvectors[target, i] ** 2
            if f > best_val:
                best_val, best = f, i
        state_index.append(best)

    def at(k):
        return rel[state_index[k]] / (2 * np.pi)

    qubit1_f01, qubit2_f01, coupler_f01 = at(1), at(2), at(3)
    q1_anh = at(5) - 2 * qubit1_f01
    q2_anh = at(6) - 2 * qubit2_f01
    H = hamiltonian.real
    q1c = abs(H[basis_index(qc_labels[1]), basis_index(qc_labels[0])]) / (2 * np.pi)
    q2c = abs(H[basis_index(qc_labels[1]), basis_index(qc_labels[2])]) / (2 * np.pi)
    qc_g = (q1c + q2c) / 2
    qq_g = abs(H[basis_index(qq_labels[1]), basis_index(qq_labels[0])]) / (2 * np.pi)
    d1, d2 = qubit1_f01 - coupler_f01, qubit2_f01 - coupler_f01
    s1, s2 = qubit1_f01 + coupler_f01, qubit2_f01 + coupler_f01
    qq_geff = qc_g * qc_g * (1 / d1 + 1 / d2 - 1 / s1 - 1 / s2) / 2 + qq_g

    expected_metrics = {
        "state_index": state_index,
        "qubit1_f01": float(qubit1_f01),
        "qubit2_f01": float(qubit2_f01),
        "coupler_f01": float(coupler_f01),
        "qubit_f01": float((qubit1_f01 + qubit2_f01) / 2),
        "qubit1_anharmonicity": float(q1_anh),
        "qubit2_anharmonicity": float(q2_anh),
        "qubit_anharmonicity": float((q1_anh + q2_anh) / 2),
        "qc_g": float(qc_g),
        "qq_g": float(qq_g),
        "qq_geff": float(qq_geff),
    }

    return {
        "name": "fgf1v1_coupler_three_mode",
        "spec": spec,
        "nlevel": [3, 2, 3],
        "ec": matrix(ec), "el": matrix(el), "ej0": matrix(ej0), "ej": matrix(ej),
        "hamiltonian": matrix(hamiltonian),
        "eigenvalues": eigenvalues.tolist(),
        "expected_metrics": expected_metrics,
        "tolerance": TOLERANCE,
    }


def build_fixture():
    return {
        "schema": "suqu.p4-multi-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy Eigen-basis assembly of the 5-node F-G-F coupler circuit",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_cache": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "cases": [build_case()],
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False) + "\n"


def numerical_content(document):
    document = dict(document)
    provenance = dict(document["provenance"])
    for key in ("numpy_version", "scipy_version", "python_version"):
        provenance.pop(key, None)
    document["provenance"] = provenance
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p4_multi.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"F-G-F coupler fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent F-G-F coupler fixtures: {args.output}")


if __name__ == "__main__":
    main()
