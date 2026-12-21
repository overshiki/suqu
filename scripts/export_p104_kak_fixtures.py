#!/usr/bin/env python3
"""Export independent NumPy/SciPy fixtures for the pure-OCaml KAK library.

The reference implementation here uses only NumPy and SciPy (no pysuqu, no
QuTiP, no engine output).  It follows the documented convention:

    U = exp(i (a XX + b YY + c ZZ)) up to local SU(2) x SU(2) factors
    M = 1/sqrt(2) [[1, i, 0, 0], [0, 0, i, 1], [0, 0, i, -1], [1, -i, 0, 0]]
    Weyl chamber: pi/4 >= a >= b >= |c|, b >= 0, c may be negative.

Coverage:
  * named two-qubit gates (I, CZ, CNOT, iSWAP, SWAP, B and aliases);
  * canonical Weyl chamber corners/faces including negative c;
  * deterministic random SU(4) matrices;
  * degenerate local SU(2) x SU(2) products.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402

I2 = np.eye(2, dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
XX = np.kron(X, X)
YY = np.kron(Y, Y)
ZZ = np.kron(Z, Z)
MAGIC = (1.0 / np.sqrt(2.0)) * np.array(
    [
        [1.0, 1.0j, 0.0, 0.0],
        [0.0, 0.0, 1.0j, 1.0],
        [0.0, 0.0, 1.0j, -1.0],
        [1.0, -1.0j, 0.0, 0.0],
    ],
    dtype=complex,
)

PI4 = np.pi / 4.0
TOL = 1e-8
RECON_TOL = 1e-9


def cjson(z: complex) -> dict:
    return {"re": float(np.real(z)), "im": float(np.imag(z))}


def json_matrix(matrix: np.ndarray) -> list[list[dict]]:
    return [[cjson(matrix[r, c]) for c in range(matrix.shape[1])]
            for r in range(matrix.shape[0])]


def weyl_matrix(a: float, b: float, c: float) -> np.ndarray:
    return expm(1.0j * (a * XX + b * YY + c * ZZ))


def reference_decompose(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Independent NumPy/SciPy KAK coordinate extractor.

    Returns (a, b, c, reconstruction_error_up_to_global_phase).
    """
    u = np.asarray(matrix, dtype=complex)
    if u.shape != (4, 4):
        raise ValueError("expected 4x4 matrix")
    det = np.linalg.det(u)
    # Normalize to SU(4) so the magic-basis symmetric unitary has det one.
    u_norm = u * np.exp(-1.0j * np.angle(det) / 4.0)
    um = MAGIC.conj().T @ u_norm @ MAGIC
    a_mat = um.T @ um
    b_real = np.real(a_mat)
    c_real = np.imag(a_mat)

    q = None
    for alpha in (0.6180339887498949, 0.3819660112501051,
                  0.7548776662466927):
        r_mat = b_real + alpha * c_real
        _, vectors = eigh(r_mat)
        rotated = vectors.T @ a_mat @ vectors
        off = np.max(np.abs(rotated - np.diag(np.diag(rotated))))
        if off <= 1e-9:
            q = vectors
            break
    if q is None:
        raise RuntimeError("reference: failed to diagonalize magic matrix")
    if np.linalg.det(q) < 0.0:
        q[:, 3] *= -1.0
    o2 = q.T
    v = um @ q
    d = np.zeros(4, dtype=complex)
    o1 = np.zeros((4, 4), dtype=float)
    for j in range(4):
        p = int(np.argmax(np.abs(v[:, j])))
        if abs(v[p, j]) <= 1e-14:
            raise RuntimeError("reference: zero phase column")
        d[j] = v[p, j] / abs(v[p, j])
        o1[:, j] = np.real(v[:, j] * np.conj(d[j]))
    if np.linalg.det(o1) < 0.0:
        d[0] *= -1.0
        o1[:, 0] *= -1.0
    if np.linalg.det(o1) < 0.0 or np.linalg.det(o2) < 0.0:
        raise RuntimeError("reference: local determinant not +1")

    candidates = []
    import itertools

    for perm in itertools.permutations(range(4)):
        for g in (1.0 + 0.0j, 1.0j):
            for mask in range(16):
                if bin(mask).count("1") % 2:
                    continue
                signs = [(-1.0 if (mask >> j) & 1 else 1.0)
                         for j in range(4)]
                dc = np.array([signs[j] * g * d[perm[j]]
                               for j in range(4)], dtype=complex)
                theta = np.angle(dc)
                a = 0.5 * (theta[0] + theta[2])
                b = 0.5 * (theta[1] + theta[2])
                c = 0.5 * (theta[0] + theta[1])
                # Chamber validation.
                if not (a >= -TOL and a <= PI4 + TOL and
                        b >= -TOL and b <= a + TOL and
                        abs(c) <= b + TOL):
                    continue
                # The canonical phases must match the chosen coordinates.
                expected = np.exp(1.0j * np.array([
                    a - b + c, -a + b + c, a + b - c, -a - b - c
                ]))
                if np.max(np.abs(expected - dc)) > 1e-6:
                    continue
                candidates.append((a, b, c, perm, g, signs))
    if not candidates:
        raise RuntimeError("reference: no Weyl chamber representative found")

    def score(item):
        a, b, c, *_ = item
        # Match the OCaml tie-break: prefer larger c, then a, then b.
        return (round(c / 1e-8), round(a / 1e-8), round(b / 1e-8))

    best = max(candidates, key=score)
    a, b, c, perm, g, signs = best

    def clamp(x):
        if abs(x) < 1e-11:
            return 0.0
        if abs(x - PI4) < 1e-11:
            return PI4
        if abs(x + PI4) < 1e-11:
            return -PI4
        return x

    a = max(0.0, clamp(a)) if a < 0.0 and a > -1e-9 else clamp(a)
    b = max(0.0, clamp(b)) if b < 0.0 and b > -1e-9 else clamp(b)
    c = clamp(c)

    # Reconstruct independently to verify the reference itself.
    p_mat = np.zeros((4, 4), dtype=float)
    for j in range(4):
        p_mat[j, perm[j]] = 1.0
    s_mat = np.diag(signs)
    o1p = o1 @ p_mat.T @ s_mat
    o2p = p_mat @ o2
    if np.linalg.det(o1p) < 0.0:
        reflection = np.diag([-1.0, 1.0, 1.0, 1.0])
        o1p = o1p @ reflection
        o2p = reflection @ o2p
    if abs(g - 1.0j) < 1e-12:
        phase = 1.0j
        o1p = -o1p
    else:
        phase = 1.0
    dc = np.array([
        signs[j] * g * d[perm[j]] for j in range(4)
    ], dtype=complex)
    # Local extraction on o1p/o2p via magic basis.
    def local_factors(o_real):
        l_mat = MAGIC @ o_real @ MAGIC.conj().T
        best_norm = -1.0
        best_block = None
        for p in range(2):
            for q in range(2):
                block = l_mat[2 * p:2 * p + 2, 2 * q:2 * q + 2]
                norm = float(np.sum(np.abs(block) ** 2))
                if norm > best_norm:
                    best_norm = norm
                    best_block = block
        scale = np.sqrt(best_norm / 2.0)
        b_fac = best_block / scale
        a_fac = np.zeros((2, 2), dtype=complex)
        for p in range(2):
            for q in range(2):
                block = l_mat[2 * p:2 * p + 2, 2 * q:2 * q + 2]
                a_fac[p, q] = np.sum(np.conj(b_fac) * block) / 2.0
        def norm_su2(mat):
            root = np.sqrt(np.linalg.det(mat))
            return mat / root
        k1 = norm_su2(a_fac)
        k2 = norm_su2(b_fac)
        p0 = int(np.argmax(np.abs(l_mat)))
        r0, c0 = divmod(p0, 4)
        t = np.kron(k1, k2)
        ratio = l_mat[r0, c0] / t[r0, c0]
        if abs(ratio + 1.0) < 1e-5:
            k1 = -k1
        elif abs(ratio - 1.0) > 1e-5:
            raise RuntimeError(f"reference: unexpected local phase {ratio}")
        return k1, k2
    k1, k2 = local_factors(o1p)
    k3, k4 = local_factors(o2p)
    rec = phase * np.kron(k1, k2) @ weyl_matrix(a, b, c) @ np.kron(k3, k4)
    # Compare up to a global phase (for SU(4), it should be exact).
    overlap = np.vdot(u_norm, rec)
    if abs(overlap) > 1e-12:
        rec_aligned = rec * (overlap / abs(overlap)).conj()
    else:
        rec_aligned = rec
    error = float(np.max(np.abs(u_norm - rec_aligned)))
    return float(a), float(b), float(c), error


def random_su4(rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))
    q, _ = np.linalg.qr(raw)
    q = q * np.exp(-1.0j * np.angle(np.linalg.det(q)) / 4.0)
    return q


def random_su2(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    return (np.cos(angle) * I2 +
            1.0j * np.sin(angle) *
            (axis[0] * X + axis[1] * Y + axis[2] * Z))


def named_matrix(name: str) -> np.ndarray:
    if name == "I":
        return np.eye(4, dtype=complex)
    if name == "CZ":
        return np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
    if name in ("CNOT", "CX"):
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=complex,
        )
    if name in ("iSWAP", "ISWAP"):
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]],
            dtype=complex,
        )
    if name == "SWAP":
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=complex,
        )
    if name == "B":
        return weyl_matrix(PI4, np.pi / 8.0, 0.0)
    raise KeyError(name)


NAMED_EXPECTED = {
    "I": (0.0, 0.0, 0.0),
    "CZ": (PI4, 0.0, 0.0),
    "CNOT": (PI4, 0.0, 0.0),
    "CX": (PI4, 0.0, 0.0),
    "iSWAP": (PI4, PI4, 0.0),
    "ISWAP": (PI4, PI4, 0.0),
    "SWAP": (PI4, PI4, PI4),
    "B": (PI4, np.pi / 8.0, 0.0),
}


def check_reference_coords(label: str, matrix: np.ndarray,
                           expected: tuple[float, float, float]) -> list[float]:
    a, b, c, err = reference_decompose(matrix)
    if err > RECON_TOL:
        raise RuntimeError(f"{label}: reference reconstruction error {err}")
    got = np.array([a, b, c])
    want = np.array(expected)
    if np.max(np.abs(got - want)) > 2e-7:
        raise RuntimeError(f"{label}: reference coords {got} != {want}")
    return [a, b, c]


def build_fixture() -> dict:
    rng = np.random.default_rng(1042025)

    named = []
    for name in ("I", "CZ", "CNOT", "CX", "iSWAP", "ISWAP", "SWAP", "B"):
        matrix = named_matrix(name)
        assert np.max(np.abs(matrix.conj().T @ matrix - np.eye(4))) < 1e-12
        coords = check_reference_coords("named:" + name, matrix,
                                        NAMED_EXPECTED[name])
        named.append({
            "name": name,
            "matrix": json_matrix(matrix),
            "weyl": coords,
        })

    chamber_points = [
        ("origin", 0.0, 0.0, 0.0),
        ("cnot_corner", PI4, 0.0, 0.0),
        ("iswap_corner", PI4, PI4, 0.0),
        ("swap_corner", PI4, PI4, PI4),
        ("b_point", PI4, np.pi / 8.0, 0.0),
        ("c_positive_face", PI4, np.pi / 8.0, np.pi / 16.0),
        ("c_negative_face", PI4, np.pi / 8.0, -np.pi / 16.0),
        ("c_equals_b_face", PI4, np.pi / 8.0, np.pi / 8.0),
        ("a_upper_face", PI4, PI4, np.pi / 8.0),
        ("a_upper_negative_c_corner", PI4, PI4, -PI4),
        ("interior_symmetric", 0.31, 0.31, 0.31),
        ("interior_generic", 0.57, 0.24, -0.11),
    ]
    chamber = []
    for name, a, b, c in chamber_points:
        matrix = weyl_matrix(a, b, c)
        got_a, got_b, got_c, err = reference_decompose(matrix)
        if err > RECON_TOL:
            raise RuntimeError(
                f"chamber:{name}: reconstruction error {err}")
        coords = [got_a, got_b, got_c]
        if not (got_a >= -TOL and got_a <= PI4 + TOL and
                got_b >= -TOL and got_b <= got_a + TOL and
                abs(got_c) <= got_b + TOL):
            raise RuntimeError(f"chamber:{name}: result outside chamber")
        chamber.append({
            "name": name,
            "requested_weyl": [a, b, c],
            "weyl": coords,
            "matrix": json_matrix(matrix),
        })

    random_cases = []
    for index in range(12):
        matrix = random_su4(rng)
        a, b, c, err = reference_decompose(matrix)
        if err > RECON_TOL:
            raise RuntimeError(f"random[{index}]: reconstruction error {err}")
        if not (a >= -TOL and a <= PI4 + TOL and b >= -TOL and
                b <= a + TOL and abs(c) <= b + TOL):
            raise RuntimeError(f"random[{index}]: not in chamber")
        random_cases.append({
            "name": f"random_su4_{index:02d}",
            "matrix": json_matrix(matrix),
            "weyl": [a, b, c],
        })

    local_cases = []
    for index in range(5):
        k1 = random_su2(rng)
        k2 = random_su2(rng)
        matrix = np.kron(k1, k2)
        coords = check_reference_coords("local-%d" % index, matrix,
                                        (0.0, 0.0, 0.0))
        local_cases.append({
            "name": f"local_su2_{index:02d}",
            "matrix": json_matrix(matrix),
            "weyl": coords,
        })
    # A diagonal local operation with degenerate spectrum.
    degenerate = np.kron(Z, I2)
    coords = check_reference_coords("degenerate_z_i", degenerate,
                                    (0.0, 0.0, 0.0))
    local_cases.append({
        "name": "degenerate_z_i",
        "matrix": json_matrix(degenerate),
        "weyl": coords,
    })

    return {
        "schema": "suqu.p104.kak.v1",
        "provenance": trusted_provenance(
            "independent NumPy/SciPy magic-basis KAK reference and SciPy "
            "expm Weyl cores"
        ),
        "tolerance": {
            "absolute": 2e-7,
            "relative": 2e-7,
            "reconstruction_absolute": RECON_TOL,
            "rationale": "double precision KAK reconstruction/algebra with "
                         "degenerate-spectrum tolerance",
        },
        "named_gates": named,
        "chamber_points": chamber,
        "random_su4": random_cases,
        "degenerate_local": local_cases,
    }


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p104_kak.json"
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p104 KAK fixture drift: {output}")
        print(f"p104 KAK fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
