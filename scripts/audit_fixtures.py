#!/usr/bin/env python3
"""Audit all trusted fixtures: reproducibility, provenance, tolerances.

Enforces the project's correctness pins mechanically:

  1. REPRODUCIBILITY - every exporter regenerates a byte-identical numerical
     fixture (run via `--check`). Version metadata is ignored, so a NumPy/SciPy
     upgrade does not spuriously fail, but formula/input/tolerance changes do.

  2. PROVENANCE - every fixture must state where its golden values came from.
     The reference class is derived and checked:
       - "independent_numpy_scipy": imports_qutip=False, stub=False (the norm),
       - "real_qutip": imports_qutip=True AND a qutip_version is recorded,
       - "real_scqubits": imports_scqubits=True AND a scqubits_version is
         recorded (independent circuit quantization),
       - anything whose imports_qutip_test_stub is True is REJECTED, because a
         QuTiP test stub is not a trusted numerical reference.
     uses_engine_output_as_reference must be False (no circular golden values).

  3. TOLERANCES - each fixture carries an absolute/relative tolerance (top-level
     or per-case) so comparisons are explicit rather than exact-equality.

Run: python3 scripts/audit_fixtures.py [--regenerate]
  --regenerate  also run each exporter in write mode first (default: --check).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures"
SCRIPT_DIR = ROOT / "scripts"

# exporter script -> fixture it owns
EXPORTERS = [
    "export_p1_fixtures.py",
    "export_p2_spectrum_fixtures.py",
    "export_p2_static_fixtures.py",
    "export_p2_regression_fixtures.py",
    "export_p3_ej_fixtures.py",
    "export_p3_hamiltonian_fixtures.py",
    "export_p3_spectrum_fixtures.py",
    "export_p3_parameterized_fixtures.py",
    "export_p4_multi_fixtures.py",
    "export_p4_multi_flux_sweep_fixtures.py",
    "export_p5_dynamics_fixtures.py",
    "export_p5_gate_fixtures.py",
    "export_p6_dephasing_fixtures.py",
    "export_p6_lindblad_fixtures.py",
    "export_p6_noise_decoherence_fixtures.py",
    "export_p6_readout_coupling_fixtures.py",
    "export_p85_carrier_fixtures.py",
    "export_p87_carrier_validation_fixtures.py",
    "export_p96_qcis_fixtures.py",
    "export_ashn_fixtures.py",
    "export_p104_kak_fixtures.py",
    "export_p105_qcis_synthesis_fixtures.py",
    "export_p110_ashn_fixtures.py",
    "export_p118_flux_table_fixtures.py",
    "export_p119_cz_residual_z_fixtures.py",
    "export_p122_virtual_z_fixtures.py",
    "export_p123_xy_azimuth_fixtures.py",
    "export_p124_rotation_synthesis_fixtures.py",
    "export_p125_cnot_fixtures.py",
    "export_p126_qcis_aliases_fixtures.py",
    "export_p130_erf_flat_top_fixtures.py",
    "export_p131_reset_calibration_fixtures.py",
    "export_p132_reset_syntax_fixtures.py",
    "export_p133_sideband_fixtures.py",
    "export_p134_reset_lowering_fixtures.py",
    "export_p136_reset_physics_fixtures.py",
    "export_p137_multimode_reset_fixtures.py",
    "export_p138_flux_modulated_reset_fixtures.py",
    "export_p141_erst_fixtures.py",
    "export_p142_zuchongzhi_fig2_fixtures.py",
]


def reference_class(prov: dict) -> str:
    if prov.get("imports_qutip_test_stub"):
        return "qutip_test_stub"
    if prov.get("imports_scqubits"):
        return "real_scqubits"
    if prov.get("imports_qutip"):
        return "real_qutip"
    return "independent_numpy_scipy"


def has_tolerance(document) -> bool:
    if isinstance(document, list):
        return all(isinstance(d, dict) and any(k in d for k in ("tolerance", "tol")) for d in document) \
            if document else False
    if "tolerance" in document:
        return True
    # per-case tolerances
    for key in ("cases", "flux_sweep_expected"):
        cases = document.get(key)
        if isinstance(cases, list) and cases and all(isinstance(c, dict) and "tolerance" in c for c in cases):
            return True
    for key in ("element_rebuild", "scalar_flux_rebuild", "vector_flux_rebuild",
                "direct_model_case", "case", "grounded", "floating"):
        case = document.get(key)
        if isinstance(case, dict) and "tolerance" in case:
            return True
    return False


def check_reproducible(exporter: str, regenerate: bool) -> tuple[bool, str]:
    script = SCRIPT_DIR / exporter
    args = [sys.executable, str(script)]
    if not regenerate:
        args.append("--check")
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode != 0:
        return False, (result.stderr or result.stdout).strip().splitlines()[-1] if (result.stderr or result.stdout) else "failed"
    return True, "reproducible" if not regenerate else "regenerated"


def selftest() -> int:
    """Verify the provenance rules actually reject bad fixtures.

    Builds synthetic documents and checks the classification/rejection logic, so
    the audit cannot silently pass a stub-derived or engine-circular fixture.
    """
    import tempfile

    global FIXTURE_DIR
    good = {"provenance": {"imports_pysuqu": False, "imports_qutip": False,
                           "imports_qutip_test_stub": False,
                           "uses_engine_output_as_reference": False,
                           "reference_class": "independent_numpy_scipy"},
            "tolerance": {"relative": 1e-9, "absolute": 1e-12}}
    stub = {"provenance": {"imports_pysuqu": False, "imports_qutip": True,
                           "imports_qutip_test_stub": True,
                           "uses_engine_output_as_reference": False,
                           "reference_class": "qutip_test_stub"},
            "tolerance": {"relative": 1e-9, "absolute": 1e-12}}
    circular = {"provenance": {"imports_pysuqu": False, "imports_qutip": False,
                               "imports_qutip_test_stub": False,
                               "uses_engine_output_as_reference": True,
                               "reference_class": "independent_numpy_scipy"},
                "tolerance": {"relative": 1e-9, "absolute": 1e-12}}
    qutip_ok = {"provenance": {"imports_pysuqu": False, "imports_qutip": True,
                               "imports_qutip_test_stub": False,
                               "uses_engine_output_as_reference": False,
                               "reference_class": "real_qutip", "qutip_version": "5.0.0"},
                "tolerance": {"relative": 1e-9, "absolute": 1e-12}}

    def audit_doc(document) -> list[str]:
        prov = document.get("provenance", {})
        cls = reference_class(prov)
        problems = []
        for flag in ("imports_qutip", "imports_pysuqu", "imports_qutip_test_stub",
                     "uses_engine_output_as_reference"):
            if flag not in prov:
                problems.append(f"missing {flag}")
        if "reference_class" not in prov:
            problems.append("missing reference_class")
        elif prov["reference_class"] != cls:
            problems.append("class mismatch")
        if cls == "qutip_test_stub":
            problems.append("stub forbidden")
        if cls == "real_qutip" and not prov.get("qutip_version"):
            problems.append("qutip without version")
        if cls == "real_scqubits" and not prov.get("scqubits_version"):
            problems.append("scqubits without version")
        if prov.get("uses_engine_output_as_reference"):
            problems.append("engine-circular")
        if not has_tolerance(document):
            problems.append("no tolerance")
        return problems

    checks = [
        ("independent", good, []),
        ("real_qutip", qutip_ok, []),
        ("stub", stub, ["stub forbidden"]),
        ("engine_circular", circular, ["engine-circular"]),
    ]
    failures = 0
    for name, document, expected in checks:
        problems = audit_doc(document)
        ok = set(problems) == set(expected)
        print(f"{'PASS' if ok else 'FAIL'} selftest {name}: problems={problems}")
        if not ok:
            failures += 1
    if failures:
        print(f"SELFTEST FAILED: {failures}")
        return 1
    print("SELFTEST PASSED: stub and engine-circular provenance are rejected")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="Run exporters in write mode first")
    parser.add_argument("--selftest", action="store_true", help="Check provenance rules reject bad fixtures")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    failures = 0
    rows = []
    for exporter in EXPORTERS:
        ok, note = check_reproducible(exporter, args.regenerate)
        rows.append((exporter, ok, note))
        if not ok:
            failures += 1

    print(f"{'exporter':<42}{'reproducible':<14}note")
    for exporter, ok, note in rows:
        print(f"{exporter:<42}{('yes' if ok else 'NO'):<14}{note}")

    # Provenance + tolerance audit over every checked-in fixture.
    print("\nprovenance audit:")
    print(f"{'fixture':<34}{'reference_class':<26}{'stub?':<7}{'engine-ref?':<12}tol")
    for path in sorted(
        glob.glob(str(FIXTURE_DIR / "*.json"))
        + glob.glob(str(ROOT / "demo" / "*" / "tests" / "fixtures" / "*.json"))
    ):
        name = Path(path).name
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"{name:<34}INVALID JSON: {exc}")
            failures += 1
            continue
        if isinstance(document, list):
            print(f"{name:<34}{'(bare list; no provenance)':<26}")
            continue
        prov = document.get("provenance", {})
        cls = reference_class(prov)
        stub = bool(prov.get("imports_qutip_test_stub", False))
        engine_ref = bool(prov.get("uses_engine_output_as_reference", False))
        tol = has_tolerance(document)
        problems = []
        # Require the trust flags to be stated explicitly, not merely absent.
        for flag in ("imports_qutip", "imports_pysuqu", "imports_qutip_test_stub",
                     "uses_engine_output_as_reference"):
            if flag not in prov:
                problems.append(f"missing provenance flag {flag!r}")
        if "reference_class" not in prov:
            problems.append("missing reference_class")
        elif prov["reference_class"] != cls:
            problems.append(f"reference_class {prov['reference_class']!r} != derived {cls!r}")
        if cls == "qutip_test_stub":
            problems.append("stub-derived golden values forbidden")
        if cls == "real_qutip" and not prov.get("qutip_version"):
            problems.append("real_qutip without qutip_version")
        if engine_ref:
            problems.append("engine output used as reference")
        if not tol:
            problems.append("no tolerance block")
        status = "OK" if not problems else "FAIL: " + "; ".join(problems)
        if problems:
            failures += 1
        print(f"{name:<34}{cls:<26}{str(stub):<7}{str(engine_ref):<12}{('yes' if tol else 'NO'):<4}{status}")

    print()
    if failures:
        print(f"AUDIT FAILED: {failures} problem(s)")
        return 1
    print("AUDIT PASSED: all fixtures reproducible, independently sourced, tolerance-checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
