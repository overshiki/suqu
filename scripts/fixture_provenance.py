#!/usr/bin/env python3
"""Shared provenance helpers for fixture exporters.

Every trusted fixture must declare, explicitly and uniformly:
  - imports_pysuqu / imports_qutip / imports_qutip_test_stub
  - uses_engine_output_as_reference
  - reference_class, derived consistently from the above
so scripts/audit_fixtures.py can mechanically distinguish genuinely
independent references from QuTiP-stub or engine-circular ones.
"""

from __future__ import annotations

REFERENCE_CLASS_INDEPENDENT = "independent_numpy_scipy"
REFERENCE_CLASS_QUTIP = "real_qutip"
REFERENCE_CLASS_STUB = "qutip_test_stub"


def trusted_provenance(method: str, *, imports_qutip: bool = False,
                       qutip_version: str | None = None,
                       extra: dict | None = None) -> dict:
    """Build a provenance dict for an independently-sourced fixture.

    By default the reference is independent NumPy/SciPy (no pysuqu, no QuTiP).
    Pass imports_qutip=True (+ qutip_version) only for genuine real-QuTiP
    golden values; never for the test stub.
    """
    reference_class = REFERENCE_CLASS_QUTIP if imports_qutip else REFERENCE_CLASS_INDEPENDENT
    provenance = {
        "method": method,
        "imports_pysuqu": False,
        "imports_qutip": imports_qutip,
        "imports_qutip_test_stub": False,
        "uses_engine_output_as_reference": False,
        "reference_class": reference_class,
    }
    if imports_qutip:
        if not qutip_version:
            raise ValueError("real QuTiP provenance requires qutip_version")
        provenance["qutip_version"] = qutip_version
    if extra:
        provenance.update(extra)
    return provenance
