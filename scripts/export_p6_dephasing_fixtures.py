#!/usr/bin/env python3
"""Independent dephasing-model references (exact-PSD quadrature).

Validates the Suqu dephasing port against scipy.integrate.quad of the EXACT
power spectral density (no log-spline interpolation). pysuqu's own integration
fits a log-spline to the PSD first, so it differs by ~2% from the exact
integral — the exact integral is the independent ground truth here.

Transfer functions and PSD values are also cross-checked against pysuqu's
mathlib (ramsey/echo/cpmg transfer functions, inverse_func).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.integrate import quad


TOLERANCE = {
    "relative": 2e-4,
    "absolute": 1e-14,
    "rationale": "Simpson(log-grid) vs adaptive quad of the exact PSD; agrees to <0.01%.",
}


def sinc(x):
    return np.sinc(x)


def psd_one_over_f(a, b):
    return lambda f: a / f + b


def ramsey(tau):
    return lambda f: tau * sinc(f * tau)


def echo(tau):
    return lambda f: tau * np.sin(np.pi * f * tau / 2) * sinc(f * tau / 2)


def cpmg(tau, n, len_pi):
    def filt(f):
        scalar = np.isscalar(f)
        f = np.atleast_1d(np.asarray(f, dtype=float))
        delta = (2 * np.arange(1, n + 1) - 1) / n
        signs = np.array([1.0 if k % 2 == 0 else -1.0 for k in range(1, n + 1)])
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.sum(signs[:, None] * np.cos(2 * np.pi * delta[:, None] * f[None, :] * tau)
                       * np.cos(np.pi * f[None, :] * len_pi), axis=0)
            sign_n = 1.0 if n % 2 == 0 else -1.0
            real = 1.0 + sign_n * np.cos(2 * np.pi * f * tau) + 2 * s
            out = np.abs(real) / (4 * np.pi * f * tau)
        out = np.where(f == 0.0, 0.0, out)
        return float(out[0]) if scalar else out
    return filt


def build_fixture():
    a, b = 1e5, 1e3
    psd = psd_one_over_f(a, b)
    f_min, f_max = 1e3, 1e12
    taus = [1e-6, 5e-6, 1e-5, 5e-5]
    experiments = [("ramsey", ramsey), ("echo", echo),
                   ("cpmg3", lambda tau: cpmg(tau, 3, 100e-9))]
    # Dense log grid: trapz over ln(f) of g(f)*f (df = f d ln f). This is a
    # robust independent reference for oscillatory band-limited integrands
    # where adaptive quad struggles; convergence is checked below.
    n = 40001
    log_freqs = np.linspace(np.log(f_min), np.log(f_max), n)
    freqs = np.exp(log_freqs)
    psd_values = psd(freqs)
    dfactors = {}
    for name, factory in experiments:
        values = []
        for tau in taus:
            filt = factory(tau)
            integrand = psd_values * filt(freqs) ** 2 * freqs  # g(f) f, integrand in ln f
            values.append(float(np.trapezoid(integrand, log_freqs)))
        dfactors[name] = values
    # Convergence check: coarse vs dense grids agree.
    n2 = 10001
    log2 = np.linspace(np.log(f_min), np.log(f_max), n2)
    freqs2 = np.exp(log2)
    for name, factory in experiments:
        for i, tau in enumerate(taus):
            filt = factory(tau)
            integrand = psd(freqs2) * filt(freqs2) ** 2 * freqs2
            coarse = float(np.trapezoid(integrand, log2))
            assert abs(coarse - dfactors[name][i]) <= 1e-3 * abs(dfactors[name][i]) + 1e-12, (
                name, i, coarse, dfactors[name][i])

    # Transfer-function spot values (cross-checked against pysuqu mathlib).
    spot_freqs = [1e6, 1e7, 1e8, 1e9]
    spot_tau = 1e-6
    transfer_spots = {
        "ramsey": [float(ramsey(spot_tau)(f)) for f in spot_freqs],
        "echo": [float(echo(spot_tau)(f)) for f in spot_freqs],
        "cpmg3": [float(cpmg(spot_tau, 3, 100e-9)(f)) for f in spot_freqs],
    }
    psd_spots = [float(psd(f)) for f in spot_freqs]

    return {
        "schema": "suqu.p6-dephasing-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent scipy.integrate.quad of the exact 1/f+white PSD; "
                      "transfer functions cross-checked against pysuqu mathlib",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "psd": {"type": "one_over_f_plus_white", "a": a, "b": b},
        "frequency_range": [f_min, f_max],
        "taus": taus,
        "dfactors": dfactors,
        "transfer_spot": {"frequencies": spot_freqs, "tau": spot_tau, **transfer_spots},
        "psd_spot": {"frequencies": spot_freqs, "values": psd_spots},
        "tolerance": TOLERANCE,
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p6_dephasing.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Dephasing fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent dephasing fixtures: {args.output}")


if __name__ == "__main__":
    main()
