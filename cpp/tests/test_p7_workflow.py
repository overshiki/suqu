#!/usr/bin/env python3
"""P7: run every benchmark category through the public compiler -> engine path.

Each category is exercised exactly as a user would: a circuit spec (and, where
relevant, a drive/gate spec) goes into `suquc`, whose IR is executed by
`suqu_engine`. This is the consolidated public-workflow smoke test across:

  circuit      : suquc <circuit>                      -> EC spectrum
  static       : suquc <circuit> --static-demo        -> operator/truncation program
  spectrum     : suquc <circuit> --hamiltonian --spectrum
  sweep        : suquc <circuit> --sweep <fluxes>     -> per-flux programs
  multi-qubit  : suquc <circuit3> --hamiltonian --coupling
  dynamics     : suquc <circuit> --drive <drive>      -> driven observable
  gate         : suquc <circuit> --gate <gate>        -> gate metrics

Categories that are deliberately engine-level or calculator-level (arbitrary
eigensolver matrices, Lindblad collapse operators, and the standalone
dephasing/noise/readout rate calculators) are covered by their own targets; the
report at the end lists them so nothing is silently omitted.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def run_checked(command, label):
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, (label, command, result.stderr)
    return result


def compile_and_execute(compiler, engine, spec, extra, label, directory):
    spec_path = directory / f"{label}.circuit.json"
    ir_path = directory / f"{label}.ir.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    command = [compiler, str(spec_path), *extra, "-o", str(ir_path)]
    run_checked(command, label)
    result = run_checked([engine, str(ir_path)], label)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    args = parser.parse_args()

    grounded = {
        "structure_index": [1], "capacitance": [[80e-15]], "inductance": [[1e20]],
        "resistance": [[10000.0]], "flux": [[0.125]], "trunc_ener_level": [3],
        "junc_ratio": [[1.2]],
    }
    mixed3 = {
        "structure_index": [2, 1, 2],
        "capacitance": [[1.1e-13, 5.2e-15, 2.32e-14, 2.1e-15, 0.0],
                        [5.2e-15, 1.6e-13, 0.0, 0.0, 0.0],
                        [2.32e-14, 0.0, 1.42e-13, 2.32e-14, 0.0],
                        [2.1e-15, 0.0, 2.32e-14, 1.1e-13, 5.2e-15],
                        [0.0, 0.0, 0.0, 5.2e-15, 1.6e-13]],
        "inductance": [[1e20] * 5 for _ in range(5)],
        "resistance": [[1e20, 7400.0, 1e20, 1e20, 1e20],
                       [7400.0, 1e20, 1e20, 1e20, 1e20],
                       [1e20, 1e20, 7400.0 / 6, 1e20, 1e20],
                       [1e20, 1e20, 1e20, 1e20, 7400.0],
                       [1e20, 1e20, 1e20, 7400.0, 1e20]],
        "flux": [[0.0, 0.11, 0.0, 0.0, 0.0], [0.11, 0.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, 0.11, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.11],
                 [0.0, 0.0, 0.0, 0.11, 0.0]],
        "trunc_ener_level": [3, 2, 3],
        "junc_ratio": [[1.0] * 5 for _ in range(5)],
    }

    passed = []
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)

        # circuit: default EC spectrum.
        out = compile_and_execute(args.compiler, args.engine, grounded, [], "circuit", directory)
        assert "ec_eigenvalues" in out and out["ec_eigenvalues"]["eigenvalues"], out.keys()
        passed.append("circuit (suquc default -> EC spectrum)")

        # static demo.
        out = compile_and_execute(args.compiler, args.engine, grounded, ["--static-demo"], "static", directory)
        assert "identity_tensor_number" in out, out.keys()
        passed.append("static (--static-demo)")

        # spectrum.
        out = compile_and_execute(args.compiler, args.engine, grounded,
                                  ["--hamiltonian", "--spectrum"], "spectrum", directory)
        assert "analysis" in out and "f01_GHz" in out["analysis"], out.keys()
        passed.append("spectrum (--hamiltonian --spectrum)")

        # sweep.
        sweep_path = directory / "flux.json"
        sweep_path.write_text(json.dumps([{"flux": [[0.05]]}, {"flux": [[0.125]]}]), encoding="utf-8")
        sweep_ir = directory / "sweep-programs.json"
        run_checked([args.compiler, str(directory / "circuit.circuit.json"),
                     "--sweep", str(sweep_path), "-o", str(sweep_ir)], "sweep")
        programs = json.loads(sweep_ir.read_text(encoding="utf-8"))["programs"]
        assert len(programs) == 2
        for index, program in enumerate(programs):
            path = directory / f"sweep-{index}.ir.json"
            path.write_text(json.dumps(program), encoding="utf-8")
            run_checked([args.engine, str(path)], f"sweep[{index}]")
        passed.append("sweep (--sweep, per-flux programs)")

        # multi-qubit coupler.
        out = compile_and_execute(args.compiler, args.engine, mixed3,
                                  ["--hamiltonian", "--coupling"], "multi", directory)
        assert "coupling_metrics" in out and "qq_geff" in out["coupling_metrics"]["values"], out.keys()
        passed.append("multi-qubit (--hamiltonian --coupling)")

        # dynamics: driven observable.
        drive_path = directory / "drive.json"
        drive_path.write_text(json.dumps({"duration": 4.0, "sample_dt": 0.5,
                                          "shape": "cosine", "peak_amp": 0.1,
                                          "observable": "number"}), encoding="utf-8")
        out = compile_and_execute(args.compiler, args.engine, grounded,
                                  ["--drive", str(drive_path)], "dynamics", directory)
        assert "observable" in out and len(out["observable"]) >= 2, out.keys()
        passed.append("dynamics (--drive, driven observable)")

        # gate: gate metrics.
        gate_path = directory / "gate.json"
        gate_path.write_text(json.dumps({
            "duration": 4.0, "sample_dt": 0.5, "shape": "cosine", "peak_amp": 0.1,
            "frame": "rotating", "f01_ghz": 4.762644473742975,
            "target_unitary": [[0, 1], [1, 0]],
            "basis": [[1, 0, 0], [0, 1, 0]],
        }), encoding="utf-8")
        out = compile_and_execute(args.compiler, args.engine, grounded,
                                  ["--gate", str(gate_path)], "gate", directory)
        assert "gate" in out and "process_fidelity" in out["gate"], out.keys()
        passed.append("gate (--gate, fidelity/leakage)")

    for item in passed:
        print(f"PASS public workflow: {item}")
    print("PASS P7 public-workflow sweep over all compiler->engine categories")
    print("NOTE engine-level/calculator categories covered by their own targets: "
          "eigensolver (p2_spectrum), Lindblad (p6_lindblad), "
          "dephasing/noise/readout rate calculators (p6_*)")


if __name__ == "__main__":
    main()
