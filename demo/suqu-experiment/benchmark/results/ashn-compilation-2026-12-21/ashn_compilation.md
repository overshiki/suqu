# AshN B/SU(4) compilation and simulation at 9- and 36-qubit scale

Date: 2026-12-21.  Source bench: `benchmark/benches/10_ashn_compilation.py`.
Raw harness report and JSON: `report.md`, `results.json` in this directory.
Machine: x86_64 Linux, Python 3.14.10, NumPy 2.5.5, CPU engine
`suqu_engine` (sha256 prefix `8223c06e5063eefa`), compiler `suquc`.
Numbers are medians over 2 repetitions (wall includes compiler and engine
subprocess startup; engine is the solver time reported by the engine).

## Workload

The AshN IR-v1 lowering models one calibrated effective pair (4×4), so the
9- and 36-qubit scale is evaluated as a **pair-factorised register workload**
(no claim of a dense `2^36` statevector):

- 9 qubits: four disjoint calibrated pairs (`Q01-Q02`, `Q03-Q04`, `Q05-Q06`,
  `Q07-Q08`) plus one single-qubit `U3` block on `Q09` (using the last pair
  calibration with its partner idle).  Each pair gets a B or SU(4) gate.
- 36 qubits: eighteen disjoint calibrated pairs.
- Each block is an abstract `suqu-json` program (`Abstract.B` or
  `Abstract.Weil(0.6, 0.3, 0.1)`, plus barrier and terminal measurement),
  compiled with `suquc --format suqu-json --target ...` and executed by
  `suqu_engine`.
- AshN calibration: rotating frame, exchange `g/2π = 0.025 GHz`, B duration
  10 ns at ratio `Ω1/g = 2.238`, PMW-4 pulse durations 5/10 ns.
- QCIS comparison: the same abstract block compiled with `--target qcis`
  using a two-qubit QCIS calibration (5 ns envelopes, 5 ns coupler flux
  envelope) and a two-qubit coupled circuit JSON; each pair simulation uses
  the existing QCIS path.  The single block uses the single-qubit QCIS path.

## Results (medians, 2 repeats)

| case | blocks | wall (ms) | engine (ms) | wall / block (ms) |
| --- | ---: | ---: | ---: | ---: |
| AshN 9 qubits, B | 5 | 916.36 | 766.24 | 183.3 |
| QCIS 9 qubits, B | 5 | 1958.60 | 1677.71 | 391.7 |
| AshN 9 qubits, SU(4) | 5 | 901.60 | 772.29 | 180.3 |
| QCIS 9 qubits, SU(4) | 5 | 1991.88 | 1703.76 | 398.4 |
| AshN 36 qubits, B | 18 | 4008.47 | 3348.87 | 222.7 |
| QCIS 36 qubits, B | 18 | 8840.12 | 7601.90 | 491.1 |
| AshN 36 qubits, SU(4) | 18 | 3928.26 | 3361.08 | 218.2 |
| QCIS 36 qubits, SU(4) | 18 | 8924.85 | 7654.39 | 495.8 |

Ratios (QCIS wall / AshN wall): 2.14× (9q B), 2.21× (9q SU4), 2.21× (36q B),
2.27× (36q SU4).  AshN B and AshN SU(4) have essentially identical compile +
simulate cost because both synthesize to two calibrated B gates plus PMW-4
single-qubit factors; the QCIS path spends its extra time in KAK + six-CZ
synthesis and the multi-level transmon evolution.

## Scope / caveats

- The 9/36-qubit timings sum independent pair blocks; they are not a
  simulation of a dense 9- or 36-qubit entangled wavefunction.
- Both paths use the same representative pair calibration settings, not
  hardware-measured calibration fits.
- These numbers compare compilation + simulation wall time on this machine;
  they are not a hardware fidelity assertion.
