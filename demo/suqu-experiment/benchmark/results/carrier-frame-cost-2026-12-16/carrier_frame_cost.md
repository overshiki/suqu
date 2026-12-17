# Carrier/frame cost (P89) — lab vs rotating

Measured with the demo benchmark harness (`benchmark/run_benchmarks.py --only 09
--repeats 3`) on the reference machine, engine SHA-256 prefix `8223c06e5063eefa`.
Raw medians are in `results.json`; this note records the frame comparison and
the QCIS-scope conclusion.

## Cases

- **Single-qubit 20 ns Rabi** through the real compiler path
  (`suqu_experiment.run_compiled_drive` -> `suquc --drive`): 3-level transmon
  `ec=0.22`, `ej=15`, `el=1e-5` (cyclic GHz), `f01=4.929548 GHz`; cosine
  envelope, amplitude 0.25, phase 0, duration 20 ns. Lab grid is the compiler's
  minimum density (20 samples/RF period): `dt=0.010141988 ns`, 1973 time points;
  rotating uses `dt=0.1 ns`, 201 time points.
- **Two-qubit unitary**: one `evolve` per computational basis ket, 4 evolutions
  in one program, 20 ns cosine pulse, same `ec`/`ej` in two 6-level transmons
  (`f01=4.907507 GHz`). The literal two-6-level-transmon dimension is
  **D = 6*6 = 36**; lab has 1965 points (`dt=0.010183299 ns`), rotating 201
  points.
- **Dense D=243 scaling control**: the item's "D=243 for two 6-level transmons"
  cannot be the literal two-transmon Hilbert space (6*6=36, recorded above), so
  D=243 was run on the existing dense five-3-level-transmon dimension
  (`3^5=243`, `f01=4.929546 GHz`). To keep the benchmark bounded, this control
  uses a 2 ns pulse: lab 199 points (`dt=0.010101010 ns`, 20 samples/period),
  rotating 21 points (`dt=0.1 ns`). Cost is linear in time points (200 RK4
  substeps per interval in both frames), so 20 ns is an exact point-count
  extrapolation noted below.

### Caveat on the D=243 case

`6*6=36`, not 243. The D=36 measurement is the literal two-6-level-transmon
workload; the D=243 measurement is a five-3-level-transmon dense control used
for the large-dimension scaling check.

## Measured results (median of 3 runs)

| case | frame | D | evolutions | time points | wall | engine |
|---|---|---:|---:|---:|---:|---:|
| single-qubit 20 ns Rabi | rotating | 3 | 1 | 201 | 15.75 ms | 9.16 ms |
| single-qubit 20 ns Rabi | lab | 3 | 1 | 1973 | 83.94 ms | 68.38 ms |
| two-qubit 20 ns | rotating | 36 | 4 | 201 | 0.764 s | 0.742 s |
| two-qubit 20 ns | lab | 36 | 4 | 1965 | 7.325 s | 7.219 s |
| dense control 2 ns | rotating | 243 | 4 | 21 | 4.780 s | 4.572 s |
| dense control 2 ns | lab | 243 | 4 | 199 | 169.325 s | 169.220 s |

### Lab/rotating speedups

| case | wall ratio (lab/rotating) | engine ratio | time-point ratio |
|---|---:|---:|---:|
| single-qubit 20 ns Rabi | 5.33x | 7.47x | 9.82x |
| two-qubit D=36, 20 ns | 9.59x | 9.72x | 9.78x |
| dense D=243, 2 ns | 35.42x | 37.01x | 9.48x |

For the D=243 dense control scaled to the same 20 ns pulse by time-point count
(lab 1972 intervals vs 198; rotating 200 vs 20):

- rotating: 200/20 × 4.780 s ≈ **47.8 s** for 4 evolutions;
- lab: 1972/198 × 169.325 s ≈ **1686 s (28.1 min)** for 4 evolutions;
- lab/rotating wall speedup at 20 ns: ≈ **35.3x**.

## Conclusion for the QCIS scope

Accepting the lab-frame cost is fine for the single-qubit compiler path
(84 ms wall, 5.3x) and remains possible for a two-qubit gate at D=36 (7.3 s
for a full 4-ket unitary, 9.6x), but it does **not** hold as a default for the
future multi-qubit QCIS scope: at dense D=243 a 20 ns 4-ket unitary costs about
28 minutes in the lab frame versus about 48 seconds in the rotating frame,
while the lab frame is only needed for exact carrier verification/short pulses.
The compiler/QCIS path should therefore **default to the rotating frame** for
multi-qubit work, leaving `frame="lab"` as an explicit opt-in (and retaining the
cheap lab path for single-qubit tests and validating the RWA).
