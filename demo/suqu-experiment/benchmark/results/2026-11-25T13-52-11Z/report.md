# Suqu demo - single-qubit performance report

Generated: 2026-11-25T13:57:56+00:00  
Mode: full  |  repeats: 3  |  budget: per-bench default s  
Total benchmark wall time: 344.7 s

## Machine

| | |
|---|---|
| machine | `x86_64` |
| platform | `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` |
| processor | `x86_64` |
| nproc | `16` |
| python | `3.13.5` |
| numpy | `2.3.4` |
| engine_sha256_16 | `da3f61a0a65a6754` |
| peak_rss_kb | `76572` |

Numbers are **medians** of repeated runs; `wall` includes process
startup (~1.5 ms per engine call), `engine` is the solver time the
engine reports for itself.

## experiment types (1 transmon, 3 levels)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| Rabi (9 amplitudes) | 279.35 ms | 243.01 ms | 31.0 ms | 154.4 ms |
| Ramsey (13 delays) | 1.25 s | 1.12 s | 95.8 ms | n/a |
| T1 (13 delays, Lindblad) | 822.40 ms | 795.56 ms | 63.3 ms | n/a |
| Echo (13 delays, 1 pi) | 182.99 ms | 155.37 ms | 14.1 ms | n/a |
| CPMG (13 delays, 3 pi) | 193.44 ms | 163.57 ms | 14.9 ms | n/a |
| Spectroscopy (21 frequencies) | 337.39 ms | 278.59 ms | 16.1 ms | n/a |

Context keys: n_cases, n_times, total_points.

## sweep size (Rabi amplitudes, one engine call)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| 5 amplitudes | 167.14 ms | 144.31 ms | 33.4 ms | 166.3 ms |
| 11 amplitudes | 347.56 ms | 297.02 ms | 31.6 ms | 157.2 ms |
| 21 amplitudes | 616.47 ms | 544.35 ms | 29.4 ms | 146.0 ms |
| 41 amplitudes | 1.33 s | 1.16 s | 32.4 ms | 161.4 ms |
| 81 amplitudes | 2.46 s | 2.15 s | 30.3 ms | 150.9 ms |

Context keys: n_cases, n_times, total_points.

## output resolution (dt, 9 Rabi amplitudes)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| dt=20 ns (6 pts) | 23.23 ms | 13.81 ms | 2.6 ms | 430.1 ms |
| dt=10 ns (11 pts) | 25.89 ms | 15.20 ms | 2.9 ms | 261.5 ms |
| dt=5 ns (21 pts) | 41.07 ms | 30.35 ms | 4.6 ms | 217.3 ms |
| dt=2 ns (51 pts) | 75.45 ms | 61.22 ms | 8.4 ms | 164.4 ms |
| dt=1 ns (101 pts) | 146.08 ms | 126.26 ms | 16.2 ms | 160.7 ms |
| dt=0.5 ns (201 pts) | 281.53 ms | 246.49 ms | 31.3 ms | 155.6 ms |
| dt=0.25 ns (401 pts) | 571.88 ms | 513.95 ms | 63.5 ms | 158.5 ms |

Context keys: n_cases, n_times, total_points.

## Hilbert size (transmon levels, 9 Rabi amplitudes)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| 2 levels (dim 2) | 258.40 ms | 224.83 ms | 28.7 ms | 142.8 ms |
| 3 levels (dim 3) | 284.50 ms | 246.56 ms | 31.6 ms | 157.3 ms |
| 5 levels (dim 5) | 402.19 ms | 354.93 ms | 44.7 ms | 222.3 ms |
| 8 levels (dim 8) | 597.00 ms | 533.51 ms | 66.3 ms | 330.0 ms |
| 12 levels (dim 12) | 1.10 s | 1.00 s | 122.6 ms | 610.0 ms |
| 16 levels (dim 16) | 1.63 s | 1.48 s | 181.0 ms | 900.5 ms |

Context keys: dim, n_cases, n_times, total_points.

## closed vs open system (13 delays, dim 3)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| ket evolution (no collapse) | 84.12 ms | 66.46 ms | 6.5 ms | n/a |
| density matrix (collapse ops) | 391.45 ms | 366.11 ms | 30.1 ms | n/a |

Context keys: n_cases.

## frame choice (same pi-pulse, 2 levels)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| rotating frame | 26.08 ms | 22.64 ms | 26.1 ms | n/a |
| lab frame (dt=0.01 ns) | 550.99 ms | 500.87 ms | 551.0 ms | n/a |

Context keys: n_cases.

## shot averaging (quasi-static noise, 13 delays)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| 1 shot(s) | 71.59 ms | 55.60 ms | 5.5 ms | n/a |
| 10 shot(s) | 771.86 ms | 593.81 ms | 59.4 ms | n/a |
| 50 shot(s) | 3.88 s | 2.95 s | 298.5 ms | n/a |
| 200 shot(s) | 16.04 s | 12.16 s | 1233.6 ms | n/a |

Context keys: n_cases, shots.

## deliverable notebooks (executed end to end)

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| 01_rabi.ipynb | 8.24 s | 0.00 ms | 8240.6 ms | n/a |
| 02_ramsey_t2.ipynb | 41.36 s | 0.00 ms | 41357.1 ms | n/a |

Context keys: n_cases.

## Reading these numbers

- `wall` is what a user waits for; `engine` is the numerical work.
- A batch sweep costs **one** engine call, so per-case cost falls as the sweep grows.

- None of these numbers compare against QuTiP: this report says how fast Suqu is, not how fast it is *relative* to an alternative.

