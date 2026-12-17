# Suqu demo - single-qubit performance report

Generated: 2026-12-16T15:40:08+00:00  
Mode: full  |  repeats: 3  |  budget: per-bench default s  
Total benchmark wall time: 732.2 s

## Machine

| | |
|---|---|
| machine | `x86_64` |
| platform | `Linux-7.0.0-44-generic-x86_64-with-glibc2.43` |
| processor | `unknown` |
| nproc | `16` |
| python | `3.14.10` |
| numpy | `2.5.5` |
| engine_sha256_16 | `8223c06e5063eefa` |
| peak_rss_kb | `77488` |

Numbers are **medians** of repeated runs; `wall` includes process
startup (~1.5 ms per engine call), `engine` is the solver time the
engine reports for itself.

## carrier_frame_cost

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| single-qubit 20 ns Rabi rotating | 15.75 ms | 9.16 ms | 15.8 ms | 78.4 ms |
| single-qubit 20 ns Rabi lab | 83.94 ms | 68.38 ms | 83.9 ms | 42.5 ms |
| two-qubit D=36 rotating (20 ns) | 763.61 ms | 742.37 ms | 190.9 ms | 949.8 ms |
| two-qubit D=36 lab (20 ns) | 7.33 s | 7.22 s | 1831.3 ms | 931.9 ms |
| two-qubit D=243 rotating (2 ns) | 4.78 s | 4.57 s | 1195.1 ms | 56907.3 ms |
| two-qubit D=243 lab (2 ns) | 169.33 s | 169.22 s | 42331.3 ms | 212720.3 ms |

Context keys: compiler_path, dimension, duration_ns, evolutions, frame, levels, mode_count, n_cases, n_times, sample_dt_ns, total_points.

## Reading these numbers

- `wall` is what a user waits for; `engine` is the numerical work.
- A batch sweep costs **one** engine call, so per-case cost falls as the sweep grows.

- None of these numbers compare against QuTiP: this report says how fast Suqu is, not how fast it is *relative* to an alternative.

