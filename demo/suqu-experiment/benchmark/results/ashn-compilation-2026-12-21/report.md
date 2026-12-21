# Suqu demo - single-qubit performance report

Generated: 2026-12-21T09:00:09+00:00  
Mode: full  |  repeats: 2  |  budget: 300.0 s  
Total benchmark wall time: 94.4 s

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
| peak_rss_kb | `78028` |

Numbers are **medians** of repeated runs; `wall` includes process
startup (~1.5 ms per engine call), `engine` is the solver time the
engine reports for itself.

## 10_ashn_compilation

| case | wall | engine | per case | per 1000 output points |
|---|---|---|---|---|
| ashn 9q B (5 blocks) | 916.36 ms | 766.24 ms | 183.3 ms | n/a |
| qcis 9q B (5 blocks) | 1.96 s | 1.68 s | 391.7 ms | n/a |
| ashn 9q SU4 (5 blocks) | 901.60 ms | 772.29 ms | 180.3 ms | n/a |
| qcis 9q SU4 (5 blocks) | 1.99 s | 1.70 s | 398.4 ms | n/a |
| ashn 36q B (18 blocks) | 4.01 s | 3.35 s | 222.7 ms | n/a |
| qcis 36q B (18 blocks) | 8.84 s | 7.60 s | 491.1 ms | n/a |
| ashn 36q SU4 (18 blocks) | 3.93 s | 3.36 s | 218.2 ms | n/a |
| qcis 36q SU4 (18 blocks) | 8.92 s | 7.65 s | 495.8 ms | n/a |

Context keys: gate, n_blocks, n_cases, n_qubits, target.

## Reading these numbers

- `wall` is what a user waits for; `engine` is the numerical work.
- A batch sweep costs **one** engine call, so per-case cost falls as the sweep grows.

- None of these numbers compare against QuTiP: this report says how fast Suqu is, not how fast it is *relative* to an alternative.

