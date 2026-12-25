# Parallel execution benchmarks: CPU threads and multi-GPU

Date: 2026-12-25. Machine: x86_64, 128-core Xeon Gold 6530,
2× NVIDIA RTX 5090 (of 8) for the GPU rows. Design:
`docs/parallel-execution-design.md`.

Workload: Zuchongzhi Fig. 2 panel-(b) e-RST sweep (196 points,
14×14 grid, paper profile) hand-fused into ONE IR program — 196
independent Lindblad cases (qutrit × 2-level resonator, d = 6, K = 4 drives,
1 collapse, 961 time points, flux-modulated `Ej(Phi(t))` model). One engine
process per row; GPU rows use physical GPUs 4 and 5 (`CUDA_VISIBLE_DEVICES`).

| backend | SUQU_CPU_THREADS | GPU devices | wall (s) | speedup vs 1-thread CPU |
|---|---:|---:|---:|---:|
| cpu | 1 | 1 | 535.1 | 1.0× |
| cpu | 8 | 1 | 72.6 | 7.4× |
| cpu | 32 | 1 | 23.3 | 22.9× |
| cpu | 64 | 1 | 17.8 | 30.1× |
| gpu | - | 1 | 55.4 | 9.7× |
| gpu | - | 2 | 31.4 | 17.0× |

Correctness: CPU outputs are byte-identical across thread counts; GPU results
match 1-thread CPU with max diff 3.929e-15, and 1 vs 2 GPU devices agree
to 0.000e+00.

Extrapolating to the full paper panel (41×41 + 41 = 1722 points, linear):
1-thread CPU ≈ 78.4 min; the best row
(64-thread CPU at 30.1×)
≈ 2.6 min;
2-GPU at 17.0× ≈ 4.6 min.

Per-point data: `results.csv`.
