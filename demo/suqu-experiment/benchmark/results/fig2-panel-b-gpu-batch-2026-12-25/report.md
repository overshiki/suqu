# Fig. 2 panel (b) e-RST sweep: batched GPU vs sequential CPU

Date: 2026-12-25. Machine: x86_64, GPU: NVIDIA RTX 5090
(driver 615.71.09), `CUDA_VISIBLE_DEVICES=5`.

Workload: Zuchongzhi Fig. 2 panel (b) — standalone `ERST Q01` (e-RST sideband reset)
on the paper profile (`profiles/zuchongzhi_fig2_paper.json`), initial state |e,0>,
**flux-modulated** `Ej(Phi(t))` QCIS lowering: qutrit x 2-level resonator (d = 6),
K = 4 sampled drives, 1 collapse operator, 961 time points (dt = 0.05 ns),
200 RK4 substeps per interval. Grid: 14 frequencies x 14 amplitudes
= 196 points (panel-b coarse windows 1.47-1.68 GHz, 0.001-0.061 Phi0).

Protocol: every point compiled with `suquc --format qcis --target qcis`
(3.4 s total). GPU: all 196 programs in one
`{"version":1,"programs":[...]}` envelope, one `suqu_engine_cuda` process
(persistent scheduler batches all density cases). CPU: the status-quo sweep
mode, one `suqu_engine` subprocess per point. Accuracy compares the final
density matrix of every point.

## Results

| mode | wall time | per-point |
|---|---:|---:|
| GPU batched (1 launch, 196 cases) | 55.9 s | 285.2 ms |
| CPU sequential (196 engine calls) | 536.2 s | 2735.8 ms |

**Speedup: 9.59x** (batched GPU wall vs sequential CPU wall).

| accuracy metric | value |
|---|---:|
| max final-density abs diff (GPU vs CPU) | 3.929e-15 |
| mean final-density abs diff (GPU vs CPU) | 2.991e-16 |

GPU stats: `suqu_engine_cuda: gpu_ket_cases=0 cpu_ket_cases=0 gpu_density_cases=196 cpu_density_cases=0 lindblad_structured_cases=0 gpu_diagonalize=0 gpu_jacobi_eig=0 gpu_gate_fidelity=0 gpu_kernel_time_s=51.0603`

## Notes

- The GPU win comes from batching independent sweep points across SMs; a
  single case uses one SM and is ~20x slower than one CPU core at this size
  (latency-bound, d = 6).
- Extrapolating linearly to the full paper panel (41x41 coarse + 41 fine =
  1722 points): GPU ~491 s, CPU ~78.5 min.

Per-point data: `results.csv`.
