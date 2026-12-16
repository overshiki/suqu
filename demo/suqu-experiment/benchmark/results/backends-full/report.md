# Suqu backend performance report: CPU vs single GPU vs batch GPU

Generated: 2026-12-15T08:37:01+00:00  
Git commit: `459742bab633a47e82fab808b20abd02e323f544` (dirty)  
Mode: full  
Repeats per case: 3 (1 untimed warmup)  
Total run wall time: 817.8 s  
Overall accuracy gate: **PASS**

## Machine and GPU

| Property | Value |
|---|---|
| processor | `INTEL(R) XEON(R) GOLD 6530` |
| machine | `x86_64` |
| platform | `Linux-6.8.0-138-generic-x86_64-with-glibc2.35` |
| nproc | `128` |
| total_ram_gb | `540.6` |
| python | `3.13.12` |
| numpy | `2.2.6` |
| scipy | `1.17.1` |
| GPU name | `NVIDIA GeForce RTX 5090` |
| GPU driver_version | `615.71.09` |
| GPU compute_cap | `12.0` |
| GPU sm_count | `170` |
| GPU memory_total_mib | `32607` |
| GPU memory_used_mib_before | `20` |
| GPU memory_used_mib_after | `1053` |
| GPU utilization_gpu_before | `0` |
| GPU clocks_sm_before_mhz | `180` |
| GPU clocks_sm_after_mhz | `2947` |
| GPU temperature_gpu_after_c | `39` |
| Pinned threads | `OMP=1, OPENBLAS=1` |

## Binary provenance

| Binary | Path | SHA-256 (16) |
|---|---|---|
| suquc | `/home/le/lang/ocaml/suqu/_build/default/suqu/bin/suquc.exe` | `711c9cf2f5a3e084` |
| cpu_engine | `/home/le/lang/ocaml/suqu/_build_cuda/suqu_engine` | `67a11bd582f5f55e` |
| cuda_engine | `/home/le/lang/ocaml/suqu/_build_cuda/suqu_engine_cuda` | `dea8f084bab8f2da` |

## Main results

Warm times are medians over repeated `--serve` calls (one shared CUDA context). `kernel` is the engine-reported GPU solve time (`--stats`). Speedups compare each mode's median wall time against the 1-thread CPU wall time and against single-GPU (`--max-batch=1`) execution of the **same IR program**.

| Workload | Case | Levels | B | CPU wall | Single-GPU wall | Batch-GPU wall | Batch kernel | Speedup vs CPU | Speedup vs 1-GPU | Max \|Δ\| | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| rabi_scaling | levels=3, B=1 | 3 | 1 | 30.53 ms | 97.60 ms | 96.73 ms | 94.82 ms | 0.32x | 1.01x | 4.29e-16 | PASS |
| rabi_scaling | levels=3, B=8 | 3 | 8 | 214.17 ms | 776.03 ms | 110.26 ms | 95.54 ms | 1.94x | 7.04x | 4.60e-16 | PASS |
| rabi_scaling | levels=3, B=32 | 3 | 32 | 864.08 ms | 4.43 s | 192.19 ms | 146.28 ms | 4.50x | 23.07x | 5.85e-16 | PASS |
| rabi_scaling | levels=3, B=128 | 3 | 128 | 3.61 s | 23.76 s | 390.49 ms | 197.34 ms | 9.26x | 60.85x | 6.56e-16 | PASS |
| rabi_scaling | levels=3, B=512 | 3 | 512 | 14.03 s | n/a | 1.05 s | 219.01 ms | 13.31x | n/a | 6.25e-16 | PASS |
| rabi_levels | levels=8, B=32 | 8 | 32 | 3.67 s | 7.81 s | 370.00 ms | 260.44 ms | 9.91x | 21.11x | 7.36e-16 | PASS |
| rabi_levels | levels=16, B=32 | 16 | 32 | 13.35 s | 27.19 s | 1.09 s | 896.87 ms | 12.20x | 24.84x | 6.49e-16 | PASS |
| device_ensemble | D=4 devices x M=8 (B=32) | 3 | 32 | 878.59 ms | 3.09 s | 145.69 ms | 95.55 ms | 6.03x | 21.22x | 5.36e-16 | PASS |
| device_ensemble | D=8 devices x M=16 (B=128) | 3 | 128 | 3.38 s | 22.49 s | 283.47 ms | 96.14 ms | 11.94x | 79.35x | 7.32e-16 | PASS |
| device_ensemble | D=16 devices x M=32 (B=512) | 3 | 512 | 14.01 s | n/a | 1.23 s | 431.18 ms | 11.41x | n/a | 7.03e-16 | PASS |
| lindblad_t1 | Lindblad T1, B=16 | 3 | 16 | 3.60 s | 10.12 s | 1.22 s | 1.20 s | 2.94x | 8.29x | 5.55e-16 | PASS |
| lindblad_t1 | Lindblad T1, B=64 | 3 | 64 | 14.84 s | 78.32 s | 2.57 s | 2.49 s | 5.77x | 30.45x | 1.11e-15 | PASS |
| heterogeneous_lengths | T ratio 1x, 4x, 16x, 32x | 3 | 4 | 708.53 ms | 2.52 s | 1.52 s | 1.48 s | 0.47x | 1.65x | 1.21e-15 | PASS |
| eigensolver_grid | spectrum d=3, D=64 | 3 | 64 | 19.43 ms | 24.90 ms | 23.41 ms | 0.16 ms | 0.83x | 1.06x | 2.84e-14 | PASS |
| eigensolver_grid | spectrum d=8, D=64 | 8 | 64 | 44.18 ms | 49.15 ms | 44.94 ms | 0.29 ms | 0.98x | 1.09x | 2.42e-13 | PASS |
| eigensolver_grid | spectrum d=16, D=64 | 16 | 64 | 75.58 ms | 95.43 ms | 88.23 ms | 0.82 ms | 0.86x | 1.08x | 1.25e-12 | PASS |
| eigensolver_grid | spectrum d=32, D=64 | 32 | 64 | 208.92 ms | 287.67 ms | 240.31 ms | 6.51 ms | 0.87x | 1.20x | 8.07e-12 | PASS |

## Spread across repeats (median [p25, p75], 95% bootstrap CI)

| Case | Mode | n | Median wall | [p25, p75] | 95% CI | Per-case | Throughput | Peak child RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rabi_l3_b1 | CPU (Eigen, 1 thread) | 3 | 30.53 ms | [30.14 ms, 31.76 ms] | [30.14 ms, 31.76 ms] | 30.53 ms | 32.8/s | 424.3 MB |
| rabi_l3_b1 | Single GPU (batch=1) | 3 | 97.60 ms | [97.59 ms, 98.58 ms] | [97.59 ms, 98.58 ms] | 97.60 ms | 10.2/s | 424.3 MB |
| rabi_l3_b1 | Batch GPU | 3 | 96.73 ms | [96.61 ms, 97.43 ms] | [96.61 ms, 97.43 ms] | 96.73 ms | 10.3/s | 424.3 MB |
| rabi_l3_b8 | CPU (Eigen, 1 thread) | 3 | 214.17 ms | [214.06 ms, 214.94 ms] | [214.06 ms, 214.94 ms] | 26.77 ms | 37.4/s | 424.7 MB |
| rabi_l3_b8 | Single GPU (batch=1) | 3 | 776.03 ms | [775.82 ms, 777.12 ms] | [775.82 ms, 777.12 ms] | 97.00 ms | 10.3/s | 424.7 MB |
| rabi_l3_b8 | Batch GPU | 3 | 110.26 ms | [110.24 ms, 112.61 ms] | [110.24 ms, 112.61 ms] | 13.78 ms | 72.6/s | 424.7 MB |
| rabi_l3_b32 | CPU (Eigen, 1 thread) | 3 | 864.08 ms | [860.33 ms, 881.96 ms] | [860.33 ms, 881.96 ms] | 27.00 ms | 37.0/s | 428.9 MB |
| rabi_l3_b32 | Single GPU (batch=1) | 3 | 4.43 s | [4.22 s, 5.78 s] | [4.22 s, 5.78 s] | 138.57 ms | 7.2/s | 428.9 MB |
| rabi_l3_b32 | Batch GPU | 3 | 192.19 ms | [143.39 ms, 242.82 ms] | [143.39 ms, 242.82 ms] | 6.01 ms | 166.5/s | 428.9 MB |
| rabi_l3_b128 | CPU (Eigen, 1 thread) | 3 | 3.61 s | [3.46 s, 3.69 s] | [3.46 s, 3.69 s] | 28.24 ms | 35.4/s | 435.9 MB |
| rabi_l3_b128 | Single GPU (batch=1) | 1 (capped) | 23.76 s | [23.76 s, 23.76 s] | [23.76 s, 23.76 s] | 185.65 ms | 5.4/s | 435.9 MB |
| rabi_l3_b128 | Batch GPU | 3 | 390.49 ms | [385.61 ms, 391.36 ms] | [387.24 ms, 391.36 ms] | 3.05 ms | 327.8/s | 435.9 MB |
| rabi_l3_b512 | CPU (Eigen, 1 thread) | 1 (capped) | 14.03 s | [14.03 s, 14.03 s] | [14.03 s, 14.03 s] | 27.41 ms | 36.5/s | 491.8 MB |
| rabi_l3_b512 | Batch GPU | 3 | 1.05 s | [1.02 s, 1.07 s] | [1.02 s, 1.07 s] | 2.06 ms | 485.5/s | 491.8 MB |
| rabi_l8_b32 | CPU (Eigen, 1 thread) | 3 | 3.67 s | [3.60 s, 3.77 s] | [3.62 s, 3.77 s] | 114.64 ms | 8.7/s | 608.9 MB |
| rabi_l8_b32 | Single GPU (batch=1) | 2 (capped) | 7.81 s | [7.10 s, 8.52 s] | [7.34 s, 8.29 s] | 244.09 ms | 4.1/s | 608.9 MB |
| rabi_l8_b32 | Batch GPU | 3 | 370.00 ms | [332.41 ms, 589.07 ms] | [344.94 ms, 589.07 ms] | 11.56 ms | 86.5/s | 608.9 MB |
| rabi_l16_b32 | CPU (Eigen, 1 thread) | 1 (capped) | 13.35 s | [13.35 s, 13.35 s] | [13.35 s, 13.35 s] | 417.26 ms | 2.4/s | 608.9 MB |
| rabi_l16_b32 | Single GPU (batch=1) | 1 (capped) | 27.19 s | [27.19 s, 27.19 s] | [27.19 s, 27.19 s] | 849.66 ms | 1.2/s | 608.9 MB |
| rabi_l16_b32 | Batch GPU | 3 | 1.09 s | [1.09 s, 1.10 s] | [1.09 s, 1.10 s] | 34.20 ms | 29.2/s | 608.9 MB |
| ensemble_d4_m8 | CPU (Eigen, 1 thread) | 3 | 878.59 ms | [846.34 ms, 889.79 ms] | [846.34 ms, 889.79 ms] | 27.46 ms | 36.4/s | 608.9 MB |
| ensemble_d4_m8 | Single GPU (batch=1) | 3 | 3.09 s | [3.09 s, 3.10 s] | [3.09 s, 3.10 s] | 96.63 ms | 10.3/s | 608.9 MB |
| ensemble_d4_m8 | Batch GPU | 3 | 145.69 ms | [142.28 ms, 150.87 ms] | [142.28 ms, 150.87 ms] | 4.55 ms | 219.6/s | 608.9 MB |
| ensemble_d8_m16 | CPU (Eigen, 1 thread) | 3 | 3.38 s | [3.38 s, 3.49 s] | [3.38 s, 3.49 s] | 26.43 ms | 37.8/s | 608.9 MB |
| ensemble_d8_m16 | Single GPU (batch=1) | 1 (capped) | 22.49 s | [22.49 s, 22.49 s] | [22.49 s, 22.49 s] | 175.72 ms | 5.7/s | 608.9 MB |
| ensemble_d8_m16 | Batch GPU | 3 | 283.47 ms | [276.86 ms, 472.40 ms] | [276.86 ms, 472.40 ms] | 2.21 ms | 451.5/s | 608.9 MB |
| ensemble_d16_m32 | CPU (Eigen, 1 thread) | 1 (capped) | 14.01 s | [14.01 s, 14.01 s] | [14.01 s, 14.01 s] | 27.37 ms | 36.5/s | 608.9 MB |
| ensemble_d16_m32 | Batch GPU | 3 | 1.23 s | [1.22 s, 1.23 s] | [1.22 s, 1.23 s] | 2.40 ms | 417.0/s | 608.9 MB |
| lindblad_b16 | CPU (Eigen, 1 thread) | 3 | 3.60 s | [3.58 s, 3.62 s] | [3.58 s, 3.62 s] | 224.73 ms | 4.4/s | 613.0 MB |
| lindblad_b16 | Single GPU (batch=1) | 1 (capped) | 10.12 s | [10.12 s, 10.12 s] | [10.12 s, 10.12 s] | 632.71 ms | 1.6/s | 613.0 MB |
| lindblad_b16 | Batch GPU | 3 | 1.22 s | [1.22 s, 1.22 s] | [1.22 s, 1.22 s] | 76.34 ms | 13.1/s | 613.0 MB |
| lindblad_b64 | CPU (Eigen, 1 thread) | 1 (capped) | 14.84 s | [14.84 s, 14.84 s] | [14.84 s, 14.84 s] | 231.89 ms | 4.3/s | 613.0 MB |
| lindblad_b64 | Single GPU (batch=1) | 1 (capped) | 78.32 s | [78.32 s, 78.32 s] | [78.32 s, 78.32 s] | 1223.75 ms | 0.8/s | 613.0 MB |
| lindblad_b64 | Batch GPU | 3 | 2.57 s | [2.56 s, 2.58 s] | [2.56 s, 2.58 s] | 40.19 ms | 24.9/s | 613.0 MB |
| het_1x_4x_16x_32x | CPU (Eigen, 1 thread) | 3 | 708.53 ms | [707.51 ms, 760.65 ms] | [707.51 ms, 760.65 ms] | 177.13 ms | 5.6/s | 613.0 MB |
| het_1x_4x_16x_32x | Single GPU (batch=1) | 3 | 2.52 s | [2.52 s, 2.57 s] | [2.52 s, 2.57 s] | 629.55 ms | 1.6/s | 613.0 MB |
| het_1x_4x_16x_32x | Batch GPU | 3 | 1.52 s | [1.52 s, 1.53 s] | [1.52 s, 1.53 s] | 380.54 ms | 2.6/s | 613.0 MB |
| eig_l3_d64 | CPU (Eigen, 1 thread) | 3 | 19.43 ms | [16.98 ms, 21.21 ms] | [16.98 ms, 21.21 ms] | 0.30 ms | 3293.9/s | 613.0 MB |
| eig_l3_d64 | Single GPU (batch=1) | 3 | 24.90 ms | [21.04 ms, 93.80 ms] | [21.04 ms, 93.80 ms] | 0.39 ms | 2570.7/s | 613.0 MB |
| eig_l3_d64 | Batch GPU | 3 | 23.41 ms | [22.19 ms, 30.78 ms] | [22.19 ms, 30.78 ms] | 0.37 ms | 2733.7/s | 613.0 MB |
| eig_l8_d64 | CPU (Eigen, 1 thread) | 3 | 44.18 ms | [42.79 ms, 45.80 ms] | [42.79 ms, 45.80 ms] | 0.69 ms | 1448.7/s | 613.0 MB |
| eig_l8_d64 | Single GPU (batch=1) | 3 | 49.15 ms | [44.80 ms, 49.95 ms] | [44.80 ms, 49.95 ms] | 0.77 ms | 1302.2/s | 613.0 MB |
| eig_l8_d64 | Batch GPU | 3 | 44.94 ms | [43.96 ms, 50.07 ms] | [43.96 ms, 50.07 ms] | 0.70 ms | 1424.2/s | 613.0 MB |
| eig_l16_d64 | CPU (Eigen, 1 thread) | 3 | 75.58 ms | [74.79 ms, 78.64 ms] | [74.79 ms, 78.64 ms] | 1.18 ms | 846.8/s | 613.0 MB |
| eig_l16_d64 | Single GPU (batch=1) | 3 | 95.43 ms | [95.32 ms, 97.74 ms] | [95.32 ms, 97.74 ms] | 1.49 ms | 670.7/s | 613.0 MB |
| eig_l16_d64 | Batch GPU | 3 | 88.23 ms | [87.91 ms, 89.79 ms] | [87.91 ms, 89.79 ms] | 1.38 ms | 725.3/s | 613.0 MB |
| eig_l32_d64 | CPU (Eigen, 1 thread) | 3 | 208.92 ms | [208.29 ms, 369.12 ms] | [208.29 ms, 369.12 ms] | 3.26 ms | 306.3/s | 613.0 MB |
| eig_l32_d64 | Single GPU (batch=1) | 3 | 287.67 ms | [277.74 ms, 312.17 ms] | [277.74 ms, 312.17 ms] | 4.49 ms | 222.5/s | 613.0 MB |
| eig_l32_d64 | Batch GPU | 3 | 240.31 ms | [239.19 ms, 345.63 ms] | [239.19 ms, 310.52 ms] | 3.75 ms | 266.3/s | 613.0 MB |
Single-GPU (`--max-batch=1`) skipped for large batches (per-case cost is flat):

- `rabi_l3_b512`: B=512 > --single-gpu-max-cases 128
- `ensemble_d16_m32`: B=512 > --single-gpu-max-cases 128

## Cold vs. warm GPU startup

| Case | Single-GPU cold | Single-GPU warm | Batch-GPU cold | Batch-GPU warm |
|---|---:|---:|---:|---:|
| rabi_l3_b1 | 484.50 ms | 97.60 ms | 483.84 ms | 96.73 ms |
| rabi_l3_b8 | 1.16 s | 776.03 ms | 479.94 ms | 110.26 ms |
| rabi_l3_b32 | 3.81 s | 4.43 s | 516.19 ms | 192.19 ms |
| rabi_l3_b128 | 20.70 s | 23.76 s | 755.27 ms | 390.49 ms |
| rabi_l3_b512 | n/a | n/a | 1.31 s | 1.05 s |
| rabi_l8_b32 | 8.10 s | 7.81 s | 680.77 ms | 370.00 ms |
| rabi_l16_b32 | 14.81 s | 27.19 s | 960.32 ms | 1.09 s |
| ensemble_d4_m8 | 5.57 s | 3.09 s | 697.76 ms | 145.69 ms |
| ensemble_d8_m16 | 23.60 s | 22.49 s | 668.53 ms | 283.47 ms |
| ensemble_d16_m32 | n/a | n/a | 1.33 s | 1.23 s |
| lindblad_b16 | 10.06 s | 10.12 s | 1.60 s | 1.22 s |
| lindblad_b64 | 53.50 s | 78.32 s | 1.72 s | 2.57 s |
| het_1x_4x_16x_32x | 5.65 s | 2.52 s | 3.54 s | 1.52 s |
| eig_l3_d64 | 466.95 ms | 24.90 ms | 436.33 ms | 23.41 ms |
| eig_l8_d64 | 475.46 ms | 49.15 ms | 508.66 ms | 44.94 ms |
| eig_l16_d64 | 497.68 ms | 95.43 ms | 513.23 ms | 88.23 ms |
| eig_l32_d64 | 684.82 ms | 287.67 ms | 639.24 ms | 240.31 ms |

## Compiler and CSE statistics

| Case | Branches | Chunks | IR ops | `build_operator` | `evolve` | IR size | Compile time |
|---|---:|---:|---:|---:|---:|---:|---:|
| rabi_l3_b1 | 1 | 1 | 29 | 5 | 1 | 0.01 MB | 5.14 ms |
| rabi_l3_b8 | 8 | 1 | 57 | 5 | 8 | 0.07 MB | 12.11 ms |
| rabi_l3_b32 | 32 | 1 | 153 | 5 | 32 | 0.27 MB | 28.54 ms |
| rabi_l3_b128 | 128 | 1 | 537 | 5 | 128 | 1.06 MB | 96.90 ms |
| rabi_l3_b512 | 512 | 1 | 2073 | 5 | 512 | 4.25 MB | 404.68 ms |
| rabi_l8_b32 | 32 | 1 | 153 | 5 | 32 | 0.27 MB | 28.85 ms |
| rabi_l16_b32 | 32 | 1 | 153 | 5 | 32 | 0.27 MB | 28.75 ms |
| ensemble_d4_m8 | 32 | 1 | 210 | 5 | 32 | 0.27 MB | 31.03 ms |
| ensemble_d8_m16 | 128 | 1 | 670 | 5 | 128 | 1.07 MB | 96.55 ms |
| ensemble_d16_m32 | 512 | 1 | 2358 | 5 | 512 | 4.28 MB | 373.92 ms |
| het_1x_4x_16x_32x | 4 | 1 | 41 | 5 | 4 | 0.20 MB | 23.46 ms |
| eig_l3_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 23.52 ms |
| eig_l8_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 22.02 ms |
| eig_l16_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 22.46 ms |
| eig_l32_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 24.14 ms |

## Figures

### Throughput vs batch

![Throughput vs batch](figures/throughput_vs_batch.png)

### Speedup vs batch

![Speedup vs batch](figures/speedup_vs_batch.png)

### Time breakdown

![Time breakdown](figures/time_breakdown.png)

### Cse and ir size

![Cse and ir size](figures/cse_and_ir_size.png)

### Heterogeneous lengths

![Heterogeneous lengths](figures/heterogeneous_lengths.png)

### Accuracy

![Accuracy](figures/accuracy.png)

## Accuracy gate

| Case | Mode | Max abs error | Rel L2 error | Abs tolerance | Pass |
|---|---|---:|---:|---:|---|
| rabi_l3_b1 | Single GPU (batch=1) | 4.29e-16 | 2.86e-16 | 1.0e-09 | PASS |
| rabi_l3_b1 | Batch GPU | 4.29e-16 | 2.86e-16 | 1.0e-09 | PASS |
| rabi_l3_b8 | Single GPU (batch=1) | 4.09e-16 | 2.20e-16 | 1.0e-09 | PASS |
| rabi_l3_b8 | Batch GPU | 4.60e-16 | 1.99e-16 | 1.0e-09 | PASS |
| rabi_l3_b32 | Single GPU (batch=1) | 5.07e-16 | 1.95e-16 | 1.0e-09 | PASS |
| rabi_l3_b32 | Batch GPU | 5.85e-16 | 2.16e-16 | 1.0e-09 | PASS |
| rabi_l3_b128 | Single GPU (batch=1) | 5.79e-16 | 2.09e-16 | 1.0e-09 | PASS |
| rabi_l3_b128 | Batch GPU | 6.56e-16 | 2.14e-16 | 1.0e-09 | PASS |
| rabi_l3_b512 | Single GPU (batch=1) | n/a | n/a | 1.0e-09 | FAIL |
| rabi_l3_b512 | Batch GPU | 6.25e-16 | 2.10e-16 | 1.0e-09 | PASS |
| rabi_l8_b32 | Single GPU (batch=1) | 7.36e-16 | 2.55e-16 | 1.0e-09 | PASS |
| rabi_l8_b32 | Batch GPU | 6.85e-16 | 2.47e-16 | 1.0e-09 | PASS |
| rabi_l16_b32 | Single GPU (batch=1) | 6.29e-16 | 2.28e-16 | 1.0e-09 | PASS |
| rabi_l16_b32 | Batch GPU | 6.49e-16 | 2.37e-16 | 1.0e-09 | PASS |
| ensemble_d4_m8 | Single GPU (batch=1) | 5.22e-16 | 2.20e-16 | 1.0e-09 | PASS |
| ensemble_d4_m8 | Batch GPU | 5.36e-16 | 2.22e-16 | 1.0e-09 | PASS |
| ensemble_d8_m16 | Single GPU (batch=1) | 5.05e-16 | 2.10e-16 | 1.0e-09 | PASS |
| ensemble_d8_m16 | Batch GPU | 7.32e-16 | 2.12e-16 | 1.0e-09 | PASS |
| ensemble_d16_m32 | Single GPU (batch=1) | n/a | n/a | 1.0e-09 | FAIL |
| ensemble_d16_m32 | Batch GPU | 7.03e-16 | 2.20e-16 | 1.0e-09 | PASS |
| lindblad_b16 | Single GPU (batch=1) | 5.55e-16 | 2.48e-19 | 1.0e-09 | PASS |
| lindblad_b16 | Batch GPU | 5.55e-16 | 2.48e-19 | 1.0e-09 | PASS |
| lindblad_b64 | Single GPU (batch=1) | 1.11e-15 | 3.47e-19 | 1.0e-09 | PASS |
| lindblad_b64 | Batch GPU | 1.11e-15 | 3.47e-19 | 1.0e-09 | PASS |
| het_1x_4x_16x_32x | Single GPU (batch=1) | 1.21e-15 | 5.32e-16 | 1.0e-09 | PASS |
| het_1x_4x_16x_32x | Batch GPU | 1.21e-15 | 5.32e-16 | 1.0e-09 | PASS |
| eig_l3_d64 | Single GPU (batch=1) | 0.00e+00 | 0.00e+00 | 1.0e-09 | PASS |
| eig_l3_d64 | Batch GPU | 2.84e-14 | 2.80e-17 | 1.0e-09 | PASS |
| eig_l8_d64 | Single GPU (batch=1) | 0.00e+00 | 0.00e+00 | 1.0e-09 | PASS |
| eig_l8_d64 | Batch GPU | 2.42e-13 | 2.34e-16 | 1.0e-09 | PASS |
| eig_l16_d64 | Single GPU (batch=1) | 0.00e+00 | 0.00e+00 | 1.0e-09 | PASS |
| eig_l16_d64 | Batch GPU | 1.25e-12 | 5.59e-16 | 1.0e-09 | PASS |
| eig_l32_d64 | Single GPU (batch=1) | 0.00e+00 | 0.00e+00 | 1.0e-09 | PASS |
| eig_l32_d64 | Batch GPU | 8.07e-12 | 1.73e-15 | 1.0e-09 | PASS |

## Methodology and reproduction

- Every mode executes the **same compiled IR v1 program** per case; `suquc` compile time is measured once per case and reported separately.
- `single_gpu` uses `--max-batch=1` on `suqu_engine_cuda` to execute one trajectory/eigensolve per GPU batch; `batch_gpu` uses the default persistent SM work queue and batched cyclic-Jacobi ground-state solver.
- BLAS/OpenMP threads are pinned to 1, modes are interleaved round-robin across repeats, and the first call per mode is an untimed warmup.
- Single-GPU (`--max-batch=1`) repeats are skipped above `B = 128` (sequential GPU execution has flat per-case cost and takes minutes per repeat at B = 512), and any mode whose single call exceeds `8 s` drops to 1 timed repeat (marked `capped`).
- Eigenvector global phases are not compared directly; spectral checks compare eigenvalues and `f01`/`anharmonicity` metrics.
- Re-render this report offline with:

  ```sh
  python3 scripts/benchmark_report.py results.json --out <report_dir>
  ```
- Original run command:

  ```sh
  python3 scripts/benchmark_backends.py run --gpu 5 --out /tmp/suqu_bench_full
  ```
