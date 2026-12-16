# Suqu backend performance report: CPU vs single GPU vs batch GPU

Generated: 2026-12-15T08:38:28+00:00  
Git commit: `459742bab633a47e82fab808b20abd02e323f544` (dirty)  
Mode: full  
Repeats per case: 5 (1 untimed warmup)  
Total run wall time: 888.4 s  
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
| GPU memory_used_mib_before | `1536` |
| GPU memory_used_mib_after | `20` |
| GPU utilization_gpu_before | `100` |
| GPU clocks_sm_before_mhz | `2947` |
| GPU clocks_sm_after_mhz | `2947` |
| GPU temperature_gpu_after_c | `38` |
| GPU load warning | `GPU utilization was 100% before the run; timings may be contended` |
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
| rabi_scaling | levels=3, B=1 | 3 | 1 | 30.95 ms | 98.52 ms | 99.04 ms | 95.28 ms | 0.31x | 0.99x | 4.29e-16 | PASS |
| rabi_scaling | levels=3, B=8 | 3 | 8 | 214.62 ms | 1.60 s | 212.32 ms | 198.22 ms | 1.01x | 7.53x | 4.60e-16 | PASS |
| rabi_scaling | levels=3, B=32 | 3 | 32 | 881.00 ms | 6.39 s | 244.86 ms | 196.06 ms | 3.60x | 26.10x | 5.85e-16 | PASS |
| rabi_scaling | levels=3, B=128 | 3 | 128 | 3.39 s | 12.85 s | 291.73 ms | 97.16 ms | 11.61x | 44.06x | 6.56e-16 | PASS |
| rabi_scaling | levels=3, B=512 | 3 | 512 | 14.13 s | n/a | 1.22 s | 442.91 ms | 11.59x | n/a | 6.25e-16 | PASS |
| rabi_levels | levels=8, B=32 | 8 | 32 | 3.65 s | 14.79 s | 588.12 ms | 479.91 ms | 6.20x | 25.16x | 7.36e-16 | PASS |
| rabi_levels | levels=16, B=32 | 16 | 32 | 13.60 s | 22.92 s | 1.06 s | 854.41 ms | 12.84x | 21.63x | 6.49e-16 | PASS |
| device_ensemble | D=4 devices x M=8 (B=32) | 3 | 32 | 899.72 ms | 6.39 s | 244.60 ms | 196.78 ms | 3.68x | 26.13x | 5.36e-16 | PASS |
| device_ensemble | D=8 devices x M=16 (B=128) | 3 | 128 | 3.55 s | 13.11 s | 383.54 ms | 208.73 ms | 9.27x | 34.17x | 7.32e-16 | PASS |
| device_ensemble | D=16 devices x M=32 (B=512) | 3 | 512 | 13.85 s | n/a | 1.12 s | 218.82 ms | 12.40x | n/a | 7.03e-16 | PASS |
| lindblad_t1 | Lindblad T1, B=16 | 3 | 16 | 3.74 s | 20.16 s | 2.49 s | 2.47 s | 1.50x | 8.09x | 5.55e-16 | PASS |
| lindblad_t1 | Lindblad T1, B=64 | 3 | 64 | 14.83 s | 38.67 s | 1.29 s | 1.20 s | 11.52x | 30.05x | 1.11e-15 | PASS |
| heterogeneous_lengths | T ratio 1x, 4x, 16x, 32x | 3 | 4 | 762.58 ms | 2.57 s | 1.56 s | 1.52 s | 0.49x | 1.65x | 1.21e-15 | PASS |
| eigensolver_grid | spectrum d=3, D=64 | 3 | 64 | 17.56 ms | 21.41 ms | 20.03 ms | 0.09 ms | 0.88x | 1.07x | 2.84e-14 | PASS |
| eigensolver_grid | spectrum d=8, D=64 | 8 | 64 | 35.03 ms | 43.30 ms | 41.38 ms | 0.24 ms | 0.85x | 1.05x | 2.42e-13 | PASS |
| eigensolver_grid | spectrum d=16, D=64 | 16 | 64 | 75.16 ms | 96.07 ms | 87.97 ms | 0.73 ms | 0.85x | 1.09x | 1.25e-12 | PASS |
| eigensolver_grid | spectrum d=32, D=64 | 32 | 64 | 236.16 ms | 299.04 ms | 271.72 ms | 4.44 ms | 0.87x | 1.10x | 8.07e-12 | PASS |

## Spread across repeats (median [p25, p75], 95% bootstrap CI)

| Case | Mode | n | Median wall | [p25, p75] | 95% CI | Per-case | Throughput | Peak child RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rabi_l3_b1 | CPU (Eigen, 1 thread) | 5 | 30.95 ms | [30.60 ms, 31.35 ms] | [30.66 ms, 31.34 ms] | 30.95 ms | 32.3/s | 424.3 MB |
| rabi_l3_b1 | Single GPU (batch=1) | 5 | 98.52 ms | [97.98 ms, 148.62 ms] | [98.09 ms, 158.44 ms] | 98.52 ms | 10.2/s | 424.3 MB |
| rabi_l3_b1 | Batch GPU | 5 | 99.04 ms | [98.04 ms, 189.12 ms] | [98.21 ms, 175.24 ms] | 99.04 ms | 10.1/s | 424.3 MB |
| rabi_l3_b8 | CPU (Eigen, 1 thread) | 5 | 214.62 ms | [214.47 ms, 219.93 ms] | [214.50 ms, 220.79 ms] | 26.83 ms | 37.3/s | 424.7 MB |
| rabi_l3_b8 | Single GPU (batch=1) | 5 | 1.60 s | [869.84 ms, 1.60 s] | [1.01 s, 1.60 s] | 199.83 ms | 5.0/s | 424.7 MB |
| rabi_l3_b8 | Batch GPU | 5 | 212.32 ms | [192.65 ms, 213.17 ms] | [188.94 ms, 213.00 ms] | 26.54 ms | 37.7/s | 424.7 MB |
| rabi_l3_b32 | CPU (Eigen, 1 thread) | 5 | 881.00 ms | [862.35 ms, 907.28 ms] | [866.08 ms, 907.44 ms] | 27.53 ms | 36.3/s | 428.9 MB |
| rabi_l3_b32 | Single GPU (batch=1) | 5 | 6.39 s | [5.42 s, 6.39 s] | [5.23 s, 6.39 s] | 199.68 ms | 5.0/s | 428.9 MB |
| rabi_l3_b32 | Batch GPU | 5 | 244.86 ms | [243.58 ms, 246.75 ms] | [243.73 ms, 246.50 ms] | 7.65 ms | 130.7/s | 428.9 MB |
| rabi_l3_b128 | CPU (Eigen, 1 thread) | 5 | 3.39 s | [3.38 s, 3.62 s] | [3.38 s, 3.58 s] | 26.45 ms | 37.8/s | 437.8 MB |
| rabi_l3_b128 | Single GPU (batch=1) | 1 (capped) | 12.85 s | [12.85 s, 12.85 s] | [12.85 s, 12.85 s] | 100.42 ms | 10.0/s | 437.8 MB |
| rabi_l3_b128 | Batch GPU | 5 | 291.73 ms | [286.63 ms, 308.96 ms] | [287.65 ms, 305.51 ms] | 2.28 ms | 438.8/s | 437.8 MB |
| rabi_l3_b512 | CPU (Eigen, 1 thread) | 1 (capped) | 14.13 s | [14.13 s, 14.13 s] | [14.13 s, 14.13 s] | 27.60 ms | 36.2/s | 487.6 MB |
| rabi_l3_b512 | Batch GPU | 5 | 1.22 s | [1.17 s, 1.24 s] | [1.16 s, 1.24 s] | 2.38 ms | 419.8/s | 487.6 MB |
| rabi_l8_b32 | CPU (Eigen, 1 thread) | 5 | 3.65 s | [3.60 s, 3.76 s] | [3.60 s, 3.76 s] | 113.99 ms | 8.8/s | 604.2 MB |
| rabi_l8_b32 | Single GPU (batch=1) | 1 (capped) | 14.79 s | [14.79 s, 14.79 s] | [14.79 s, 14.79 s] | 462.33 ms | 2.2/s | 604.2 MB |
| rabi_l8_b32 | Batch GPU | 5 | 588.12 ms | [585.90 ms, 623.95 ms] | [586.34 ms, 625.62 ms] | 18.38 ms | 54.4/s | 604.2 MB |
| rabi_l16_b32 | CPU (Eigen, 1 thread) | 1 (capped) | 13.60 s | [13.60 s, 13.60 s] | [13.60 s, 13.60 s] | 425.03 ms | 2.4/s | 604.2 MB |
| rabi_l16_b32 | Single GPU (batch=1) | 1 (capped) | 22.92 s | [22.92 s, 22.92 s] | [22.92 s, 22.92 s] | 716.25 ms | 1.4/s | 604.2 MB |
| rabi_l16_b32 | Batch GPU | 5 | 1.06 s | [1.05 s, 1.12 s] | [1.05 s, 1.12 s] | 33.11 ms | 30.2/s | 604.2 MB |
| ensemble_d4_m8 | CPU (Eigen, 1 thread) | 5 | 899.72 ms | [848.72 ms, 915.20 ms] | [858.92 ms, 911.06 ms] | 28.12 ms | 35.6/s | 604.2 MB |
| ensemble_d4_m8 | Single GPU (batch=1) | 5 | 6.39 s | [5.27 s, 6.40 s] | [5.05 s, 6.40 s] | 199.75 ms | 5.0/s | 604.2 MB |
| ensemble_d4_m8 | Batch GPU | 5 | 244.60 ms | [141.38 ms, 252.37 ms] | [162.19 ms, 250.36 ms] | 7.64 ms | 130.8/s | 604.2 MB |
| ensemble_d8_m16 | CPU (Eigen, 1 thread) | 5 | 3.55 s | [3.42 s, 3.63 s] | [3.44 s, 3.60 s] | 27.77 ms | 36.0/s | 604.2 MB |
| ensemble_d8_m16 | Single GPU (batch=1) | 1 (capped) | 13.11 s | [13.11 s, 13.11 s] | [13.11 s, 13.11 s] | 102.39 ms | 9.8/s | 604.2 MB |
| ensemble_d8_m16 | Batch GPU | 5 | 383.54 ms | [294.67 ms, 388.36 ms] | [307.28 ms, 387.82 ms] | 3.00 ms | 333.7/s | 604.2 MB |
| ensemble_d16_m32 | CPU (Eigen, 1 thread) | 1 (capped) | 13.85 s | [13.85 s, 13.85 s] | [13.85 s, 13.85 s] | 27.05 ms | 37.0/s | 604.2 MB |
| ensemble_d16_m32 | Batch GPU | 5 | 1.12 s | [1.06 s, 1.14 s] | [1.05 s, 1.14 s] | 2.18 ms | 458.4/s | 604.2 MB |
| lindblad_b16 | CPU (Eigen, 1 thread) | 5 | 3.74 s | [3.62 s, 3.98 s] | [3.65 s, 3.94 s] | 233.47 ms | 4.3/s | 623.6 MB |
| lindblad_b16 | Single GPU (batch=1) | 1 (capped) | 20.16 s | [20.16 s, 20.16 s] | [20.16 s, 20.16 s] | 1260.09 ms | 0.8/s | 623.6 MB |
| lindblad_b16 | Batch GPU | 5 | 2.49 s | [2.30 s, 2.51 s] | [2.26 s, 2.51 s] | 155.71 ms | 6.4/s | 623.6 MB |
| lindblad_b64 | CPU (Eigen, 1 thread) | 1 (capped) | 14.83 s | [14.83 s, 14.83 s] | [14.83 s, 14.83 s] | 231.70 ms | 4.3/s | 623.6 MB |
| lindblad_b64 | Single GPU (batch=1) | 1 (capped) | 38.67 s | [38.67 s, 38.67 s] | [38.67 s, 38.67 s] | 604.16 ms | 1.7/s | 623.6 MB |
| lindblad_b64 | Batch GPU | 5 | 1.29 s | [1.29 s, 1.29 s] | [1.29 s, 1.29 s] | 20.11 ms | 49.7/s | 623.6 MB |
| het_1x_4x_16x_32x | CPU (Eigen, 1 thread) | 5 | 762.58 ms | [707.34 ms, 789.13 ms] | [718.39 ms, 783.73 ms] | 190.65 ms | 5.2/s | 623.6 MB |
| het_1x_4x_16x_32x | Single GPU (batch=1) | 5 | 2.57 s | [2.52 s, 3.34 s] | [2.54 s, 3.40 s] | 641.71 ms | 1.6/s | 623.6 MB |
| het_1x_4x_16x_32x | Batch GPU | 5 | 1.56 s | [1.52 s, 1.60 s] | [1.53 s, 1.60 s] | 389.61 ms | 2.6/s | 623.6 MB |
| eig_l3_d64 | CPU (Eigen, 1 thread) | 5 | 17.56 ms | [17.37 ms, 19.72 ms] | [17.35 ms, 19.42 ms] | 0.27 ms | 3644.4/s | 623.6 MB |
| eig_l3_d64 | Single GPU (batch=1) | 5 | 21.41 ms | [19.38 ms, 22.89 ms] | [19.78 ms, 22.71 ms] | 0.33 ms | 2989.8/s | 623.6 MB |
| eig_l3_d64 | Batch GPU | 5 | 20.03 ms | [19.60 ms, 21.01 ms] | [19.68 ms, 20.98 ms] | 0.31 ms | 3194.4/s | 623.6 MB |
| eig_l8_d64 | CPU (Eigen, 1 thread) | 5 | 35.03 ms | [34.31 ms, 35.26 ms] | [34.34 ms, 35.23 ms] | 0.55 ms | 1827.0/s | 623.6 MB |
| eig_l8_d64 | Single GPU (batch=1) | 5 | 43.30 ms | [42.23 ms, 44.27 ms] | [42.34 ms, 44.30 ms] | 0.68 ms | 1477.9/s | 623.6 MB |
| eig_l8_d64 | Batch GPU | 5 | 41.38 ms | [40.77 ms, 42.10 ms] | [40.89 ms, 42.23 ms] | 0.65 ms | 1546.5/s | 623.6 MB |
| eig_l16_d64 | CPU (Eigen, 1 thread) | 5 | 75.16 ms | [74.69 ms, 76.49 ms] | [74.78 ms, 76.31 ms] | 1.17 ms | 851.5/s | 623.6 MB |
| eig_l16_d64 | Single GPU (batch=1) | 5 | 96.07 ms | [95.15 ms, 97.43 ms] | [95.32 ms, 97.29 ms] | 1.50 ms | 666.2/s | 623.6 MB |
| eig_l16_d64 | Batch GPU | 5 | 87.97 ms | [87.40 ms, 111.98 ms] | [87.51 ms, 115.37 ms] | 1.37 ms | 727.5/s | 623.6 MB |
| eig_l32_d64 | CPU (Eigen, 1 thread) | 5 | 236.16 ms | [210.81 ms, 257.14 ms] | [215.66 ms, 254.19 ms] | 3.69 ms | 271.0/s | 623.6 MB |
| eig_l32_d64 | Single GPU (batch=1) | 5 | 299.04 ms | [282.17 ms, 329.33 ms] | [284.32 ms, 323.27 ms] | 4.67 ms | 214.0/s | 623.6 MB |
| eig_l32_d64 | Batch GPU | 5 | 271.72 ms | [237.35 ms, 310.55 ms] | [243.89 ms, 306.57 ms] | 4.25 ms | 235.5/s | 623.6 MB |
Single-GPU (`--max-batch=1`) skipped for large batches (per-case cost is flat):

- `rabi_l3_b512`: B=512 > --single-gpu-max-cases 128
- `ensemble_d16_m32`: B=512 > --single-gpu-max-cases 128

## Cold vs. warm GPU startup

| Case | Single-GPU cold | Single-GPU warm | Batch-GPU cold | Batch-GPU warm |
|---|---:|---:|---:|---:|
| rabi_l3_b1 | 521.51 ms | 98.52 ms | 636.06 ms | 99.04 ms |
| rabi_l3_b8 | 2.03 s | 1.60 s | 655.72 ms | 212.32 ms |
| rabi_l3_b32 | 6.44 s | 6.39 s | 527.42 ms | 244.86 ms |
| rabi_l3_b128 | 13.35 s | 12.85 s | 752.88 ms | 291.73 ms |
| rabi_l3_b512 | n/a | n/a | 1.35 s | 1.22 s |
| rabi_l8_b32 | 7.64 s | 14.79 s | 692.10 ms | 588.12 ms |
| rabi_l16_b32 | 24.38 s | 22.92 s | 1.46 s | 1.06 s |
| ensemble_d4_m8 | 6.85 s | 6.39 s | 672.18 ms | 244.60 ms |
| ensemble_d8_m16 | 13.21 s | 13.11 s | 653.95 ms | 383.54 ms |
| ensemble_d16_m32 | n/a | n/a | 1.36 s | 1.12 s |
| lindblad_b16 | 20.50 s | 20.16 s | 2.92 s | 2.49 s |
| lindblad_b64 | 75.70 s | 38.67 s | 3.06 s | 1.29 s |
| het_1x_4x_16x_32x | 2.92 s | 2.57 s | 1.90 s | 1.56 s |
| eig_l3_d64 | 526.80 ms | 21.41 ms | 540.88 ms | 20.03 ms |
| eig_l8_d64 | 463.71 ms | 43.30 ms | 478.53 ms | 41.38 ms |
| eig_l16_d64 | 687.28 ms | 96.07 ms | 716.99 ms | 87.97 ms |
| eig_l32_d64 | 676.70 ms | 299.04 ms | 649.49 ms | 271.72 ms |

## Compiler and CSE statistics

| Case | Branches | Chunks | IR ops | `build_operator` | `evolve` | IR size | Compile time |
|---|---:|---:|---:|---:|---:|---:|---:|
| rabi_l3_b1 | 1 | 1 | 29 | 5 | 1 | 0.01 MB | 3.66 ms |
| rabi_l3_b8 | 8 | 1 | 57 | 5 | 8 | 0.07 MB | 10.80 ms |
| rabi_l3_b32 | 32 | 1 | 153 | 5 | 32 | 0.27 MB | 31.10 ms |
| rabi_l3_b128 | 128 | 1 | 537 | 5 | 128 | 1.06 MB | 94.07 ms |
| rabi_l3_b512 | 512 | 1 | 2073 | 5 | 512 | 4.25 MB | 380.86 ms |
| rabi_l8_b32 | 32 | 1 | 153 | 5 | 32 | 0.27 MB | 28.34 ms |
| rabi_l16_b32 | 32 | 1 | 153 | 5 | 32 | 0.27 MB | 29.05 ms |
| ensemble_d4_m8 | 32 | 1 | 210 | 5 | 32 | 0.27 MB | 33.52 ms |
| ensemble_d8_m16 | 128 | 1 | 670 | 5 | 128 | 1.07 MB | 97.79 ms |
| ensemble_d16_m32 | 512 | 1 | 2358 | 5 | 512 | 4.28 MB | 412.58 ms |
| het_1x_4x_16x_32x | 4 | 1 | 41 | 5 | 4 | 0.20 MB | 23.49 ms |
| eig_l3_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 24.02 ms |
| eig_l8_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 25.75 ms |
| eig_l16_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 23.27 ms |
| eig_l32_d64 | 64 | 1 | 1732 | 3 | 0 | 0.16 MB | 22.46 ms |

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
  python3 scripts/benchmark_backends.py run --gpu 5 --repeat 5
  ```
