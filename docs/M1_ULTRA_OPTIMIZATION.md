# Apple M1 Ultra CPU and GPU Optimization Report

Measured on `koubou1.local` (Apple M1 Ultra: 20-core CPU — 16 Performance + 4 Efficiency cores, 64-core GPU, 128 GiB unified memory) with Mojo 1.2.0 / MAX 26.7.0, NumPy 2.5.1, SciPy 1.18.0, and pySTEPS 1.21.2.

Workload: synthetic `rain_cells_v1` (generation seed 2468), forecast seed `20260817`, 96 ensemble members, 14 forecast leads, float32 motion, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`. All timings measure complete synchronous forecasts (fitting, allocation, RNG, all 14 leads, GPU transfers, readback, float64 conversion, and NumPy boundary).

Raw JSON receipts are retained in [`benchmarks/m1-ultra-optimization/`](../benchmarks/m1-ultra-optimization/).

## Complete Forecast Latency (Interleaved 6-Repeat Warm Medians)

| Backend | Grid | Workers | Original Baseline | Previous Opt (`cf2dd2b`) | New Optimized | Speedup vs Prev Opt | Speedup vs Original | Stretch Target |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU (PocketFFT) | 192 × 192 | 16 | 0.628 s | 0.6574 s | **0.2215 s** | **2.97×** | **2.84×** | < 0.400 s |
| CPU (PocketFFT) | 192 × 192 | 20 | — | 0.9357 s | **0.2119 s** | **4.42×** | — | < 0.400 s |
| CPU (PocketFFT) | 512 × 512 | 16 | — | 4.7989 s | **1.7793 s** | **2.70×** | — | Substantial |
| CPU (PocketFFT) | 512 × 512 | 20 | — | — | **1.7433 s** | — | — | Substantial |
| GPU (Metal) | 192 × 192 | 16 | 0.731 s | 0.4493 s | **0.1966 s** | **2.29×** | **3.72×** | < 0.250 s |
| GPU (Metal) | 512 × 512 | 16 | 10.640 s | 5.2442 s | **1.1213 s**\* | **4.68×** | **9.49×** | < 3.000 s |

\*In standalone warm calls (without alternating baseline 9 GiB Metal alloc/free between runs), 512 × 512 GPU achieves **0.9716 s** in `validate_regional.py --full` and **1.020 s** even with synchronized stage profiling enabled.

### Interleaved Paired Samples (6 Warm Repeats, AB/BA)

- **GPU 192 × 192**: baseline `[0.4491, 0.4595, 0.4498, 0.4482, 0.4451, 0.4494]` vs candidate `[0.1987, 0.1946, 0.1979, 0.1904, 0.1979, 0.1953]`
- **GPU 512 × 512**: baseline `[5.2303, 5.2127, 5.2581, 5.2635, 5.2668, 5.2249]` vs candidate `[1.1331, 1.1102, 1.1220, 1.1008, 1.1404, 1.1205]`
- **CPU 192 × 192 (16w)**: baseline `[0.6775, 0.6715, 0.6546, 0.6602, 0.6406, 0.6316]` vs candidate `[0.2245, 0.2321, 0.2185, 0.2251, 0.2122, 0.2113]`
- **CPU 512 × 512 (16w)**: baseline `[4.8122, 4.8429, 4.7185, 4.6994, 4.8227, 4.7856]` vs candidate `[1.7691, 1.7829, 1.8283, 1.7758, 1.7330, 1.8053]`

## Correctness & Qualification

- **All 98 tests pass** on `koubou1.local` (`MOJOSTEPS_TEST_GPU=1 .venv/bin/python -m pytest -q`), including new regression tests for CPU dynamic worker-scaling invariance (`1, 2, 4, 8, 20` workers) and GPU paired/unpaired member consistency plus persistent-workspace geometry switching (`192 → 64 → 192`).
- **All 18/18 regional pySTEPS 1.21.2 validation checks pass** (`scripts/validate_regional.py --full --workers 16`) across all 5 grid sizes (`64, 128, 192, 256, 512`), 18-lead, 97-member, and full `96 × 14` forecasts at 192 and 512:
  - 192 × 192 vs pySTEPS: CPU max error `2.27e-09 dBZ`, GPU max error `1.93e-09 dBZ`
  - 512 × 512 vs pySTEPS: CPU max error `3.25e-09 dBZ`, GPU max error `2.76e-09 dBZ`
  - Candidate vs baseline: CPU `1.18e-12` (192, float32-identical) / `2.35e-12 dBZ` (512); GPU `2.77e-11` (192) / `4.45e-11 dBZ` (512)
  - All finite masks and 10 / 15 / 20 dBZ threshold decisions are identical.
- **Python-free C caller checks pass** (`scripts/check_runtime_c.py --backend all`).

## Key Optimizations Implemented

### CPU Backend (`src/mojo/native_*.mojo`, `src/fft_bridge.cpp`)
1. **Eliminated redundant noise FFTs & normalization**: Precomputed `combined_filters = noise_filter * weights[level]` in `Model.__init__`, reducing per-lead FFTs from 9 (2 forward + 7 inverse) to 7 (1 forward + 6 unscaled inverse) — matching the GPU algebra.
2. **Wet-only 8-bit LSB radix sort for empirical CDF matching**: Replaced indirect recursive quicksort over all `N²` pixels with a wet-only (`field[i] > low`) 4-pass top-32-bit radix sort + exact 64-bit insertion-sort fixup, skipping constant bytes and dry pixels (~85% of pixels). Cut `cdf` by **10.1×** (192) and **13.3×** (512).
3. **Fused per-level `normalize` + AR(2) `evolve` + `recompose` + `minimum`**: Eliminated the `noise_cascades` buffer and avoided 18-stream cache/TLB thrashing; vectorized with 4-wide `Float64` SIMD.
4. **Per-worker reusable workspace & dynamic atomic work-stealing**: Allocated one `MemberWorkspace` + `FFT` plan per worker instead of 96 per forecast, with an `Atomic[Int64]` work counter. Eliminated E-core stragglers on M1 Ultra, turning `workers=20` from a 40% slowdown (`0.936 s`) into the fastest CPU setting (`0.212 s`).
5. **Parallelized `Model.__init__` & thread-safe PocketFFT plan cache warmup**: Parallelized Gaussian weights, alignment, 3-frame decomposition, and 6-level correlation; pre-populated PocketFFT's plan cache under a one-time mutex per grid size in `fft_bridge.cpp` (zero lock overhead in `mojosteps_fft_execute`) and pre-stored PocketFFT shape/stride vectors in `Plan`.
6. **SIMD MT19937 + polar normal batching and paired bilinear advection**: Branchless 3-part MT19937 twist, 4-word SIMD tempering + 4-wide `log`/`sqrt` batching in `fill_normals`, and `bilinear_pair_nearest` computing shared floor/clamp/weights once per `(vx, vy)` sample.

### GPU Backend (`src/mojo/gpu_*.mojo`, `src/fft_bridge.cpp`)
1. **Paired-level inverse FFTs (2× fewer IFFTs, 2× less cascade memory)**: Packed pairs of real cascade levels `(0,1), (2,3), (4,5)` into 3 complex spectra `Z = (W_a + i W_b) * S`. Halved `inverse_fft`, `filter`, and cascade buffer memory.
2. **Paired-member forward FFTs + 3-pair fused Hermitian filter**: Packed pairs of real noise members `(2m, 2m+1)` into one complex 2D FFT when `members % 2 == 0`, unpacking Hermitian symmetry once per `(member, pixel)` in `apply_filters_paired_members_3x` to emit all 3 level pairs.
3. **Coalesced Stockham Radix-8 (512) and Radix-8×8×3 (192) GPU FFTs**: Replaced radix-2 half-idle strided-write `fft_axis` (18 barriers, 8 KiB strided writes) with 100%-active, coalesced row + 4-column Stockham kernels (`dft8` with only 4 `dd_mul`s per 8-point butterfly, 2–3 barriers). Cut 512 × 512 combined FFT time **12.1×** (`2.590 s → 0.214 s`).
4. **4-pass 8-bit GPU LSD radix sort + exact wet-tie `lo` fixup**: Replaced 55-barrier bitonic tile sort + 6–8 merge-path passes with 4-pass 8-bit radix sort (`radix_hist` with Metal shared atomics, `radix_scan_tiles`, coalesced local-sorted `radix_scatter`) plus `radix_fixup_ties` for exact `(hi, lo, idx)` wet ordering. Cut 512 × 512 `sort` **6.9×** (`840 ms → 121 ms`).
5. **Single-slot persistent GPU workspace & parallelized host packing**: Cached `DeviceContext`, twiddles, `GpuModel` buffers/tables, device buffers, and 16 KiB aligned `CachedResult` across warm calls (cleanly evicted via destructor callback on geometry change). Cut warm `setup` from `793 ms → 97 ms` (512) and `115 ms → 48 ms` (192).
6. **Kernel fusions & buffer eliminations**:
   - Fused `normalize_cascades` into `cascade_stats_paired` + `evolve_paired` (eliminating `gpu.normalized` — saving 1.2 GiB on 512 and 33.6 GB of DRAM traffic).
   - Fused `perturb` into `advection_fused` sampling L2-resident shared `velocity` and `direction` (eliminating `ws.perturbed` — saving 402 MiB on 512 and 16.8 GB of DRAM traffic).
   - Fused `apply_mask` + `count_dry` + `radix_init` into `apply_mask_radix_init_dry`, and replaced `dd_div(..., 11)` in `mask_columns` with precomputed `INV11`.

## Stage-by-Stage Breakdowns (Warm, M1 Ultra)

### GPU Stages (Synchronized Profile, Seconds)

| Stage | 192 Baseline | 192 Optimized | Speedup | 512 Baseline | 512 Optimized | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `setup` | 0.1153 | **0.0484** | 2.38× | 0.7929 | **0.0972** | 8.16× |
| `rng` | 0.0190 | **0.0197** | 0.96× | 0.1027 | **0.1085** | 0.95× |
| `forward_fft` | 0.0194 | **0.0107** | 1.81× | 0.3751 | **0.0399** | 9.40× |
| `filter` | 0.0414 | **0.0131** | 3.16× | 0.1662 | **0.0655** | 2.54× |
| `inverse_fft` | 0.0936 | **0.0282** | 3.32× | 2.2149 | **0.1742** | 12.71× |
| `normalize` | 0.0218 | **0.0091** | 2.40× | 0.2339 | **0.0320** | 7.31× |
| `evolve_mask` | 0.0270 | **0.0260** | 1.04× | 0.1509 | **0.1454** | 1.04× |
| `sort` | 0.0928 | **0.0293** | 3.17× | 0.8398 | **0.1215** | 6.91× |
| `cdf` | 0.0080 | **0.0077** | 1.04× | 0.0203 | **0.0229** | 0.89× |
| `mask_update` | 0.0144 | **0.0146** | 0.99× | 0.0842 | **0.0805** | 1.05× |
| `advection` | 0.0259 | **0.0232** | 1.12× | 0.1198 | **0.1077** | 1.11× |
| `unpack` | 0.0077 | **0.0042** | 1.83× | 0.0593 | **0.0234** | 2.53× |
| **Total (sync)** | **0.4976** | **0.2344** | **2.12×** | **5.2118** | **1.0198** | **5.11×** |

### CPU Stages (Member 0 across 14 Leads, 16 Workers, Milliseconds)

| Stage | 192 Baseline | 192 Optimized | 512 Baseline | 512 Optimized |
| --- | ---: | ---: | ---: | ---: |
| `setup` | 3.43 ms | **0.11 ms** | 27.35 ms | **0.99 ms** |
| `rng` | 12.89 ms | **5.38 ms** | 84.85 ms | **35.75 ms** |
| `noise_fft` | 9.55 ms | **1.63 ms** | 72.81 ms | **12.49 ms** |
| `decompose` (+ fused evolve) | 50.07 ms | **16.90 ms** | 364.09 ms | **148.38 ms** |
| `evolve` (mask apply only) | 4.74 ms | **0.17 ms** | 35.64 ms | **1.56 ms** |
| `cdf` (wet radix sort) | 20.07 ms | **1.99 ms** | 140.82 ms | **10.64 ms** |
| `mask` | 3.58 ms | **1.56 ms** | 26.98 ms | **11.08 ms** |
| `advect` | 11.62 ms | **8.77 ms** | 72.28 ms | **65.70 ms** |

## CPU Worker Scaling on M1 Ultra (Optimized)

| Workers | 192 × 192 Median | Speedup vs 1w | 512 × 512 Median |
| ---: | ---: | ---: | ---: |
| 1 | 2.8249 s | 1.00× | — |
| 4 | 0.7511 s | 3.76× | — |
| 8 | 0.3945 s | 7.16× | 3.1509 s |
| 12 | 0.2713 s | 10.41× | 2.1756 s |
| 16 | 0.2208 s | 12.79× | 1.7484 s |
| **20** | **0.2119 s** | **13.33×** | **1.7433 s** |

## Memory Usage Comparison (M1 Ultra, `memory_probe`)

| Backend | Grid | Workers | Baseline Phys Peak | Optimized Phys Peak | Baseline Metal Peak | Optimized Metal Peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 192 × 192 | 1 | 0.416 GiB | 0.431 GiB | — | — |
| CPU | 192 × 192 | 16 | 0.557 GiB | **0.544 GiB** | — | — |
| GPU | 192 × 192 | 16 | 2.619 GiB | **2.058 GiB (-21%)** | 2.335 GiB | **1.574 GiB (-33%)** |
| CPU | 512 × 512 | 16 | — | 3.591 GiB | — | — |
| GPU | 512 × 512 | 16 | — | 13.790 GiB | — | 10.854 GiB |

## Unsuccessful / Rejected Experiments

1. **Apple Accelerate `vDSP` double-precision FFTs (`vDSP_fft2d_zriptD` / `vDSP_DFT_zopD`)**: Microbenchmarked directly on M1 Ultra against PocketFFT (`1 r2c + 1 c2r`):
   - `N = 192`: PocketFFT `203.2 µs` vs `vDSP_DFT_zopD` `485.8 µs` (**2.39× slower**).
   - `N = 512`: PocketFFT `1,586.3 µs` vs `vDSP_fft2d_zriptD` `14,354.7 µs` (**9.05× slower**).
   - **Outcome**: Rejected; retained vendored BSD PocketFFT.
2. **All-6-levels fused CPU `evolve` loop (Round 1)**: Iterating all 6 cascade levels inside one pixel loop created 18 simultaneous strided streams separated by 2 MiB on 512 × 512, causing L1/TLB thrashing and regressing CPU `evolve` 2× (`35.6 ms → 74.8 ms`).
   - **Outcome**: Replaced in Round 2 by fusing per-level `normalize + evolve + recompose` directly inside the `for level in range(LEVELS)` loop (only 4 streams per level, eliminating `noise_cascades`), dropping `evolve` to `1.56 ms`.
3. **Selective `Float32` precision for GPU noise FFTs**: Measured 512 × 512 `float32` vs `float64` FFT normalized error (`max_diff = 8.54e-7`, `std = 1.50e-7`) against the 512 × 512 target empirical CDF spacing (`median_diff = 4.77e-4 dBZ`, `p99 = 6.20e-3 dBZ`). Even a single adjacent CDF rank flip across 50M wet pixels would produce errors of `5e-4` to `5e-2 dBZ`, violating the `≤ 1e-5 dBZ` contract.
   - **Outcome**: Rejected; retained paired-float32 FFTs.

## Recommended M1 Ultra Settings

- **Lowest latency (both 192 × 192 and 512 × 512)**: `Forecast("gpu")` with `workers=16` (`0.197 s` at 192, `1.0–1.12 s` at 512).
- **Lowest memory footprint or CPU-only**: `Forecast("cpu")` with `workers=20` (`0.212 s` at 192 using 0.54 GiB RAM; `1.74 s` at 512 using 3.59 GiB RAM), with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`.

## Remaining Bottlenecks & Next Experiments

- **GPU 512 × 512 (`1.02 s` warm)**: Now evenly spread across `inverse_fft` (174 ms), `evolve_mask` (145 ms), `sort` (121 ms), `rng` (109 ms), `advection` (108 ms), `setup` (97 ms), and `mask_update` (80 ms). Promising next steps:
  1. Compacting wet pixels (~14% of grid) before GPU radix sort to cut `sort` 4–5×.
  2. Coalesced shared-memory tile transpose for `mask_rows` (currently 1 thread/row strided).
  3. Overlapping CPU `unpack` of lead `t` with GPU execution of lead `t + 1`.
  4. Native `simd_shuffle` butterfly stages inside `dft8` and `radix_scatter` to reduce shared-memory barriers further.
- **CPU 192 × 192 (`0.212 s`) and 512 × 512 (`1.74 s`)**: `decompose` (PocketFFT 6× c2r + fused normalize/evolve) is ~50% of runtime and `advect` is ~22%. Next steps: SIMD-vectorized 4-wide `bilinear_pair_nearest` + `bilinear` in `advect`, and evaluating tuned FFTW wisdom on the new 0.21 s CPU baseline where FFTs are now a much larger share of total time.
