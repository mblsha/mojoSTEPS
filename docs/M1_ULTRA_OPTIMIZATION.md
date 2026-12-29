# Apple M1 Ultra CPU and GPU Optimization Report

Measured on `koubou1.local` (Apple M1 Ultra: 20-core CPU — 16 Performance + 4 Efficiency cores, 64-core GPU, 128 GiB unified memory) with Mojo 1.2.0 / MAX 26.7.0, NumPy 2.5.1, SciPy 1.18.0, and pySTEPS 1.21.2.

Workload: synthetic `rain_cells_v1` (generation seed 2468), forecast seed `20260817`, 96 ensemble members, 14 forecast leads, float32 motion, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`. All timings measure complete synchronous forecasts (fitting, allocation, RNG, all 14 leads, GPU transfers, readback, float64 conversion, and NumPy boundary).

Raw JSON receipts are retained in [`benchmarks/m1-ultra-optimization/`](../benchmarks/m1-ultra-optimization/).

## Complete Forecast Latency (Interleaved 6-Repeat Warm Medians)

| Backend | Grid | Workers | Original Baseline | Previous Opt (`cf2dd2b`) | New Optimized | Speedup vs Prev Opt | Speedup vs Original | Stretch Target |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU (PocketFFT) | 192 × 192 | 16 | 0.628 s | 0.6548 s | **0.2136 s** | **3.07×** | **2.94×** | < 0.400 s |
| CPU (PocketFFT) | 192 × 192 | 20 | — | 0.9357 s | **0.2090 s** | **4.48×** | — | < 0.400 s |
| CPU (PocketFFT) | 512 × 512 | 16 | — | 4.8389 s | **1.7601 s** | **2.75×** | — | Substantial |
| GPU (Metal) | 192 × 192 | 16 | 0.731 s | 0.4472 s | **0.1450 s** | **3.08×** | **5.04×** | < 0.250 s |
| GPU (Metal) | 512 × 512 | 16 | 10.640 s | 5.2727 s | **0.9911 s**\* | **5.32×** | **10.74×** | < 3.000 s |

\*In standalone warm calls (without alternating baseline 9 GiB Metal alloc/free between runs), 512 × 512 GPU achieves **0.8331 s** in `validate_regional.py --full` (**12.77×** faster than original 10.640 s) and **0.8747 s** even with synchronized stage profiling enabled.

### Interleaved Paired Samples (6 Warm Repeats, AB/BA)

- **GPU 192 × 192**: baseline `[0.4457, 0.4457, 0.4510, 0.4546, 0.4427, 0.4486]` vs candidate `[0.1465, 0.1418, 0.1469, 0.1437, 0.1463, 0.1409]`
- **GPU 512 × 512**: baseline `[5.2323, 5.2523, 5.2617, 5.2976, 5.3032, 5.2838]` vs candidate `[1.0493, 0.9656, 0.9941, 0.9880, 1.0048, 0.9775]`
- **CPU 192 × 192 (16w)**: baseline `[0.6403, 0.6571, 0.6480, 0.6526, 0.6913, 0.6812]` vs candidate `[0.2109, 0.2024, 0.2201, 0.2142, 0.2250, 0.2130]`
- **CPU 512 × 512 (16w)**: baseline `[4.9522, 4.8006, 4.8771, 4.9615, 4.7097, 4.7220]` vs candidate `[1.7457, 1.7518, 1.7793, 1.7685, 1.8024, 1.7382]`

## Correctness & Qualification

- **All 98 tests pass** on `koubou1.local` (`MOJOSTEPS_TEST_GPU=1 .venv/bin/python -m pytest -q`), including new regression tests for CPU dynamic worker-scaling invariance (`1, 2, 4, 8, 20` workers) and GPU paired/unpaired member consistency plus persistent-workspace geometry switching (`192 → 64 → 192`).
- **All 18/18 regional pySTEPS 1.21.2 validation checks pass** (`scripts/validate_regional.py --full --workers 16`) across all 5 grid sizes (`64, 128, 192, 256, 512`), 18-lead, 97-member, and full `96 × 14` forecasts at 192 and 512:
  - 192 × 192 vs pySTEPS: CPU max error `2.27e-09 dBZ`, GPU max error `2.28e-09 dBZ`
  - 512 × 512 vs pySTEPS: CPU max error `3.25e-09 dBZ`, GPU max error `3.27e-09 dBZ`
  - Candidate vs baseline: CPU `1.18e-12` (192, float32-identical) / `2.35e-12 dBZ` (512); GPU `3.50e-10` (192) / `5.00e-10 dBZ` (512)
  - All finite masks and 10 / 15 / 20 dBZ threshold decisions are identical.
- **Python-free C caller checks pass** (`scripts/check_runtime_c.py --backend all`).

## Key Optimizations Implemented

### CPU Backend (`src/mojo/native_*.mojo`, `src/fft_bridge.cpp`)
1. **Eliminated redundant noise FFTs & normalization**: Precomputed `combined_filters = noise_filter * weights[level]` in `Model.__init__`, reducing per-lead FFTs from 9 (2 forward + 7 inverse) to 7 (1 forward + 6 unscaled inverse).
2. **Wet-only 8-bit LSB radix sort for empirical CDF matching**: Replaced indirect recursive quicksort over all `N²` pixels with a wet-only (`field[i] > low`) 4-pass top-32-bit radix sort + exact 64-bit insertion-sort fixup (`cdf`: **10.1×** faster at 192, **13.3×** faster at 512). Also applied wet-only radix sort to `Model.target`.
3. **Single-pass `sum_and_sumsq` + fused per-level `normalize` / AR(2) `evolve` / `recompose` / `minimum`**: Eliminated the `noise_cascades` buffer and second normalization pass; vectorized with 4-wide `Float64` SIMD.
4. **Per-worker reusable workspace & dynamic atomic work-stealing**: Allocated one `MemberWorkspace` + `FFT` plan per worker instead of 96 per forecast, with an `Atomic[Int64]` counter. Eliminated E-core stragglers on M1 Ultra (`workers=20` improved from `0.936 s` → `0.209 s`).
5. **Parallelized `Model.__init__` (all 18 inverse bands + 6 correlations) & thread-safe PocketFFT warmup**: Pre-stored PocketFFT shape/stride vectors in `Plan`, added one-time mutex-guarded `ensure_plan_cached(n)` (zero lock overhead in `mojosteps_fft_execute`), and fixed ASAP-destruction lifetime bugs (`_ = products`, `_ = fft`) when parallelizing `Model.__init__`.
6. **NEON SIMD `MT19937.twist()` + batched polar normals and paired bilinear advection**: Vectorized MT19937 twist with 4-wide `UInt32` SIMD, 4-word SIMD tempering + 4-wide `log`/`sqrt` batching in `fill_normals`, and `bilinear_pair_nearest` computing shared floor/clamp/weights once per `(vx, vy)` sample.

### GPU Backend (`src/mojo/gpu_*.mojo`, `src/fft_bridge.cpp`)
1. **Paired-level inverse FFTs & paired-member forward FFTs**: Packed pairs of real cascade levels `(0,1), (2,3), (4,5)` into 3 complex spectra `Z = (W_a + i W_b) * S`, and packed pairs of real noise members `(2m, 2m+1)` into one complex 2D FFT (`apply_filters_paired_members_3x` unpacks Hermitian symmetry once per `(member, pixel)` for all 3 pairs).
2. **Coalesced Stockham Radix-8 (512) and Radix-8×8×3 (192) GPU FFTs**: Replaced half-idle radix-2 strided-write `fft_axis` (18 barriers, 8 KiB strided writes) with 100%-active coalesced row + column Stockham kernels (`dft8` with only 4 `dd_mul`s per 8-point butterfly, 2–3 barriers, 16 KiB `B=2` column occupancy). Cut 512 × 512 combined FFT time **11.4×** (`2.590 s → 0.226 s`).
3. **4-pass 8-bit GPU LSD radix sort with 2-barrier `warp.prefix_sum` + exact wet-tie `lo` fixup**: Replaced 55-barrier bitonic tile sort + 6–8 merge-path passes with 4-pass 8-bit radix sort (`radix_hist` with Metal shared atomics, `radix_scan_tiles`, coalesced local-sorted `radix_scatter` using `max.gpu.primitives.warp.prefix_sum`) plus `radix_fixup_ties` (**8.35×** faster 512 × 512 `sort`: `840 ms → 100.5 ms`).
4. **2-barrier `warp.prefix_sum` in `generate_normals`**: Replaced the 16-barrier Hillis-Steele scan inside the rejection loop (saving ~210,000 barriers per 512 × 512 forecast; `rng` dropped `109 ms → 80.5 ms`).
5. **Coalesced shared-memory `mask_rows_coalesced` & `INV11` in `mask_columns`**: Replaced uncoalesced 4 KiB strided `mask_rows` with a 16-row `Int16` shared-memory tile sweep and eliminated `dd_div(..., 11)` (**3.1×** faster 512 × 512 `mask_update`: `84.2 ms → 27.1 ms`).
6. **Single-slot persistent GPU workspace + CPU-side MT19937 seeding**: Cached `DeviceContext`, twiddles, `GpuModel` buffers/tables/status, device buffers, and 16 KiB aligned `CachedResult` across warm calls, and moved `initialize_random` off a single serial GPU thread (`grid_dim=1, block_dim=1`) to CPU (< 0.15 ms + 240 KiB upload). Cut warm `setup` **15.5×** on 192 (`115.3 ms → 7.4 ms`) and **18.6×** on 512 (`792.9 ms → 42.6 ms`).
7. **Kernel fusions & buffer eliminations**:
   - Fused `normalize_cascades` into `cascade_stats_paired` + shared-cached `evolve_paired` (eliminating `gpu.normalized`, saving 1.2 GiB on 512).
   - Fused `perturb` into `advection_fused` over L2-resident shared `velocity` and `direction` (eliminating `ws.perturbed`, saving 402 MiB on 512).
   - Fused `apply_mask` + `count_dry` (1-barrier `warp.sum`) + `radix_init` into `apply_mask_radix_init_dry`.

## Stage-by-Stage Breakdowns (Warm, M1 Ultra)

### GPU Stages (Synchronized Profile, Seconds)

| Stage | 192 Baseline | 192 Optimized | Speedup | 512 Baseline | 512 Optimized | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `setup` | 0.1153 | **0.0074** | **15.48×** | 0.7929 | **0.0426** | **18.63×** |
| `rng` | 0.0190 | **0.0175** | 1.09× | 0.1027 | **0.0805** | 1.28× |
| `forward_fft` | 0.0194 | **0.0101** | 1.92× | 0.3751 | **0.0370** | **10.14×** |
| `filter` | 0.0414 | **0.0127** | 3.26× | 0.1662 | **0.0661** | 2.51× |
| `inverse_fft` | 0.0936 | **0.0281** | 3.33× | 2.2149 | **0.1893** | **11.70×** |
| `normalize` | 0.0218 | **0.0088** | 2.48× | 0.2339 | **0.0323** | **7.24×** |
| `evolve_mask` | 0.0270 | **0.0255** | 1.06× | 0.1509 | **0.1453** | 1.04× |
| `sort` | 0.0928 | **0.0261** | 3.55× | 0.8398 | **0.1005** | **8.35×** |
| `cdf` | 0.0080 | **0.0077** | 1.03× | 0.0203 | **0.0229** | 0.88× |
| `mask_update` | 0.0144 | **0.0096** | 1.49× | 0.0842 | **0.0271** | **3.10×** |
| `advection` | 0.0259 | **0.0230** | 1.12× | 0.1198 | **0.1076** | 1.11× |
| `unpack` | 0.0077 | **0.0043** | 1.78× | 0.0593 | **0.0225** | 2.64× |
| **Total (sync)** | **0.4976** | **0.1812** | **2.75×** | **5.2118** | **0.8747** | **5.96×** |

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
| 1 | 2.7537 s | 1.00× | — |
| 4 | 0.7240 s | 3.80× | — |
| 8 | 0.3751 s | 7.34× | 3.1548 s |
| 12 | 0.2569 s | 10.72× | 2.1684 s |
| **16** | **0.2066 s** | **13.33×** | **1.7647 s** |
| 20 | 0.2090 s | 13.18× | 1.8478 s |

## Memory Usage Comparison (M1 Ultra, `memory_probe`)

| Backend | Grid | Workers | Baseline Phys Peak | Optimized Phys Peak | Baseline Metal Peak | Optimized Metal Peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 192 × 192 | 1 | 0.416 GiB | 0.431 GiB | — | — |
| CPU | 192 × 192 | 16 | 0.557 GiB | **0.544 GiB** | — | — |
| GPU | 192 × 192 | 16 | 2.619 GiB | **2.058 GiB (-21%)** | 2.335 GiB | **1.574 GiB (-33%)** |
| CPU | 512 × 512 | 16 | — | 3.591 GiB | — | — |
| GPU | 512 × 512 | 16 | — | 13.790 GiB | — | 10.854 GiB |

## Unsuccessful / Rejected Experiments

1. **Apple Accelerate `vDSP` double-precision FFTs (`vDSP_fft2d_zriptD` / `vDSP_DFT_zopD`)**: Microbenchmarked directly on M1 Ultra against PocketFFT (`1 r2c + 1 c2r`): `N = 192` was 2.39× slower (`485.8 µs` vs `203.2 µs`); `N = 512` was 9.05× slower (`14,354.7 µs` vs `1,586.3 µs`). Rejected; retained vendored BSD PocketFFT.
2. **All-6-levels fused CPU `evolve` loop**: Iterating all 6 cascade levels inside one pixel loop created 18 simultaneous 2 MiB-strided streams on 512 × 512, thrashing L1/TLB and regressing `evolve` 2× (`35.6 ms → 74.8 ms`). Replaced with per-level fused `normalize + evolve + recompose` (only 4 streams per level).
3. **Fused 4-array CPU `advect_perturbed`**: Eliminating `perturbed_velocity` on CPU required sampling 4 arrays (`vel_x, vel_y, dir_x, dir_y`, 16 random loads/point) instead of 2 L2-cached arrays (`pv_x, pv_y`, 8 loads/point), regressing 192 CPU from `0.216 s → 0.221 s` (and `0.394 s → 0.412 s` at 8w). Reverted on CPU while keeping `advection_fused` on GPU where DRAM bandwidth dominates.
4. **Selective `Float32` precision for GPU noise FFTs**: 512 × 512 `float32` vs `float64` FFT error (`max_diff = 8.54e-7`, `std = 1.50e-7`) risks flipping adjacent empirical CDF ranks whose median spacing is `4.77e-4 dBZ`, violating the `≤ 1e-5 dBZ` contract. Rejected; retained paired-float32 FFTs.

## Recommended M1 Ultra Settings

- **Lowest latency (192 × 192 and 512 × 512)**: `Forecast("gpu")` with `workers=16` (`0.145 s` at 192, `0.83–0.99 s` at 512).
- **Lowest memory footprint or CPU-only**: `Forecast("cpu")` with `workers=16` (or `20`), `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` (`0.207–0.214 s` at 192 using 0.54 GiB RAM; `1.76 s` at 512 using 3.59 GiB RAM).

## Remaining Bottlenecks & Next Experiments

- **GPU 512 × 512 (`0.87 s` sync / `0.83 s` standalone)**: Now led by `inverse_fft` (189 ms), `evolve_mask` (145 ms), `advection` (108 ms), `sort` (101 ms), and `rng` (80 ms). Next highest-leverage ideas: wet-pixel stream compaction before radix sort (~14% wet → 4–5× less sort traffic), overlapping CPU `unpack` of lead `t` with GPU lead `t + 1`, and testing `B = 4` vs `B = 2` for `fft_cols_512` cleanly under zero host load.
- **CPU (`0.21 s` at 192, `1.76 s` at 512)**: PocketFFT `1 r2c + 6 c2r` alone is `0.112 s` (192) and `0.778 s` (512) across 16 threads (~50% of total runtime), with `advect` (~22%) and `rng` (~13%) next. Next steps: 4-wide SIMD bilinear coordinate/weight math in `advect`, and evaluating tuned FFTW wisdom on the new 0.21 s CPU baseline.
