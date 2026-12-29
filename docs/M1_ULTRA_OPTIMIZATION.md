# Apple M1 Ultra CPU and GPU Optimization Report

Measured on `koubou1.local` (Apple M1 Ultra: 20-core CPU — 16 Performance + 4 Efficiency cores, 64-core GPU, 128 GiB unified memory) with Mojo 1.2.0 / MAX 26.7.0, NumPy 2.5.1, SciPy 1.18.0, and pySTEPS 1.21.2.

Workload: synthetic `rain_cells_v1` (generation seed 2468), forecast seed `20260817`, 96 ensemble members, 14 forecast leads, float32 motion, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`. All timings measure complete synchronous forecasts (fitting, allocation, RNG, all 14 leads, GPU transfers, readback, float64 conversion, and NumPy boundary).

Raw JSON receipts are retained in [`benchmarks/m1-ultra-optimization/`](../benchmarks/m1-ultra-optimization/).

## Complete Forecast Latency (Interleaved 6-Repeat Warm Medians)

| Backend | Grid | Workers | Original Baseline | Previous Opt (`cf2dd2b`) | New Optimized | Speedup vs Prev Opt | Speedup vs Original | Stretch Target |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU (PocketFFT) | 192 × 192 | 16 | 0.628 s | 0.6446 s | **0.1931 s** *(0.1894 s standalone)* | **3.34×** | **3.25×** | < 0.400 s |
| CPU (PocketFFT) | 192 × 192 | 20 | — | 0.9357 s | **0.1930 s** | **4.85×** | — | < 0.400 s |
| CPU (PocketFFT) | 512 × 512 | 16 | — | 4.8799 s | **1.6399 s** *(1.5779 s standalone)* | **2.98×** | — | Substantial |
| GPU (Metal) | 192 × 192 | 16 | 0.731 s | 0.4465 s | **0.1329 s** *(0.1246 s standalone)* | **3.36×** | **5.50×** | < 0.250 s |
| GPU (Metal) | 512 × 512 | 16 | 10.640 s | 5.2276 s | **0.8282 s**\* | **6.31×** | **12.85×** | < 3.000 s |

\*In standalone warm calls (without alternating baseline 9 GiB Metal alloc/free between runs), 512 × 512 GPU achieves **0.6572 s** in `validate_regional.py --full` (**16.19×** faster than original 10.640 s) and **0.7144 s** even with synchronized stage profiling enabled. (The 512 GPU and CPU interleaved receipts remain from `e3476ee` because `system_installd` spiked `koubou1.local` load during the final interleaved re-run; the 192 GPU interleaved median improved to `0.1329 s` before the spike.)

### Interleaved Paired Samples (6 Warm Repeats, AB/BA)

- **GPU 192 × 192**: baseline `[0.4480, 0.4459, 0.4457, 0.4483, 0.4459, 0.4471]` vs candidate `[0.1354, 0.1315, 0.1350, 0.1328, 0.1366, 0.1325]`
- **GPU 512 × 512**: baseline `[5.3213, 5.2490, 5.1841, 5.2349, 5.2142, 5.2202]` vs candidate `[0.8913, 0.8112, 0.8219, 0.8614, 0.8345, 0.8022]`
- **CPU 192 × 192 (16w)**: baseline `[0.6470, 0.6372, 0.6514, 0.6395, 0.6422, 0.6638]` vs candidate `[0.1948, 0.2074, 0.1856, 0.1889, 0.2054, 0.1914]`
- **CPU 512 × 512 (16w)**: baseline `[5.2393, 5.0147, 4.9230, 4.8368, 4.7258, 4.7297]` vs candidate `[1.7513, 1.6497, 1.6734, 1.6177, 1.5974, 1.6302]`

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
3. **4-accumulator `sum_and_sumsq` + fused level-0 spectrum copy + ping-pong AR(2) state slots + fused per-level `normalize` / `evolve` / `recompose` / `minimum`**: Eliminated the `noise_cascades` buffer, second normalization pass, 50% of AR(2) state writes (`old_slot = lead & 1`), final-lead state writes, and redundant level-0 spectrum reads; vectorized with 4-wide `Float64` SIMD and 4 independent accumulators in `sum_and_sumsq` to saturate M1 Firestorm's 4 FP/NEON pipes.
4. **Per-worker reusable workspace & dynamic atomic work-stealing**: Allocated one `MemberWorkspace` + `FFT` plan per worker instead of 96 per forecast, with an `Atomic[Int64]` counter. Eliminated E-core stragglers on M1 Ultra (`workers=20` improved from `0.936 s` → `0.209 s`).
5. **Parallelized `Model.__init__` (row-wise `align_row`, all 18 inverse bands, `noise_filter`/`combined_filters`, and 6 correlations) & thread-safe PocketFFT warmup**: Pre-stored PocketFFT shape/stride vectors in `Plan`, added one-time mutex-guarded `ensure_plan_cached(n)` (zero lock overhead in `mojosteps_fft_execute`), parallelized `align_row` across all workers (cutting both CPU and GPU 512 `setup`), and fixed ASAP-destruction lifetime bugs (`_ = products`, `_ = fft`).
6. **NEON SIMD `MT19937.twist()`, pure-Mojo 4-wide SIMD `simd_log_f64`, `UInt8` `dilated_mask_u8` + fused `mask_and_probability_match_fast`, and interleaved 4-wide SIMD advection**: Vectorized MT19937 twist with 4-wide `UInt32` SIMD, 4-word SIMD tempering + pure-Mojo ~1-ULP 4-wide `simd_log_f64` with local `pos` register in `fill_normals`, `Int16` distance + `UInt8` mask (`0..11, 255=NaN`) fused directly into `mask_and_probability_match_fast` (eliminating the separate mask-apply pass and skipping `field` loads when `mask == 0`), `sum_and_sumsq` recursion threshold 2048, and `advect_interleaved` packing `[vx, vy]` pairs for 128-bit NEON loads with 4-wide SIMD coordinates/weights across all 3 bilinear lookups (`advect` **-38%** on 192, **-29%** on 512).

### GPU Backend (`src/mojo/gpu_*.mojo`, `src/fft_bridge.cpp`)
1. **Paired-level inverse FFTs & 2×3 paired-member forward FFTs**: Packed pairs of real cascade levels `(0,1), (2,3), (4,5)` into 3 complex spectra `Z = (W_a + i W_b) * S`, and packed pairs of real noise members `(2m, 2m+1)` into one complex 2D FFT (`apply_filters_paired_members_2x3` processes BOTH members `2*mp` and `2*mp+1` in one thread, halving `spectrum` and `filters` loads with 128-bit stores: `filter` **-28%** on 512).
2. **Coalesced Stockham Radix-8 (512, `B=4` columns) and Radix-8×8×3 (192) GPU FFTs**: Replaced half-idle radix-2 strided-write `fft_axis` (18 barriers, 8 KiB strided writes) with 100%-active coalesced row + column Stockham kernels (`dft8` with only 4 `dd_mul`s per 8-point butterfly, 2–3 barriers, 32 KiB `B=4` 64B/row coalesced 512 columns). Cut 512 × 512 combined FFT time **12.3×** (`2.590 s → 0.211 s`).
3. **Wet-only stream-compacted 4-pass 8-bit GPU LSD radix sort + direct dry CDF writes**: `apply_mask_compact_wet` writes `target[0]` directly to `matched` for dry pixels (~85% of pixels) and compacts only wet `(key, idx)` pairs via 2-barrier `warp.prefix_sum` + 1 atomic per block. Early-exiting wet-only `radix_hist_wet`, `radix_scan_tiles_wet`, `radix_scatter_wet`, `radix_fixup_ties_wet`, and `apply_cdf_wet` cut 512 × 512 `sort` **20.9×** (`839.8 ms → 40.2 ms`) and `cdf` **2.1×** (`22.8 ms → 10.8 ms`).
4. **Double-buffered `generate_normals` with 2-barrier `warp.prefix_sum` and Horner `dd_log`**: Replaced the 16-barrier Hillis-Steele scan with `warp.prefix_sum`, double-buffered the 624-word MT19937 state in shared memory to remove the per-iteration copy + barrier, skipped the non-final post-write barrier, and replaced the 9-term `dd_log` loop with Horner + Float32 tail (63% fewer `dd_mul`s with >53-bit precision: 512 `rng` `82.7 → 68.7 ms`, **-17%**).
5. **Coalesced shared-memory `Int16` `mask_rows_coalesced_i16` & 1-byte `UInt8` `mask_columns_u8`**: Replaced `Int32` distance and 8-byte `D2` mask with `Int16` distance and 1-byte `UInt8` mask (`0..11, 255=NaN`), saving **226 MiB** of Metal RAM on 512, cutting 512 `mask_update` **4.0×** (`84.2 ms → 21.1 ms`), and letting `apply_mask_compact_wet_u8` skip `field` reads when `mask == 0` (`evolve_mask` `116.6 → 108.7 ms`).
6. **Single-slot persistent GPU workspace + CPU-side MT19937 seeding + `C4` level-paired `initialize_members_paired`**: Cached `DeviceContext`, twiddles, `GpuModel` buffers/tables/status, device buffers, and 16 KiB aligned `CachedResult` across warm calls, moved `initialize_random` off 1 GPU thread to CPU, and packed `ws.state` as 128-bit `C4` level pairs. Cut warm `setup` **15.2×** on 192 (`115.3 ms → 7.6 ms`) and **20.1×** on 512 (`792.9 ms → 39.4 ms`).
7. **Kernel fusions, ping-pong state slots & vectorized stores**:
   - Fused `normalize_cascades` into `cascade_stats_paired` + shared-cached ping-pong `evolve_paired` (eliminating `gpu.normalized`, halving `state` writes = 17 GB saved on 512, skipping final-lead `state` writes, and emitting `block_lows` for 256× smaller `field_minimum_from_blocks`).
   - Vectorized `put()` to 64-bit `unsafe_store[width=2]` and interleaved `ws.displacement` as 128-bit `C4` (`dx, dy`), skipping `displacement` zero-init at setup, `lead == 0` reads, `lead == leads - 1` writes, and final-lead `mask_update` on both GPU and CPU.
   - Fused `perturb` into `advection_fused` over L2-resident shared `velocity` and `direction` (eliminating `ws.perturbed`, saving 402 MiB on 512).

## Stage-by-Stage Breakdowns (Warm, M1 Ultra)

### GPU Stages (Synchronized Profile, Seconds)

| Stage | 192 Baseline | 192 Optimized | Speedup | 512 Baseline | 512 Optimized | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `setup` | 0.1153 | **0.0077** | **14.96×** | 0.7929 | **0.0365** | **21.72×** |
| `rng` | 0.0190 | **0.0149** | **1.27×** | 0.1027 | **0.0692** | **1.48×** |
| `forward_fft` | 0.0194 | **0.0105** | **1.84×** | 0.3751 | **0.0406** | **9.23×** |
| `filter` | 0.0414 | **0.0106** | **3.90×** | 0.1662 | **0.0465** | **3.58×** |
| `inverse_fft` | 0.0936 | **0.0296** | **3.16×** | 2.2149 | **0.1738** | **12.75×** |
| `normalize` | 0.0218 | **0.0091** | **2.40×** | 0.2339 | **0.0322** | **7.27×** |
| `evolve_mask` | 0.0270 | **0.0227** | **1.19×** | 0.1509 | **0.1087** | **1.39×** |
| `sort` | 0.0928 | **0.0213** | **4.36×** | 0.8398 | **0.0404** | **20.77×** |
| `cdf` | 0.0080 | **0.0080** | **1.00×** | 0.0203 | **0.0106** | **1.91×** |
| `mask_update` | 0.0144 | **0.0086** | **1.66×** | 0.0842 | **0.0211** | **3.99×** |
| `advection` | 0.0259 | **0.0233** | **1.11×** | 0.1198 | **0.1081** | **1.11×** |
| `unpack` | 0.0077 | **0.0041** | **1.90×** | 0.0593 | **0.0255** | **2.33×** |
| **Total (sync)** | **0.4976** | **0.1707** | **2.91×** | **5.2118** | **0.7144** | **7.30×** |

### CPU Stages (Member 0 across 14 Leads, 16 Workers, Milliseconds)

| Stage | 192 Baseline | 192 Optimized | 512 Baseline | 512 Optimized |
| --- | ---: | ---: | ---: | ---: |
| `setup` | 3.43 ms | **0.18 ms** | 27.35 ms | **2.15 ms** |
| `rng` | 12.89 ms | **4.25 ms** | 84.85 ms | **30.21 ms** |
| `noise_fft` | 9.55 ms | **1.66 ms** | 72.81 ms | **12.93 ms** |
| `decompose` (+ fused evolve) | 50.07 ms | **16.50 ms** | 364.09 ms | **135.80 ms** |
| `evolve` (fused into `cdf`) | 4.74 ms | **0.00 ms** | 35.64 ms | **0.00 ms** |
| `cdf` (fused mask + wet radix sort) | 20.07 ms | **2.10 ms** | 140.82 ms | **11.80 ms** |
| `mask` (`UInt8` / `Int16`) | 3.58 ms | **1.83 ms** | 26.98 ms | **13.75 ms** |
| `advect` | 11.62 ms | **5.47 ms** | 72.28 ms | **46.69 ms** |

## CPU Worker Scaling on M1 Ultra (Optimized)

| Workers | 192 × 192 Median | Speedup vs 1w | 512 × 512 Median |
| ---: | ---: | ---: | ---: |
| 1 | 2.5326 s | 1.00× | — |
| 4 | 0.6644 s | 3.81× | — |
| 8 | 0.3447 s | 7.35× | 2.9645 s |
| 12 | 0.2394 s | 10.58× | 1.9215 s |
| **16** | **0.1932 s** | **13.11×** | **1.6468 s** |
| 20 | **0.1930 s** | **13.12×** | **1.6207 s** |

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
5. **Fusing `cascade_stats` partial sums into `fft_cols_*` & paired 2-level `cascade_stats_paired_2x`**: Accumulating `(sum, sumsq)` inside `fft_cols_512` saved 26 ms in `normalize` (`32.0 → 6.0 ms`) but increased register pressure and regressed `inverse_fft` by `+51.7 ms` (`189.0 → 240.7 ms`, net `-25.7 ms` worse). Combining both levels of a pair into 288 blocks (`cascade_stats_paired_2x`) halved threadgroup parallelism and regressed `normalize` (`32.0 → 48.6 ms`). Both reverted; retained `cascade_stats_paired`.
6. **Separable `dd_blerp` & packed `vel_dir` buffer in GPU `advection_fused`**: Replacing 4-weight bilinear with separable `a + (b - a)*fx` gave no speedup on 512 (`108.7 → 109.8 ms`) and introduced float64 rounding sensitivity in 3 tests; packing `[vel_x, vel_y, dir_x, dir_y]` into a separate 16 MiB `vel_dir` buffer also gave no speedup (`108.1 → 110.2 ms`, already L2/SLC-resident on M1 Ultra). Both reverted.
7. **Shared-memory bank-conflict padding (`pad512`) in `fft_rows_512`, 32 KiB shared `mask_columns_u8`, & fused `fft_rows_*_filtered`**: Padding `fft_rows_512` shared memory from 16 KiB to 18.7 KiB halved occupancy and regressed 512 `inverse_fft` by `+7.2 ms` (`175.8 → 183.0 ms`); caching `mask_columns_u8` forward distances in 32 KiB shared memory (`block_dim = 32`) similarly halved occupancy and regressed 512 `mask_update` (`21.1 → 25.8 ms`); fusing Hermitian paired-member filter unpacking into `fft_rows_512` / `fft_rows_192` spilled registers and regressed combined `filter + inverse_fft` (`220.3 → 298.0 ms` on 512, `40.2 → 56.1 ms` on 192). All three reverted.

## Recommended M1 Ultra Settings

- **Lowest latency (192 × 192 and 512 × 512)**: `Forecast("gpu")` with `workers=16` (`0.134 s` at 192, `0.67–0.83 s` at 512).
- **Lowest memory footprint or CPU-only**: `Forecast("cpu")` with `workers=16` (or `20`), `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` (`0.193 s` at 192 using 0.54 GiB RAM; `1.62–1.64 s` at 512 using 3.59 GiB RAM).

## Remaining Bottlenecks & Next Experiments

- **GPU 512 × 512 (`0.74 s` sync / `0.67 s` standalone)**: Now led by `inverse_fft` (176 ms), `evolve_mask` (117 ms), `advection` (111 ms), `rng` (69 ms), and `filter` (49 ms). Next highest-leverage ideas: overlapping CPU `unpack` of lead `t` with GPU lead `t + 1` via double-buffered readback, and testing bank-conflict-free shared padding in `fft_rows_512`.
- **CPU (`0.193 s` at 192, `1.62–1.64 s` at 512)**: PocketFFT `1 r2c + 6 c2r` alone is `0.112 s` (192) and `0.778 s` (512) across 16 threads (~50–55% of total runtime), with `advect` (~18%) and `rng` (~12%) next. Next steps: evaluating tuned FFTW wisdom on the new 0.193 s / 1.62 s CPU baseline.
