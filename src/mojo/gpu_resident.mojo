# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""Native GPU forecast stages, with staged variants for matched benchmarks.

The all-GPU entrypoint fits the model, creates reference-compatible random
streams and evolves the ensemble on Metal. Host work validates/marshals input,
launches kernels and converts the final paired-float output to caller float64.
"""
from native_config import RuntimeOptions, merge_passes
from native_config import TIMESTEP, PRECIP_THR, MAX_MEMBERS, MAX_LEADS, MERGE_PASSES
from std.ffi import external_call
from std.runtime import initialize_runtime
from std.math import isfinite, pow
from std.memory import Pointer, alloc
from max.algorithm import parallelize
from max.gpu.host import DeviceBuffer, DeviceContext
from native_fft import N, PIXELS, F64Ptr, data
from native_core import Model, LEVELS, forecast_native
from native_rng import MT19937
from gpu_rng import generate_normals, initialize_random
from gpu_model import GpuModel
from gpu_core import steps_forecast_native, steps_forecast_gpu, steps_gpu_model_probe
from gpu_noise import (
    GpuNoise, F32Ptr, normalize_cascades, normalize_cascades_paired, cascade_stats_paired,
    cascade_stats_paired_2x, apply_filters, apply_filters_paired, apply_filters_paired_members,
    apply_filters_paired_members_3x, apply_filters_paired_members_2x3, release_buffer,
)
from gpu_fft import fft_axis, enqueue_fft_2d
from gpu_profile import StageTimer

from gpu_fields import (
    PARAM_TARGET, PARAM_DIRECTION, PARAM_VELOCITY, PARAM_EPS,
    initialize_members, initialize_members_paired, evolve, evolve_paired,
    field_minimum, field_minimum_zero_dry, field_minimum_from_blocks, apply_mask, count_dry,
    local_sort, merge_sort, merge_sorted_tiles, cdf_match, prepare_cdf, apply_cdf,
    radix_init, radix_hist, radix_scan_tiles, radix_scatter, radix_fixup_ties, apply_cdf_radix,
    apply_mask_radix_init, apply_mask_radix_init_dry, perturb_scaled, advection_fused,
    apply_mask_compact_wet, apply_mask_compact_wet_u8, radix_hist_wet, radix_scan_tiles_wet, radix_scatter_wet,
    radix_fixup_ties_wet, prepare_cdf_wet, apply_cdf_wet,
    mask_rows, mask_rows_coalesced, mask_rows_coalesced_i16, mask_columns, mask_columns_u8, perturb, advection, copy_eps,
)


struct CachedResult(Movable):
    var context: DeviceContext
    var buffer: DeviceBuffer[DType.float32]
    var pointer: F32Ptr

    def __init__(out self, context: DeviceContext, count: Int) raises:
        self.context = context
        var pointer = F32Ptr.unsafe_dangling()
        if external_call["posix_memalign", Int32](Pointer(to=pointer), Int(16384), count * 4) != 0:
            raise Error("cached result allocation failed")
        self.pointer = pointer
        try:
            self.buffer = self.context.wrap_host_memory[DType.float32](pointer, count)
        except error:
            external_call["free", NoneType](pointer)
            raise error^

    def __deinit__(deinit self):
        try:
            self.context.synchronize()
            release_buffer(self.buffer^)
            external_call["free", NoneType](self.pointer)
        except error:
            print("GPU result cleanup:", error)


def pack(mut host: List[Float32], source: F64Ptr, count: Int):
    for i in range(count):
        var hi = Float32(source[unsafe_offset=i])
        host.append(hi)
        host.append(Float32(source[unsafe_offset=i] - Float64(hi)))


def pack_slice(dst: F32Ptr, source: F64Ptr, count: Int):
    for i in range(count):
        var v = source[unsafe_offset=i]
        var hi = Float32(v)
        dst[unsafe_offset=2 * i] = hi
        dst[unsafe_offset=2 * i + 1] = Float32(v - Float64(hi))


struct GpuResidentWorkspace[SIZE: Int](Movable):
    comptime N = Self.SIZE
    comptime PIXELS = Self.SIZE * Self.SIZE
    comptime PARAM_EPS = 60 + 10 * Self.PIXELS
    var gpu: GpuNoise[Self.SIZE]
    var gpu_model: Optional[GpuModel[Self.SIZE]]
    var initial_gpu: DeviceBuffer[DType.float32]
    var params_gpu: DeviceBuffer[DType.float32]
    var rng_state_gpu: DeviceBuffer[DType.uint32]
    var motion_state_gpu: DeviceBuffer[DType.uint32]
    var rng_position_gpu: DeviceBuffer[DType.int32]
    var state: DeviceBuffer[DType.float32]
    var field: DeviceBuffer[DType.float32]
    var matched: DeviceBuffer[DType.float32]
    var mask: DeviceBuffer[DType.uint8]
    var distance: DeviceBuffer[DType.int16]
    var displacement: DeviceBuffer[DType.float32]
    var cascade_stats: DeviceBuffer[DType.float32]
    var block_lows: DeviceBuffer[DType.float32]
    var lows: DeviceBuffer[DType.float32]
    var dry: DeviceBuffer[DType.int32]
    var cutoffs: DeviceBuffer[DType.float32]
    var keys0: DeviceBuffer[DType.uint32]
    var keys1: DeviceBuffer[DType.uint32]
    var tile_hist: DeviceBuffer[DType.uint32]
    var indices0: DeviceBuffer[DType.int32]
    var indices1: DeviceBuffer[DType.int32]
    var readback: CachedResult
    var host_filters: List[Float32]
    var host_params: List[Float32]
    var host_initial: List[Float32]
    var host_rng_state: List[UInt32]
    var host_rng_position: List[Int32]
    var host_eps: List[Float32]
    var eps_gpu: DeviceBuffer[DType.float32]

    def __init__(
        out self, members: Int, leads: Int, workers: Int,
        gpu_rng: Bool,
    ) raises:
        var dummy = F64Ptr.unsafe_dangling()
        self.gpu = GpuNoise[Self.SIZE](dummy, dummy, members, workers, False, not gpu_rng)
        self.gpu_model = Optional[GpuModel[Self.SIZE]]()
        self.initial_gpu = self.gpu.context.enqueue_create_buffer[DType.float32](2 * (2 * LEVELS + 1) * Self.PIXELS)
        self.params_gpu = self.gpu.context.enqueue_create_buffer[DType.float32](Self.PARAM_EPS + 4 * members)
        self.rng_state_gpu = self.gpu.context.enqueue_create_buffer[DType.uint32](members * 624)
        self.motion_state_gpu = self.gpu.context.enqueue_create_buffer[DType.uint32](624)
        self.rng_position_gpu = self.gpu.context.enqueue_create_buffer[DType.int32](members)
        self.state = self.gpu.context.enqueue_create_buffer[DType.float32](2 * members * 2 * LEVELS * Self.PIXELS)
        self.field = self.gpu.context.enqueue_create_buffer[DType.float32](2 * members * Self.PIXELS)
        self.matched = self.gpu.context.enqueue_create_buffer[DType.float32](2 * members * Self.PIXELS)
        self.mask = self.gpu.context.enqueue_create_buffer[DType.uint8](members * Self.PIXELS)
        self.distance = self.gpu.context.enqueue_create_buffer[DType.int16](members * Self.PIXELS)
        self.displacement = self.gpu.context.enqueue_create_buffer[DType.float32](4 * members * Self.PIXELS)
        self.cascade_stats = self.gpu.context.enqueue_create_buffer[DType.float32](4 * members * LEVELS)
        self.block_lows = self.gpu.context.enqueue_create_buffer[DType.float32](2 * members * (Self.PIXELS // 256))
        self.lows = self.gpu.context.enqueue_create_buffer[DType.float32](2 * members)
        self.dry = self.gpu.context.enqueue_create_buffer[DType.int32](members)
        self.cutoffs = self.gpu.context.enqueue_create_buffer[DType.float32](2 * members)
        self.keys0 = self.gpu.context.enqueue_create_buffer[DType.uint32](members * Self.PIXELS)
        self.keys1 = self.gpu.context.enqueue_create_buffer[DType.uint32](members * Self.PIXELS)
        self.tile_hist = self.gpu.context.enqueue_create_buffer[DType.uint32](members * (Self.PIXELS // 1024) * 256)
        self.indices0 = self.gpu.context.enqueue_create_buffer[DType.int32](members * Self.PIXELS)
        self.indices1 = self.gpu.context.enqueue_create_buffer[DType.int32](members * Self.PIXELS)
        self.readback = CachedResult(self.gpu.context, 2 * members * leads * Self.PIXELS)
        self.host_filters = List[Float32](length=2 * LEVELS * Self.PIXELS, fill=0)
        self.host_params = List[Float32](length=Self.PARAM_EPS + 4 * members, fill=0)
        self.host_initial = List[Float32](length=2 * (2 * LEVELS + 1) * Self.PIXELS, fill=0)
        self.host_rng_state = List[UInt32](length=members * 624, fill=0)
        self.host_rng_position = List[Int32](length=members, fill=0)
        self.host_eps = List[Float32](length=4 * members, fill=0)
        self.eps_gpu = self.gpu.context.enqueue_create_buffer[DType.float32](4 * members)


def destroy_gpu_workspace[SIZE: Int](raw: Pointer[NoneType, MutUntrackedOrigin]):
    var p = raw.unsafe_bitcast[Optional[GpuResidentWorkspace[SIZE]]]()
    p[] = None
    p.unsafe_free()


@export
def steps_resident_model_probe(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, velocity_float32: Int32) abi("C"):
    steps_gpu_model_probe(input, velocity, output, velocity_float32)


def forecast_resident[SIZE: Int, GPU_RNG: Bool, GPU_MODEL: Bool = False, GPU_SEED: Bool = False](input: F64Ptr, velocity: F64Ptr, output: F64Ptr, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32, options: RuntimeOptions = RuntimeOptions()) -> Int32:
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime FREQUENCIES = SIZE * (SIZE // 2 + 1)
    comptime PARAM_EPS = 60 + 10 * PIXELS
    comptime FLAGS = (Int(GPU_RNG) << 0) | (Int(GPU_MODEL) << 1) | (Int(GPU_SEED) << 2)
    if members < 1 or members > 4096 or leads < 1 or leads > 288 or workers < 1 or velocity_float32 < 0 or velocity_float32 > 1:
        return 1
    var echoes = 0
    for i in range(3 * PIXELS):
        if not isfinite(input[unsafe_offset=i]):
            return 2
        echoes += Int(input[unsafe_offset=i] >= options.precip_thr)
    for i in range(2 * PIXELS):
        if not isfinite(velocity[unsafe_offset=i]):
            return 2
    if echoes < 16:
        return forecast_native[SIZE](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    try:
        initialize_runtime()
        var timer = StageTimer()
        var raw_ws = external_call["mojosteps_gpu_cache_get", Optional[Pointer[NoneType, MutUntrackedOrigin]]](Int32(SIZE), Int32(members), Int32(leads), Int32(FLAGS))
        var ws_ptr: Pointer[Optional[GpuResidentWorkspace[SIZE]], MutUntrackedOrigin]
        if not raw_ws:
            ws_ptr = alloc[Optional[GpuResidentWorkspace[SIZE]]](1)
            ws_ptr.unsafe_write(Optional(GpuResidentWorkspace[SIZE](members, leads, workers, GPU_RNG)))
            external_call["mojosteps_gpu_cache_set", NoneType](
                Int32(SIZE), Int32(members), Int32(leads), Int32(FLAGS),
                ws_ptr.unsafe_bitcast[NoneType](),
                destroy_gpu_workspace[SIZE],
            )
        else:
            ws_ptr = raw_ws.value().unsafe_bitcast[Optional[GpuResidentWorkspace[SIZE]]]()
        ref ws = ws_ptr[].value()
        ref gpu = ws.gpu

        var model = Optional[Model[SIZE]]()
        var rngs = List[MT19937]()
        var rng_state = List[UInt32]()
        var rng_position = List[Int32]()
        if not GPU_MODEL:
            model = Optional[Model[SIZE]](Model[SIZE](input, velocity, velocity_float32 != 0, workers))
            for i in range(LEVELS):
                if not isfinite(model.value().deviations[i]) or model.value().deviations[i] <= 0:
                    return 2
            for i in range(3 * LEVELS):
                if not isfinite(model.value().coefficients[i]):
                    return 2
            var cf_ptr = data(model.value().combined_filters)
            var hf_ptr = ws.host_filters.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            def pack_filter_level(level: Int) {imm}:
                var src_base = level * FREQUENCIES
                var dst_base = level * PIXELS
                for y in range(N):
                    var sy_neg = (N - y) % N
                    for x in range(N):
                        var sy = y
                        var sx = x
                        if x > N // 2:
                            sy = sy_neg
                            sx = N - x
                        var value = cf_ptr[unsafe_offset=src_base + sy * (N // 2 + 1) + sx]
                        var high = Float32(value)
                        var index = 2 * (dst_base + y * N + x)
                        hf_ptr[unsafe_offset=index] = high
                        hf_ptr[unsafe_offset=index + 1] = Float32(value - Float64(high))
            parallelize(pack_filter_level, LEVELS, min(workers, LEVELS))
            gpu.filters.enqueue_copy_from(ws.host_filters)

            var hp = ws.host_params.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            pack_slice(hp, data(model.value().means), LEVELS)
            pack_slice(hp + 12, data(model.value().deviations), LEVELS)
            pack_slice(hp + 24, data(model.value().coefficients), 3 * LEVELS)
            var target_ptr = data(model.value().target)
            var dir_ptr = data(model.value().direction)
            var init_ptr = data(model.value().initial)
            var hi_ptr = ws.host_initial.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            def pack_arrays(task: Int) {imm}:
                if task == 0:
                    pack_slice(hp + 60, target_ptr, PIXELS)
                elif task == 1:
                    pack_slice(hp + 60 + 2 * PIXELS, dir_ptr, 2 * PIXELS)
                elif task == 2:
                    pack_slice(hp + 60 + 6 * PIXELS, velocity, 2 * PIXELS)
                elif task < 3 + 2 * LEVELS:
                    var lvl = task - 3
                    pack_slice(hi_ptr + 2 * lvl * PIXELS, init_ptr + lvl * PIXELS, PIXELS)
                else:
                    pack_slice(hi_ptr + 2 * 2 * LEVELS * PIXELS, input + 2 * PIXELS, PIXELS)
            parallelize(pack_arrays, 4 + 2 * LEVELS, min(workers, 4 + 2 * LEVELS))
            ws.initial_gpu.enqueue_copy_from(ws.host_initial)

        if not GPU_SEED:
            var hp = ws.host_params.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            var next_seed = seed
            for m in range(members):
                var rng = MT19937(next_seed)
                next_seed = rng.below(UInt32(1000000000))
                var motion = MT19937(next_seed)
                next_seed = motion.below(UInt32(1000000000))
                var e0 = motion.laplace()
                var e1 = motion.laplace()
                var h0 = Float32(e0)
                var h1 = Float32(e1)
                hp[unsafe_offset=PARAM_EPS + 4 * m] = h0
                hp[unsafe_offset=PARAM_EPS + 4 * m + 1] = Float32(e0 - Float64(h0))
                hp[unsafe_offset=PARAM_EPS + 4 * m + 2] = h1
                hp[unsafe_offset=PARAM_EPS + 4 * m + 3] = Float32(e1 - Float64(h1))
                for i in range(624):
                    rng_state.append(rng.state[i])
                rng_position.append(Int32(rng.position))
                rngs.append(rng^)

        if not GPU_MODEL or not GPU_SEED:
            ws.params_gpu.enqueue_copy_from(ws.host_params)

        if GPU_MODEL:
            if not ws.gpu_model:
                ws.gpu_model = Optional[GpuModel[SIZE]](GpuModel[SIZE](gpu, input, velocity, ws.initial_gpu, ws.params_gpu, velocity_float32))
            else:
                ws.gpu_model.value().fit_existing(gpu.context, gpu.forward_twiddles, gpu.inverse_twiddles, gpu.filters, input, velocity, ws.initial_gpu, ws.params_gpu, velocity_float32)
            if not ws.gpu_model.value().valid:
                return 2

        if GPU_SEED:
            # Fast CPU MT19937 seeding (~0.15ms vs ~35ms on 1 GPU thread), then upload 240 KiB.
            var hrs = ws.host_rng_state.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            var hrp = ws.host_rng_position.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            var heps = ws.host_eps.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            var next_seed = seed
            for m in range(members):
                var rng = MT19937(next_seed)
                next_seed = rng.below(UInt32(1000000000))
                var motion = MT19937(next_seed)
                next_seed = motion.below(UInt32(1000000000))
                var e0 = motion.laplace()
                var e1 = motion.laplace()
                var h0 = Float32(e0)
                var h1 = Float32(e1)
                heps[unsafe_offset=4 * m] = h0
                heps[unsafe_offset=4 * m + 1] = Float32(e0 - Float64(h0))
                heps[unsafe_offset=4 * m + 2] = h1
                heps[unsafe_offset=4 * m + 3] = Float32(e1 - Float64(h1))
                var rs = rng.state.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                for i in range(624):
                    hrs[unsafe_offset=m * 624 + i] = rs[unsafe_offset=i]
                hrp[unsafe_offset=m] = Int32(rng.position)
            ws.rng_state_gpu.enqueue_copy_from(ws.host_rng_state)
            ws.rng_position_gpu.enqueue_copy_from(ws.host_rng_position)
            ws.eps_gpu.enqueue_copy_from(ws.host_eps)
            gpu.context.enqueue_function[copy_eps[SIZE]](ws.eps_gpu, ws.params_gpu, Int32(members), grid_dim=(4 * members + 255) // 256, block_dim=256)
        else:
            ws.rng_state_gpu.enqueue_copy_from(rng_state)
            ws.rng_position_gpu.enqueue_copy_from(rng_position)

        var cached = ws.readback.pointer
        gpu.context.enqueue_function[initialize_members_paired[SIZE]](ws.initial_gpu, ws.state, ws.field, Int32(members), grid_dim=(members * LEVELS * PIXELS + 255) // 256, block_dim=256)
        gpu.context.enqueue_function[mask_rows_coalesced_i16[SIZE]](ws.field, ws.distance, Float32(options.precip_thr), Float32(options.precip_thr - Float64(Float32(options.precip_thr))), grid_dim=members * (N // 16), block_dim=256)
        gpu.context.enqueue_function[mask_columns_u8[SIZE]](ws.distance, ws.mask, Int32(options.mask_radius()), grid_dim=members * N // 64, block_dim=64)
        var rp = rngs.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var host_input = gpu.host_input.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var total = members * PIXELS
        var inv_vel_scale = 1.0 / options.velocity_scale()
        timer.mark(gpu.context, 0)
        var paired_fwd = GPU_RNG and (members % 2 == 0)
        for lead in range(leads):
            if GPU_RNG:
                if paired_fwd:
                    gpu.context.enqueue_function[generate_normals[SIZE, True]](ws.rng_state_gpu, ws.rng_position_gpu, gpu.input, grid_dim=members, block_dim=256)
                else:
                    gpu.context.enqueue_function[generate_normals[SIZE, False]](ws.rng_state_gpu, ws.rng_position_gpu, gpu.input, grid_dim=members, block_dim=256)
            else:
                gpu.context.synchronize()
                def white(m: Int) {imm}:
                    for p in range(PIXELS):
                        var value = rp[unsafe_offset=m].normal()
                        var high = Float32(value)
                        var i = m * PIXELS + p
                        host_input[unsafe_offset=4 * i] = high
                        host_input[unsafe_offset=4 * i + 1] = Float32(value - Float64(high))
                        host_input[unsafe_offset=4 * i + 2] = 0
                        host_input[unsafe_offset=4 * i + 3] = 0
                parallelize(white, members, min(workers, members))
                gpu.input.enqueue_copy_from(gpu.host_input)
            timer.mark(gpu.context, 1)
            if paired_fwd:
                enqueue_fft_2d[SIZE, False](gpu.context, gpu.input, gpu.noise_row, gpu.spectrum, gpu.forward_twiddles, members // 2)
            else:
                enqueue_fft_2d[SIZE, False](gpu.context, gpu.input, gpu.noise_row, gpu.spectrum, gpu.forward_twiddles, members)
            timer.mark(gpu.context, 2)
            comptime PAIRS = LEVELS // 2
            if paired_fwd:
                gpu.context.enqueue_function[apply_filters_paired_members_2x3[SIZE]](gpu.spectrum, gpu.filters, gpu.frequency, Int32(total // 2), grid_dim=(total // 2 + 255) // 256, block_dim=256)
            else:
                gpu.context.enqueue_function[apply_filters_paired[SIZE]](gpu.spectrum, gpu.filters, gpu.frequency, Int32(total * PAIRS), grid_dim=(total * PAIRS + 255) // 256, block_dim=256)
            timer.mark(gpu.context, 3)
            enqueue_fft_2d[SIZE, True](gpu.context, gpu.frequency, gpu.cascade_row, gpu.cascades, gpu.inverse_twiddles, members * PAIRS)
            timer.mark(gpu.context, 4)
            gpu.context.enqueue_function[cascade_stats_paired[SIZE]](gpu.cascades, ws.cascade_stats, grid_dim=members * LEVELS, block_dim=256)
            timer.mark(gpu.context, 5)
            if lead + 1 < leads:
                gpu.context.enqueue_function[evolve_paired[SIZE, True]](ws.state, gpu.cascades, ws.cascade_stats, ws.params_gpu, ws.field, ws.block_lows, Int32(lead), Int32(members), grid_dim=(total + 255) // 256, block_dim=256)
            else:
                gpu.context.enqueue_function[evolve_paired[SIZE, False]](ws.state, gpu.cascades, ws.cascade_stats, ws.params_gpu, ws.field, ws.block_lows, Int32(lead), Int32(members), grid_dim=(total + 255) // 256, block_dim=256)
            gpu.context.enqueue_function[field_minimum_from_blocks[SIZE]](ws.block_lows, ws.lows, ws.dry, grid_dim=members, block_dim=256)
            gpu.context.enqueue_function[apply_mask_compact_wet_u8[SIZE]](ws.field, ws.mask, ws.lows, ws.params_gpu, ws.dry, ws.keys0, ws.indices0, ws.matched, Int32(members), grid_dim=(total + 255) // 256, block_dim=256)
            timer.mark(gpu.context, 6)
            comptime for rpass in range(4):
                comptime shift = UInt32(rpass * 8)
                comptime if rpass % 2 == 0:
                    gpu.context.enqueue_function[radix_hist_wet[SIZE]](ws.keys0, ws.dry, ws.tile_hist, shift, grid_dim=total // 1024, block_dim=256)
                    gpu.context.enqueue_function[radix_scan_tiles_wet[SIZE]](ws.dry, ws.tile_hist, grid_dim=members, block_dim=256)
                    gpu.context.enqueue_function[radix_scatter_wet[SIZE]](ws.keys0, ws.indices0, ws.dry, ws.keys1, ws.indices1, ws.tile_hist, shift, grid_dim=total // 1024, block_dim=256)
                else:
                    gpu.context.enqueue_function[radix_hist_wet[SIZE]](ws.keys1, ws.dry, ws.tile_hist, shift, grid_dim=total // 1024, block_dim=256)
                    gpu.context.enqueue_function[radix_scan_tiles_wet[SIZE]](ws.dry, ws.tile_hist, grid_dim=members, block_dim=256)
                    gpu.context.enqueue_function[radix_scatter_wet[SIZE]](ws.keys1, ws.indices1, ws.dry, ws.keys0, ws.indices0, ws.tile_hist, shift, grid_dim=total // 1024, block_dim=256)
            gpu.context.enqueue_function[radix_fixup_ties_wet[SIZE]](ws.field, ws.keys0, ws.indices0, ws.dry, Int32(total), grid_dim=(total + 255) // 256, block_dim=256)
            timer.mark(gpu.context, 7)
            gpu.context.enqueue_function[prepare_cdf_wet[SIZE]](ws.dry, ws.params_gpu, ws.cutoffs, Int32(members), grid_dim=(members + 127) // 128, block_dim=128)
            gpu.context.enqueue_function[apply_cdf_wet[SIZE]](ws.indices0, ws.dry, ws.params_gpu, ws.cutoffs, ws.matched, Int32(members), grid_dim=(total + 255) // 256, block_dim=256)
            timer.mark(gpu.context, 8)
            if lead + 1 < leads:
                gpu.context.enqueue_function[mask_rows_coalesced_i16[SIZE]](ws.matched, ws.distance, Float32(options.precip_thr), Float32(options.precip_thr - Float64(Float32(options.precip_thr))), grid_dim=members * (N // 16), block_dim=256)
                gpu.context.enqueue_function[mask_columns_u8[SIZE]](ws.distance, ws.mask, Int32(options.mask_radius()), grid_dim=members * N // 64, block_dim=64)
            timer.mark(gpu.context, 9)
            var minutes = Float64(lead + 1) * options.timestep
            var along = (10.88 * pow(minutes, 0.23) - 7.68) * inv_vel_scale
            var across = (5.76 * pow(minutes, 0.31) - 2.72) * inv_vel_scale
            var ah = Float32(along)
            var ch = Float32(across)
            gpu.context.enqueue_function[advection_fused[SIZE]](ws.matched, ws.params_gpu, ws.displacement, ws.readback.buffer, ah, Float32(along - Float64(ah)), ch, Float32(across - Float64(ch)), Int32(lead), Int32(leads), Int32(members), grid_dim=(total + 255) // 256, block_dim=256)
            timer.mark(gpu.context, 10)
        gpu.context.synchronize()
        def unpack(m: Int) {imm}:
            var base = m * leads * PIXELS
            var count = leads * PIXELS
            var p = 0
            while p <= count - 4:
                var i = base + p
                var a = cached.unsafe_load[width=8](2 * i)
                var hi = SIMD[DType.float64, 4](Float64(a[0]), Float64(a[2]), Float64(a[4]), Float64(a[6]))
                var lo = SIMD[DType.float64, 4](Float64(a[1]), Float64(a[3]), Float64(a[5]), Float64(a[7]))
                output.unsafe_store[width=4](i, hi + lo)
                p += 4
            while p < count:
                var i = base + p
                output[unsafe_offset=i] = Float64(cached[unsafe_offset=2 * i]) + Float64(cached[unsafe_offset=2 * i + 1])
                p += 1
        parallelize(unpack, members, min(members, workers))
        timer.mark(gpu.context, 11)
        timer.report()
        _ = model
        _ = rng_state
        _ = rng_position
        _ = rngs
        return 0
    except error:
        print("GPU-resident forecast failed:", error)
        return 3


@export
def steps_forecast_gpu_resident(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32) abi("C") -> Int32:
    return forecast_resident[192, False](input, velocity, output, members, leads, seed, workers, velocity_float32)


@export
def steps_forecast_gpu_rng(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32) abi("C") -> Int32:
    return forecast_resident[192, True](input, velocity, output, members, leads, seed, workers, velocity_float32)


@export
def steps_forecast_gpu_all(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32) abi("C") -> Int32:
    return forecast_resident[192, True, True, True](input, velocity, output, members, leads, seed, workers, velocity_float32)


@export
def steps_all_model_probe(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, velocity_float32: Int32) abi("C"):
    try:
        initialize_runtime()
        var gpu = GpuNoise[192](input, input, 1, 1, False)
        var initial = gpu.context.enqueue_create_buffer[DType.float32](2 * (2 * LEVELS + 1) * PIXELS)
        var params = gpu.context.enqueue_create_buffer[DType.float32](PARAM_EPS)
        var model = GpuModel[192](gpu, input, velocity, initial, params, velocity_float32)
        with params.map_to_host() as host:
            for i in range(30):
                output[unsafe_offset=i] = Float64(host[2*i]) + Float64(host[2*i+1])
        with gpu.filters.map_to_host() as host:
            for y in range(N):
                for x in range(N//2+1):
                    var value = 0.0
                    for level in range(LEVELS):
                        var i = 2 * (level * PIXELS + y*N+x)
                        value += Float64(host[i]) + Float64(host[i+1])
                    output[unsafe_offset=30+y*(N//2+1)+x] = value
        _ = model
        _ = gpu
    except error:
        print("GPU model probe failed:", error)


@export
def steps_forecast_gpu_model(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32) abi("C") -> Int32:
    return forecast_resident[192, True, True, False](input, velocity, output, members, leads, seed, workers, velocity_float32)


@export
def steps_gpu_seed_probe(seed: UInt32, members: Int, output: F64Ptr) abi("C"):
    try:
        initialize_runtime()
        var ctx = DeviceContext()
        var states = ctx.enqueue_create_buffer[DType.uint32](members * 624)
        var motion = ctx.enqueue_create_buffer[DType.uint32](624)
        var positions = ctx.enqueue_create_buffer[DType.int32](members)
        var params = ctx.enqueue_create_buffer[DType.float32](PARAM_EPS + 4 * members)
        ctx.enqueue_function[initialize_random[192]](states, motion, positions, params, seed, Int32(members), grid_dim=1, block_dim=1)
        with positions.map_to_host() as host:
            for m in range(members):
                output[unsafe_offset=m*627] = Float64(host[m])
        with params.map_to_host() as host:
            for m in range(members):
                for k in range(2):
                    var i = PARAM_EPS + 4*m+2*k
                    output[unsafe_offset=m*627+1+k] = Float64(host[i]) + Float64(host[i+1])
        with states.map_to_host() as host:
            for m in range(members):
                for k in range(624):
                    output[unsafe_offset=m*627+3+k] = Float64(host[m*624+k])
    except error:
        print("seed probe:", error)


@export
def steps_gpu_initial_probe(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, v32: Int32, backend: Int32) abi("C"):
    from native_fields import align
    if backend == 0:
        var model = Model[192](input, velocity, v32 != 0)
        for i in range(2 * LEVELS * PIXELS):
            output[unsafe_offset=i] = model.initial[i]
        for i in range(2 * PIXELS):
            output[unsafe_offset=2 * LEVELS * PIXELS+i] = model.direction[i]
        align[192](input, velocity, 2, output + (2*LEVELS+2)*PIXELS, v32 != 0)
        align[192](input + PIXELS, velocity, 1, output + (2*LEVELS+3)*PIXELS, v32 != 0)
        for i in range(PIXELS):
            output[unsafe_offset=(2*LEVELS+4)*PIXELS+i] = input[unsafe_offset=2*PIXELS+i]
        _ = model
    else:
        try:
            initialize_runtime()
            var gpu = GpuNoise[192](input, input, 1, 1, False)
            var initial = gpu.context.enqueue_create_buffer[DType.float32](2 * (2 * LEVELS + 1) * PIXELS)
            var params = gpu.context.enqueue_create_buffer[DType.float32](PARAM_EPS)
            var model = GpuModel[192](gpu, input, velocity, initial, params, v32)
            with initial.map_to_host() as host:
                for i in range(2 * LEVELS * PIXELS):
                    output[unsafe_offset=i] = Float64(host[2*i]) + Float64(host[2*i+1])
            with params.map_to_host() as host:
                for i in range(2 * PIXELS):
                    var j = PARAM_DIRECTION + 2*i
                    output[unsafe_offset=2*LEVELS*PIXELS+i] = Float64(host[j]) + Float64(host[j+1])
            with model.aligned.map_to_host() as host:
                for i in range(3*PIXELS):
                    output[unsafe_offset=(2*LEVELS+2)*PIXELS+i] = Float64(host[2*i]) + Float64(host[2*i+1])
            _ = model
            _ = gpu
        except error:
            print("initial probe:", error)


@export
def steps_gpu_fields_probe(input: F64Ptr, target: F64Ptr, output: F64Ptr) abi("C") -> Int32:
    try:
        initialize_runtime()
        var ctx = DeviceContext()
        var host_field = List[Float32]()
        var host_params = List[Float32](length=PARAM_TARGET, fill=0)
        pack(host_field, input, PIXELS)
        pack(host_params, target, PIXELS)
        var field = ctx.enqueue_create_buffer[DType.float32](2 * PIXELS)
        var params = ctx.enqueue_create_buffer[DType.float32](len(host_params))
        field.enqueue_copy_from(host_field)
        params.enqueue_copy_from(host_params)
        var lows = ctx.enqueue_create_buffer[DType.float32](2)
        var dry = ctx.enqueue_create_buffer[DType.int32](1)
        var k0 = ctx.enqueue_create_buffer[DType.float32](2*PIXELS)
        var k1 = ctx.enqueue_create_buffer[DType.float32](2*PIXELS)
        var i0 = ctx.enqueue_create_buffer[DType.int32](PIXELS)
        var i1 = ctx.enqueue_create_buffer[DType.int32](PIXELS)
        var matched = ctx.enqueue_create_buffer[DType.float32](2*PIXELS)
        var distance = ctx.enqueue_create_buffer[DType.int32](PIXELS)
        var mask = ctx.enqueue_create_buffer[DType.float32](2*PIXELS)
        ctx.enqueue_function[field_minimum[192]](field, lows, grid_dim=1, block_dim=256)
        ctx.enqueue_function[count_dry[192]](field, lows, dry, grid_dim=1, block_dim=256)
        ctx.enqueue_function[local_sort[192]](field, k0, i0, grid_dim=PIXELS//1024, block_dim=256)
        comptime for stage in range(MERGE_PASSES):
            if stage % 2 == 0:
                ctx.enqueue_function[merge_sorted_tiles[192]](k0, i0, k1, i1, Int32(1024 << stage), Int32(PIXELS), grid_dim=PIXELS//1024, block_dim=256)
            else:
                ctx.enqueue_function[merge_sorted_tiles[192]](k1, i1, k0, i0, Int32(1024 << stage), Int32(PIXELS), grid_dim=PIXELS//1024, block_dim=256)
        var cutoffs = ctx.enqueue_create_buffer[DType.float32](2)
        ctx.enqueue_function[prepare_cdf[192]](dry, params, cutoffs, Int32(1), grid_dim=1, block_dim=128)
        ctx.enqueue_function[apply_cdf[192]](k0, i0, lows, params, cutoffs, matched, Int32(1), grid_dim=PIXELS//256, block_dim=256)
        ctx.enqueue_function[mask_rows[192]](field, distance, Float32(10), Float32(0), grid_dim=N//64, block_dim=64)
        ctx.enqueue_function[mask_columns[192]](distance, mask, Int32(4), grid_dim=N//64, block_dim=64)
        with matched.map_to_host() as host:
            for i in range(PIXELS):
                output[unsafe_offset=i] = Float64(host[2*i]) + Float64(host[2*i+1])
        with mask.map_to_host() as host:
            for i in range(PIXELS):
                output[unsafe_offset=PIXELS+i] = Float64(host[2*i]) + Float64(host[2*i+1])
        _ = host_field
        _ = host_params
        return 0
    except error:
        print("field probe:", error)
        return 3


@export
def steps_forecast_gpu_v2(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, size: Int, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32, kmperpixel: Float64, timestep: Float64, precip_thr: Float64, norain_thr: Float64) abi("C") -> Int32:
    var options = RuntimeOptions(kmperpixel, timestep, precip_thr, norain_thr)
    if not options.valid():
        return 1
    if size == 64:
        return forecast_resident[64, True, True, True](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 128:
        return forecast_resident[128, True, True, True](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 192:
        return forecast_resident[192, True, True, True](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    # Large-grid CDF ranks need the reference-compatible float64 CPU fit.
    if size == 256:
        return forecast_resident[256, True, False, True](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 512:
        return forecast_resident[512, True, False, True](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    return 1


def sort_probe[SIZE: Int](input: F64Ptr, output: F64Ptr, members: Int) raises:
    comptime PIXELS = SIZE * SIZE
    comptime PASSES = merge_passes(PIXELS)
    var context = DeviceContext()
    var host = List[Float32]()
    pack(host, input, members * PIXELS)
    var field = context.enqueue_create_buffer[DType.float32](2 * members * PIXELS)
    field.enqueue_copy_from(host)
    var k0 = context.enqueue_create_buffer[DType.float32](2 * members * PIXELS)
    var k1 = context.enqueue_create_buffer[DType.float32](2 * members * PIXELS)
    var i0 = context.enqueue_create_buffer[DType.int32](members * PIXELS)
    var i1 = context.enqueue_create_buffer[DType.int32](members * PIXELS)
    context.enqueue_function[local_sort[SIZE]](field, k0, i0, grid_dim=members * PIXELS // 1024, block_dim=256)
    comptime for stage in range(PASSES):
        if stage % 2 == 0:
            context.enqueue_function[merge_sorted_tiles[SIZE]](k0, i0, k1, i1, Int32(1024 << stage), Int32(members * PIXELS), grid_dim=members * PIXELS // 1024, block_dim=256)
        else:
            context.enqueue_function[merge_sorted_tiles[SIZE]](k1, i1, k0, i0, Int32(1024 << stage), Int32(members * PIXELS), grid_dim=members * PIXELS // 1024, block_dim=256)
    with k0.map_to_host() as keys:
        for i in range(members * PIXELS):
            output[unsafe_offset=i] = Float64(keys[2 * i]) + Float64(keys[2 * i + 1])
    with i0.map_to_host() as indices:
        for i in range(members * PIXELS):
            output[unsafe_offset=members * PIXELS + i] = Float64(indices[i])
    _ = host


@export
def steps_gpu_sort_probe(input: F64Ptr, output: F64Ptr, size: Int, members: Int) abi("C") -> Int32:
    try:
        initialize_runtime()
        if members < 1 or members > 4096:
            return 1
        if size == 64:
            sort_probe[64](input, output, members)
        elif size == 128:
            sort_probe[128](input, output, members)
        elif size == 192:
            sort_probe[192](input, output, members)
        elif size == 256:
            sort_probe[256](input, output, members)
        elif size == 512:
            sort_probe[512](input, output, members)
        else:
            return 1
        return 0
    except error:
        print("sort probe:", error)
        return 3
