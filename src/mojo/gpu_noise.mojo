# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""Batched native GPU FFTs and cascade normalization with cached host output."""

from native_config import RuntimeOptions, merge_passes
from std.runtime import initialize_runtime
from std.time import perf_counter_ns
from std.math import cos, sin, sqrt
from max.algorithm import parallelize
from max.gpu import global_idx, block_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from native_fft import FFT, F64Ptr, N, PIXELS, FREQUENCIES, data
from native_fields import normalize
from native_core import Model, decompose, LEVELS
from std.ffi import external_call
from std.memory import unsafe_stack_allocation, Pointer
from gpu_fft import D2, C4, dd_add, dd_mul, load_complex, fft_axis, enqueue_fft_2d

comptime F32Ptr = Pointer[Float32, MutUntrackedOrigin]


def release_buffer(var buffer: DeviceBuffer[DType.float32]):
    pass


@inline(.always)
def dd_div(a: D2, b: D2) -> D2:
    var first = a[0] / b[0]
    var remainder = dd_add(a, -dd_mul(b, D2(first, 0)))
    var second = (remainder[0] + remainder[1]) / b[0]
    return dd_add(D2(first, 0), D2(second, 0))


def normalize_cascades[SIZE: Int = 192](source: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin]):
    comptime PIXELS = SIZE * SIZE
    comptime INV = Float64(1) / Float64(PIXELS)
    comptime INVERSE = D2(Float32(INV), Float32(INV - Float64(Float32(INV))))
    var field = block_idx.x
    var thread = thread_idx.x
    var sum = D2(0)
    var squares = D2(0)
    for pixel in range(thread, PIXELS, 256):
        var value = source.load[width=2](4 * (field * PIXELS + pixel))
        sum = dd_add(sum, value)
        squares = dd_add(squares, dd_mul(value, value))
    var shared = unsafe_stack_allocation[256, C4, address_space=.SHARED]()
    shared[thread] = C4(sum[0], sum[1], squares[0], squares[1])
    barrier()
    comptime for stage in range(8):
        comptime offset = 128 >> stage
        if thread < offset:
            var a = shared[thread]
            var b = shared[thread + offset]
            var s = dd_add(D2(a[0], a[1]), D2(b[0], b[1]))
            var sq = dd_add(D2(a[2], a[3]), D2(b[2], b[3]))
            shared[thread] = C4(s[0], s[1], sq[0], sq[1])
        barrier()
    var totals = shared[0]
    var mean = dd_mul(D2(totals[0], totals[1]), INVERSE)
    var variance = dd_add(dd_mul(D2(totals[2], totals[3]), INVERSE), -dd_mul(mean, mean))
    var root = sqrt(variance[0])
    var residual = dd_add(variance, -dd_mul(D2(root, 0), D2(root, 0)))
    var deviation = dd_add(D2(root, 0), D2((residual[0] + residual[1]) / (2 * root), 0))
    for pixel in range(thread, PIXELS, 256):
        var i = field * PIXELS + pixel
        var value = source.load[width=2](4 * i)
        var normalized = dd_div(dd_add(value, -mean), deviation)
        output[2 * i] = normalized[0]
        output[2 * i + 1] = normalized[1]


def cascade_stats_paired[SIZE: Int = 192](source: MutPointer[Float32, MutAnyOrigin], stats: MutPointer[Float32, MutAnyOrigin]):
    """Compute (mean, inv_dev) per (member, level) directly from paired cascades without writing normalized."""
    comptime PIXELS = SIZE * SIZE
    comptime INV = Float64(1) / Float64(PIXELS)
    comptime INVERSE = D2(Float32(INV), Float32(INV - Float64(Float32(INV))))
    var field = block_idx.x
    var member = field // LEVELS
    var level = field % LEVELS
    var pair = level // 2
    var comp = (level & 1) * 2
    var src_base = (member * (LEVELS // 2) + pair) * PIXELS
    var thread = thread_idx.x
    var sum = D2(0)
    var squares = D2(0)
    for pixel in range(thread, PIXELS, 256):
        var value = source.unsafe_load[width=2](4 * (src_base + pixel) + comp)
        sum = dd_add(sum, value)
        squares = dd_add(squares, dd_mul(value, value))
    var shared = unsafe_stack_allocation[256, C4, address_space=.SHARED]()
    shared[thread] = C4(sum[0], sum[1], squares[0], squares[1])
    barrier()
    comptime for stage in range(8):
        comptime offset = 128 >> stage
        if thread < offset:
            var a = shared[thread]
            var b = shared[thread + offset]
            var s = dd_add(D2(a[0], a[1]), D2(b[0], b[1]))
            var sq = dd_add(D2(a[2], a[3]), D2(b[2], b[3]))
            shared[thread] = C4(s[0], s[1], sq[0], sq[1])
        barrier()
    if thread == 0:
        var totals = shared[0]
        var mean = dd_mul(D2(totals[0], totals[1]), INVERSE)
        var variance = dd_add(dd_mul(D2(totals[2], totals[3]), INVERSE), -dd_mul(mean, mean))
        var root = sqrt(variance[0])
        var residual = dd_add(variance, -dd_mul(D2(root, 0), D2(root, 0)))
        var deviation = dd_add(D2(root, 0), D2((residual[0] + residual[1]) / (2 * root), 0))
        var inv_dev = dd_div(D2(1, 0), deviation)
        stats[4 * field] = mean[0]
        stats[4 * field + 1] = mean[1]
        stats[4 * field + 2] = inv_dev[0]
        stats[4 * field + 3] = inv_dev[1]


def normalize_cascades_paired[SIZE: Int = 192](source: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin]):
    comptime PIXELS = SIZE * SIZE
    comptime INV = Float64(1) / Float64(PIXELS)
    comptime INVERSE = D2(Float32(INV), Float32(INV - Float64(Float32(INV))))
    var field = block_idx.x
    var member = field // LEVELS
    var level = field % LEVELS
    var pair = level // 2
    var comp = (level & 1) * 2
    var src_base = (member * (LEVELS // 2) + pair) * PIXELS
    var thread = thread_idx.x
    var sum = D2(0)
    var squares = D2(0)
    for pixel in range(thread, PIXELS, 256):
        var value = source.unsafe_load[width=2](4 * (src_base + pixel) + comp)
        sum = dd_add(sum, value)
        squares = dd_add(squares, dd_mul(value, value))
    var shared = unsafe_stack_allocation[256, C4, address_space=.SHARED]()
    shared[thread] = C4(sum[0], sum[1], squares[0], squares[1])
    barrier()
    comptime for stage in range(8):
        comptime offset = 128 >> stage
        if thread < offset:
            var a = shared[thread]
            var b = shared[thread + offset]
            var s = dd_add(D2(a[0], a[1]), D2(b[0], b[1]))
            var sq = dd_add(D2(a[2], a[3]), D2(b[2], b[3]))
            shared[thread] = C4(s[0], s[1], sq[0], sq[1])
        barrier()
    var totals = shared[0]
    var mean = dd_mul(D2(totals[0], totals[1]), INVERSE)
    var variance = dd_add(dd_mul(D2(totals[2], totals[3]), INVERSE), -dd_mul(mean, mean))
    var root = sqrt(variance[0])
    var residual = dd_add(variance, -dd_mul(D2(root, 0), D2(root, 0)))
    var deviation = dd_add(D2(root, 0), D2((residual[0] + residual[1]) / (2 * root), 0))
    var inv_dev = dd_div(D2(1, 0), deviation)
    for pixel in range(thread, PIXELS, 256):
        var i = field * PIXELS + pixel
        var value = source.unsafe_load[width=2](4 * (src_base + pixel) + comp)
        var normalized = dd_mul(dd_add(value, -mean), inv_dev)
        output[2 * i] = normalized[0]
        output[2 * i + 1] = normalized[1]


def cascade_stats_paired_2x[SIZE: Int = 192](
    source: MutPointer[Float32, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
):
    """Compute (mean, inv_dev) for BOTH levels of a complex pair in one 128-bit read pass."""
    comptime PIXELS = SIZE * SIZE
    comptime INV = Float64(1) / Float64(PIXELS)
    comptime INVERSE = D2(Float32(INV), Float32(INV - Float64(Float32(INV))))
    var pair_idx = block_idx.x
    var src_base = pair_idx * PIXELS
    var thread = thread_idx.x
    var sr = D2(0); var qr = D2(0)
    var si = D2(0); var qi = D2(0)
    for pixel in range(thread, PIXELS, 256):
        var c = source.unsafe_load[width=4](4 * (src_base + pixel))
        var vr = D2(c[0], c[1])
        var vi = D2(c[2], c[3])
        sr = dd_add(sr, vr); qr = dd_add(qr, dd_mul(vr, vr))
        si = dd_add(si, vi); qi = dd_add(qi, dd_mul(vi, vi))
    var shared = unsafe_stack_allocation[512, C4, address_space=.SHARED]()
    shared[thread] = C4(sr[0], sr[1], qr[0], qr[1])
    shared[256 + thread] = C4(si[0], si[1], qi[0], qi[1])
    barrier()
    comptime for stage in range(8):
        comptime offset = 128 >> stage
        if thread < offset:
            var a0 = shared[thread]; var b0 = shared[thread + offset]
            var s0 = dd_add(D2(a0[0], a0[1]), D2(b0[0], b0[1]))
            var q0 = dd_add(D2(a0[2], a0[3]), D2(b0[2], b0[3]))
            shared[thread] = C4(s0[0], s0[1], q0[0], q0[1])
            var a1 = shared[256 + thread]; var b1 = shared[256 + thread + offset]
            var s1 = dd_add(D2(a1[0], a1[1]), D2(b1[0], b1[1]))
            var q1 = dd_add(D2(a1[2], a1[3]), D2(b1[2], b1[3]))
            shared[256 + thread] = C4(s1[0], s1[1], q1[0], q1[1])
        barrier()
    if thread < 2:
        var totals = shared[thread * 256]
        var mean = dd_mul(D2(totals[0], totals[1]), INVERSE)
        var variance = dd_add(dd_mul(D2(totals[2], totals[3]), INVERSE), -dd_mul(mean, mean))
        var root = sqrt(variance[0])
        var residual = dd_add(variance, -dd_mul(D2(root, 0), D2(root, 0)))
        var deviation = dd_add(D2(root, 0), D2((residual[0] + residual[1]) / (2 * root), 0))
        var inv_dev = dd_div(D2(1, 0), deviation)
        var field = pair_idx * 2 + thread
        stats.unsafe_store[width=4](4 * field, C4(mean[0], mean[1], inv_dev[0], inv_dev[1]))


def apply_filters_paired_members_2x3[SIZE: Int = 192](
    spectrum: MutPointer[Float32, MutAnyOrigin],
    filters: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin], total_half_pixels: Int32,
):
    """Unpack BOTH paired real members (2*mp, 2*mp+1) in one thread, reading spectrum & filters ONCE."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime PAIRS = LEVELS // 2
    var i = global_idx.x
    if i >= Int(total_half_pixels):
        return
    var mp = i // PIXELS
    var pixel = i % PIXELS
    var x = pixel % N
    var y = pixel // N
    var nx = (N - x) % N
    var ny = (N - y) % N
    var neg_pixel = ny * N + nx
    var zp = load_complex(spectrum, mp * PIXELS + pixel)
    var zn = load_complex(spectrum, mp * PIXELS + neg_pixel)
    var a = D2(zp[0], zp[1])
    var b = D2(zp[2], zp[3])
    var c = D2(zn[0], zn[1])
    var d = D2(zn[2], zn[3])
    var s0_e = dd_add(a, c)
    var s1_e = dd_add(b, -d)
    var sr_e = D2(0.5 * s0_e[0], 0.5 * s0_e[1])
    var si_e = D2(0.5 * s1_e[0], 0.5 * s1_e[1])
    var s0_o = dd_add(b, d)
    var s1_o = dd_add(c, -a)
    var sr_o = D2(0.5 * s0_o[0], 0.5 * s0_o[1])
    var si_o = D2(0.5 * s1_o[0], 0.5 * s1_o[1])
    var out_even = (2 * mp) * PAIRS * PIXELS + pixel
    var out_odd = (2 * mp + 1) * PAIRS * PIXELS + pixel
    comptime for pair in range(PAIRS):
        var wa = filters.unsafe_load[width=2](2 * ((2 * pair) * PIXELS + pixel))
        var wb = filters.unsafe_load[width=2](2 * ((2 * pair + 1) * PIXELS + pixel))
        var re_e = dd_add(dd_mul(wa, sr_e), -dd_mul(wb, si_e))
        var im_e = dd_add(dd_mul(wa, si_e), dd_mul(wb, sr_e))
        output.unsafe_store[width=4](4 * (out_even + pair * PIXELS), C4(re_e[0], re_e[1], im_e[0], im_e[1]))
        var re_o = dd_add(dd_mul(wa, sr_o), -dd_mul(wb, si_o))
        var im_o = dd_add(dd_mul(wa, si_o), dd_mul(wb, sr_o))
        output.unsafe_store[width=4](4 * (out_odd + pair * PIXELS), C4(re_o[0], re_o[1], im_o[0], im_o[1]))


def apply_filters_paired_members_3x[SIZE: Int = 192](
    spectrum: MutPointer[Float32, MutAnyOrigin],
    filters: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin], total_pixels: Int32,
):
    """Unpack Hermitian spectra of paired real members (2p, 2p+1) ONCE and emit all 3 level pairs."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime PAIRS = LEVELS // 2
    var i = global_idx.x
    if i >= Int(total_pixels):
        return
    var member = i // PIXELS
    var pixel = i % PIXELS
    var mp = member >> 1
    var is_odd = (member & 1) != 0
    var x = pixel % N
    var y = pixel // N
    var nx = (N - x) % N
    var ny = (N - y) % N
    var neg_pixel = ny * N + nx
    var zp = load_complex(spectrum, mp * PIXELS + pixel)
    var zn = load_complex(spectrum, mp * PIXELS + neg_pixel)
    var a = D2(zp[0], zp[1])
    var b = D2(zp[2], zp[3])
    var c = D2(zn[0], zn[1])
    var d = D2(zn[2], zn[3])
    var sr: D2
    var si: D2
    if not is_odd:
        var s0 = dd_add(a, c)
        var s1 = dd_add(b, -d)
        sr = D2(0.5 * s0[0], 0.5 * s0[1])
        si = D2(0.5 * s1[0], 0.5 * s1[1])
    else:
        var s0 = dd_add(b, d)
        var s1 = dd_add(c, -a)
        sr = D2(0.5 * s0[0], 0.5 * s0[1])
        si = D2(0.5 * s1[0], 0.5 * s1[1])
    var out_base = member * PAIRS * PIXELS + pixel
    comptime for pair in range(PAIRS):
        var wa = filters.unsafe_load[width=2](2 * ((2 * pair) * PIXELS + pixel))
        var wb = filters.unsafe_load[width=2](2 * ((2 * pair + 1) * PIXELS + pixel))
        var r = dd_add(dd_mul(wa, sr), -dd_mul(wb, si))
        var im = dd_add(dd_mul(wa, si), dd_mul(wb, sr))
        var idx = 4 * (out_base + pair * PIXELS)
        output[idx] = r[0]
        output[idx + 1] = r[1]
        output[idx + 2] = im[0]
        output[idx + 3] = im[1]


def apply_filters_paired_members[SIZE: Int = 192](
    spectrum: MutPointer[Float32, MutAnyOrigin],
    filters: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin], total_pairs: Int32,
):
    """Unpack Hermitian spectra of paired real members (2p, 2p+1) and apply paired level filters."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime PAIRS = LEVELS // 2
    var i = global_idx.x
    if i >= Int(total_pairs):
        return
    var member = i // (PAIRS * PIXELS)
    var pair = (i // PIXELS) % PAIRS
    var pixel = i % PIXELS
    var mp = member >> 1
    var is_odd = (member & 1) != 0
    var x = pixel % N
    var y = pixel // N
    var nx = (N - x) % N
    var ny = (N - y) % N
    var neg_pixel = ny * N + nx
    var zp = load_complex(spectrum, mp * PIXELS + pixel)
    var zn = load_complex(spectrum, mp * PIXELS + neg_pixel)
    var a = D2(zp[0], zp[1])
    var b = D2(zp[2], zp[3])
    var c = D2(zn[0], zn[1])
    var d = D2(zn[2], zn[3])
    var sr: D2
    var si: D2
    if not is_odd:
        var s0 = dd_add(a, c)
        var s1 = dd_add(b, -d)
        sr = D2(0.5 * s0[0], 0.5 * s0[1])
        si = D2(0.5 * s1[0], 0.5 * s1[1])
    else:
        var s0 = dd_add(b, d)
        var s1 = dd_add(c, -a)
        sr = D2(0.5 * s0[0], 0.5 * s0[1])
        si = D2(0.5 * s1[0], 0.5 * s1[1])
    var wa = filters.unsafe_load[width=2](2 * ((2 * pair) * PIXELS + pixel))
    var wb = filters.unsafe_load[width=2](2 * ((2 * pair + 1) * PIXELS + pixel))
    var r = dd_add(dd_mul(wa, sr), -dd_mul(wb, si))
    var im = dd_add(dd_mul(wa, si), dd_mul(wb, sr))
    output[4 * i] = r[0]
    output[4 * i + 1] = r[1]
    output[4 * i + 2] = im[0]
    output[4 * i + 3] = im[1]


def apply_filters_paired[SIZE: Int = 192](
    spectrum: MutPointer[Float32, MutAnyOrigin],
    filters: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin], total_pairs: Int32,
):
    comptime PIXELS = SIZE * SIZE
    comptime PAIRS = LEVELS // 2
    var i = global_idx.x
    if i >= Int(total_pairs):
        return
    var member = i // (PAIRS * PIXELS)
    var pair = (i // PIXELS) % PAIRS
    var pixel = i % PIXELS
    var value = load_complex(spectrum, member * PIXELS + pixel)
    var sr = D2(value[0], value[1])
    var si = D2(value[2], value[3])
    var wa = filters.unsafe_load[width=2](2 * ((2 * pair) * PIXELS + pixel))
    var wb = filters.unsafe_load[width=2](2 * ((2 * pair + 1) * PIXELS + pixel))
    var r = dd_add(dd_mul(wa, sr), -dd_mul(wb, si))
    var im = dd_add(dd_mul(wa, si), dd_mul(wb, sr))
    output[4 * i] = r[0]
    output[4 * i + 1] = r[1]
    output[4 * i + 2] = im[0]
    output[4 * i + 3] = im[1]


def apply_filters[SIZE: Int = 192](
    spectrum: MutPointer[Float32, MutAnyOrigin],
    filters: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin], total: Int32,
):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(total):
        return
    var member = i // (LEVELS * PIXELS)
    var level = (i // PIXELS) % LEVELS
    var pixel = i % PIXELS
    var value = load_complex(spectrum, member * PIXELS + pixel)
    var weight = filters.load[width=2](2 * (level * PIXELS + pixel))
    var r = dd_mul(D2(value[0], value[1]), weight)
    var im = dd_mul(D2(value[2], value[3]), weight)
    output[4 * i] = r[0]
    output[4 * i + 1] = r[1]
    output[4 * i + 2] = im[0]
    output[4 * i + 3] = im[1]


struct GpuNoise[SIZE: Int = 192](Movable):
    comptime N = Self.SIZE
    comptime PIXELS = Self.SIZE * Self.SIZE
    comptime FREQUENCIES = Self.SIZE * (Self.SIZE // 2 + 1)
    var context: DeviceContext
    var input: DeviceBuffer[DType.float32]
    var noise_row: DeviceBuffer[DType.float32]
    var spectrum: DeviceBuffer[DType.float32]
    var frequency: DeviceBuffer[DType.float32]
    var cascade_row: DeviceBuffer[DType.float32]
    var cascades: DeviceBuffer[DType.float32]
    var normalized: DeviceBuffer[DType.float32]
    var filters: DeviceBuffer[DType.float32]
    var forward_twiddles: DeviceBuffer[DType.float32]
    var inverse_twiddles: DeviceBuffer[DType.float32]
    var host_input: HostBuffer[DType.float32]
    var host_output: F32Ptr
    var host_mapped: Bool
    var members: Int
    var workers: Int

    def __init__(out self, noise_filter: F64Ptr, weights: F64Ptr, members: Int, workers: Int, initialize_filters: Bool = True, host_mapped: Bool = True) raises:
        comptime PAIRS = LEVELS // 2
        self.members = members
        self.workers = workers
        self.host_mapped = host_mapped
        self.context = DeviceContext()
        self.input = self.context.enqueue_create_buffer[DType.float32](4 * members * Self.PIXELS)
        self.noise_row = self.context.enqueue_create_buffer[DType.float32](4 * members * Self.PIXELS)
        self.spectrum = self.context.enqueue_create_buffer[DType.float32](4 * members * Self.PIXELS)
        self.frequency = self.context.enqueue_create_buffer[DType.float32](4 * members * PAIRS * Self.PIXELS)
        self.cascade_row = self.context.enqueue_create_buffer[DType.float32](4 * members * PAIRS * Self.PIXELS)
        self.cascades = self.context.enqueue_create_buffer[DType.float32](4 * members * PAIRS * Self.PIXELS)
        self.filters = self.context.enqueue_create_buffer[DType.float32](2 * LEVELS * Self.PIXELS)
        self.forward_twiddles = self.context.enqueue_create_buffer[DType.float32](4 * Self.N)
        self.inverse_twiddles = self.context.enqueue_create_buffer[DType.float32](4 * Self.N)
        self.host_input = self.context.enqueue_create_host_buffer[DType.float32](4 * members * Self.PIXELS if host_mapped else 4)
        var cached = F32Ptr.unsafe_dangling()
        if host_mapped:
            var bytes = 2 * members * LEVELS * Self.PIXELS * 4
            var status = external_call["posix_memalign", Int32](Pointer(to=cached), Int(16384), bytes)
            if status != 0:
                raise Error("cached GPU readback allocation failed")
            self.host_output = cached
            self.normalized = self.context.wrap_host_memory[DType.float32](cached, 2 * members * LEVELS * Self.PIXELS)
        else:
            self.host_output = cached
            self.normalized = self.context.enqueue_create_buffer[DType.float32](4)
        if initialize_filters:
            var host_filter = self.context.enqueue_create_host_buffer[DType.float32](2 * LEVELS * Self.PIXELS)
            for level in range(LEVELS):
                for y in range(Self.N):
                    for x in range(Self.N):
                        var sy = y
                        var sx = x
                        if x > Self.N // 2:
                            sy = (Self.N - y) % Self.N
                            sx = Self.N - x
                        var source = sy * (Self.N // 2 + 1) + sx
                        var value = noise_filter[unsafe_offset=source] * weights[unsafe_offset=level * Self.FREQUENCIES + source]
                        var high = Float32(value)
                        var index = 2 * (level * Self.PIXELS + y * Self.N + x)
                        host_filter[index] = high
                        host_filter[index + 1] = Float32(value - Float64(high))
            self.filters.enqueue_copy_from(host_filter)
        var forward = self.context.enqueue_create_host_buffer[DType.float32](4 * Self.N)
        var inverse = self.context.enqueue_create_host_buffer[DType.float32](4 * Self.N)
        for i in range(Self.N):
            var angle = -2.0 * 3.14159265358979323846 * Float64(i) / Float64(Self.N)
            var r = cos(angle)
            var im = sin(angle)
            var rh = Float32(r)
            var ih = Float32(im)
            forward[4 * i] = rh
            forward[4 * i + 1] = Float32(r - Float64(rh))
            forward[4 * i + 2] = ih
            forward[4 * i + 3] = Float32(im - Float64(ih))
            inverse[4 * i] = rh
            inverse[4 * i + 1] = Float32(r - Float64(rh))
            inverse[4 * i + 2] = -ih
            inverse[4 * i + 3] = -Float32(im - Float64(ih))
        self.forward_twiddles.enqueue_copy_from(forward)
        self.inverse_twiddles.enqueue_copy_from(inverse)
        self.context.synchronize()

    def __deinit__(deinit self):
        try:
            release_buffer(self.normalized^)
            self.context.synchronize()
            if self.host_mapped:
                external_call["free", NoneType](self.host_output)
        except error:
            print("GPU buffer cleanup:", error)

    def generate(mut self, white: F64Ptr, output: F64Ptr, times: F64Ptr) raises:
        var start = perf_counter_ns()
        var input = self.host_input.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        def pack(member: Int) {imm}:
            for pixel in range(Self.PIXELS):
                var i = member * Self.PIXELS + pixel
                var value = white[unsafe_offset=i]
                var high = Float32(value)
                input[unsafe_offset=4 * i] = high
                input[unsafe_offset=4 * i + 1] = Float32(value - Float64(high))
                input[unsafe_offset=4 * i + 2] = 0
                input[unsafe_offset=4 * i + 3] = 0
        parallelize(pack, self.members, min(self.members, self.workers))
        self.input.enqueue_copy_from(self.host_input)
        var packed = perf_counter_ns()
        self.context.enqueue_function[fft_axis[Self.SIZE]](self.input, self.noise_row, self.forward_twiddles, grid_dim=self.members * Self.N, block_dim=Self.N)
        self.context.enqueue_function[fft_axis[Self.SIZE]](self.noise_row, self.spectrum, self.forward_twiddles, grid_dim=self.members * Self.N, block_dim=Self.N)
        comptime PAIRS = LEVELS // 2
        var total_pairs = self.members * PAIRS * Self.PIXELS
        self.context.enqueue_function[apply_filters_paired[Self.SIZE]](self.spectrum, self.filters, self.frequency, Int32(total_pairs), grid_dim=(total_pairs + 255) // 256, block_dim=256)
        self.context.enqueue_function[fft_axis[Self.SIZE]](self.frequency, self.cascade_row, self.inverse_twiddles, grid_dim=self.members * PAIRS * Self.N, block_dim=Self.N)
        self.context.enqueue_function[fft_axis[Self.SIZE]](self.cascade_row, self.cascades, self.inverse_twiddles, grid_dim=self.members * PAIRS * Self.N, block_dim=Self.N)
        self.context.enqueue_function[normalize_cascades_paired[Self.SIZE]](self.cascades, self.normalized, grid_dim=self.members * LEVELS, block_dim=256)
        self.context.synchronize()
        var executed = perf_counter_ns()
        var results = self.host_output
        def unpack(member: Int) {imm}:
            for level in range(LEVELS):
                for pixel in range(Self.PIXELS):
                    var i = (member * LEVELS + level) * Self.PIXELS + pixel
                    output[unsafe_offset=i] = Float64(results[unsafe_offset=2 * i]) + Float64(results[unsafe_offset=2 * i + 1])
        parallelize(unpack, self.members, min(self.members, self.workers))
        var end = perf_counter_ns()
        times[unsafe_offset=0] = Float64(packed - start) * 1e-9
        times[unsafe_offset=1] = Float64(executed - packed) * 1e-9
        times[unsafe_offset=2] = Float64(end - executed) * 1e-9


@export
def steps_gpu_noise_probe(input: F64Ptr, velocity: F64Ptr, white: F64Ptr, output: F64Ptr, members: Int, workers: Int, runs: Int, times: F64Ptr) abi("C") -> Int32:
    try:
        initialize_runtime()
        var model = Model[192](input, velocity, True)
        var gpu = GpuNoise[192](data(model.noise_filter), data(model.weights), members, workers)
        print("GPU noise backend:", gpu.context.name())
        for run in range(runs):
            gpu.generate(white, output, times + run * 3)
        _ = gpu
        _ = model
        return 0
    except error:
        print(error)
        return 1


@export
def steps_cpu_noise_probe(input: F64Ptr, velocity: F64Ptr, white: F64Ptr, output: F64Ptr, members: Int, workers: Int, runs: Int, times: F64Ptr) abi("C") -> Int32:
    initialize_runtime()
    var model = Model[192](input, velocity, True)
    var filter = data(model.noise_filter)
    var weights = data(model.weights)
    def generate(member: Int) {imm}:
        var fft = FFT[192]()
        var scratch = List[Float64](length=PIXELS, fill=0)
        var means = List[Float64](length=LEVELS, fill=0)
        var deviations = List[Float64](length=LEVELS, fill=0)
        fft.forward(white + member * PIXELS)
        for i in range(FREQUENCIES):
            fft.complex[2 * i] *= filter[unsafe_offset=i]
            fft.complex[2 * i + 1] *= filter[unsafe_offset=i]
        fft.inverse()
        _ = normalize[192](data(fft.real), data(scratch))
        decompose[192](fft, data(fft.real), weights, output + member * LEVELS * PIXELS, data(means), data(deviations))
        _ = scratch
        _ = means
        _ = deviations
    for run in range(runs):
        var start = perf_counter_ns()
        parallelize(generate, members, min(members, workers))
        times[unsafe_offset=run] = Float64(perf_counter_ns() - start) * 1e-9
    _ = model
    return 0
