# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""Standalone generic STEPS forecast core. No Python imports.

The numerical method follows pySTEPS 1.21.2's spatial STEPS defaults used by
this project. PocketFFT is a native math dependency; MAX supplies CPU parallelism.
"""

from std.atomic import Atomic
from std.ffi import external_call
from std.math import sqrt, exp, log, cos, pow, isfinite
from std.memory import Pointer
from std.runtime import initialize_runtime
from std.sys import get_defined_int
from std.time import perf_counter_ns
from max.algorithm import parallelize
from native_fft import FFT, F64Ptr, N, PIXELS, FREQUENCIES, data
from native_rng import MT19937
from native_config import RuntimeOptions
from native_fields import (
    IndexPtr, U64Ptr, I32Ptr, I16Ptr, U8Ptr, sum_values, sum_sq_diff, sum_and_sumsq, normalize, normalize_into, statistics,
    minimum, align, align_row, advect, advect_interleaved, advect_perturbed, dilated_mask, dilated_mask_i32, dilated_mask_u8,
    sort_indices, probability_match, probability_match_fast, mask_and_probability_match_fast, float64_to_sortable_u64, radix_sort_pairs,
)

comptime LEVELS = 6
comptime PI = 3.141592653589793238462643383279502884
comptime CPU_PROFILE = get_defined_int["STEPS_CPU_PROFILE", 0]() != 0


def decompose[SIZE: Int = 192](
    mut fft: FFT[SIZE], source: F64Ptr, weights: F64Ptr, cascades: F64Ptr,
    means: F64Ptr, deviations: F64Ptr,
):
    comptime PIXELS = SIZE * SIZE
    comptime FREQUENCIES = SIZE * (SIZE // 2 + 1)
    fft.forward(source)
    var spectrum = List[Float64](length=2 * FREQUENCIES, fill=0)
    var sp = data(spectrum)
    var fc = data(fft.complex)
    var i = 0
    while i <= 2 * FREQUENCIES - 4:
        sp.store[width=4](i, fc.load[width=4](i))
        i += 4
    while i < 2 * FREQUENCIES:
        sp[unsafe_offset=i] = fc[unsafe_offset=i]
        i += 1
    for level in range(LEVELS):
        var wptr = weights + level * FREQUENCIES
        var k = 0
        while k <= FREQUENCIES - 2:
            var w0 = wptr[unsafe_offset=k]
            var w1 = wptr[unsafe_offset=k + 1]
            var wv = SIMD[DType.float64, 4](w0, w0, w1, w1)
            fc.store[width=4](2 * k, sp.load[width=4](2 * k) * wv)
            k += 2
        while k < FREQUENCIES:
            var w = wptr[unsafe_offset=k]
            fc[unsafe_offset=2 * k] = sp[unsafe_offset=2 * k] * w
            fc[unsafe_offset=2 * k + 1] = sp[unsafe_offset=2 * k + 1] * w
            k += 1
        fft.inverse()
        var mean, deviation = normalize_into[SIZE](data(fft.real), cascades + level * PIXELS)
        means[unsafe_offset=level] = mean
        deviations[unsafe_offset=level] = deviation
    _ = spectrum


def correlation[SIZE: Int = 192](a: F64Ptr, b: F64Ptr) -> Float64:
    comptime PIXELS = SIZE * SIZE
    var ma = sum_values(a, PIXELS) / Float64(PIXELS)
    var mb = sum_values(b, PIXELS) / Float64(PIXELS)
    # Pairwise products reduce correlation round-off amplified by CDF ranks.
    comptime if SIZE >= 256:
        var products = List[Float64](length=3 * PIXELS, fill=0)
        for i in range(PIXELS):
            var da = a[unsafe_offset=i] - ma
            var db = b[unsafe_offset=i] - mb
            products[i] = da * db
            products[PIXELS + i] = da * da
            products[2 * PIXELS + i] = db * db
        var ab = sum_values(data(products), PIXELS)
        var aa = sum_values(data(products) + PIXELS, PIXELS)
        var bb = sum_values(data(products) + 2 * PIXELS, PIXELS)
        _ = products
        return max(-1.0, min(1.0, ab / sqrt(aa) / sqrt(bb)))
    else:
        var ab = 0.0
        var aa = 0.0
        var bb = 0.0
        for i in range(PIXELS):
            var da = a[unsafe_offset=i] - ma
            var db = b[unsafe_offset=i] - mb
            ab += da * db
            aa += da * da
            bb += db * db
        return max(-1.0, min(1.0, ab / sqrt(aa) / sqrt(bb)))



struct Model[SIZE: Int = 192](Movable):
    comptime N = Self.SIZE
    comptime PIXELS = Self.SIZE * Self.SIZE
    comptime FREQUENCIES = Self.SIZE * (Self.SIZE // 2 + 1)
    var weights: List[Float64]
    var noise_filter: List[Float64]
    var combined_filters: List[Float64]
    var initial: List[Float64]
    var means: List[Float64]
    var deviations: List[Float64]
    var coefficients: List[Float64]
    var target: List[Float64]
    var target_wet: Int
    var direction: List[Float64]

    def __init__(out self, input: F64Ptr, velocity: F64Ptr, velocity32: Bool, workers: Int = 1):
        self.weights = List[Float64](length=LEVELS * Self.FREQUENCIES, fill=0)
        self.noise_filter = List[Float64](length=Self.FREQUENCIES, fill=0)
        self.combined_filters = List[Float64](length=LEVELS * Self.FREQUENCIES, fill=0)
        self.initial = List[Float64](length=2 * LEVELS * Self.PIXELS, fill=0)
        self.means = List[Float64](length=LEVELS, fill=0)
        self.deviations = List[Float64](length=LEVELS, fill=0)
        self.coefficients = List[Float64](length=LEVELS * 3, fill=0)
        self.target = List[Float64](length=Self.PIXELS, fill=0)
        self.target_wet = 0
        self.direction = List[Float64](length=2 * Self.PIXELS, fill=0)
        var q = pow(Float64(Self.N) / 2.0, 1.0 / LEVELS)
        var inv_log_q = 1.0 / log(q)
        var centers = List[Float64](length=LEVELS, fill=0)
        for level in range(LEVELS):
            var radius = (pow(q, Float64(level)) + pow(q, Float64(level + 1))) / 2.0
            centers[level] = log(radius) * inv_log_q
        var wptr = data(self.weights)
        var cptr = data(centers)
        var num_w = max(1, workers)
        if num_w > 1 and Self.N >= 192:
            def fill_weights_row(y: Int) {imm}:
                var fy = min(y, Self.N - y)
                var fy2 = fy * fy
                var row_base = y * (Self.N // 2 + 1)
                for x in range(Self.N // 2 + 1):
                    var i = row_base + x
                    var radius = sqrt(Float64(x * x + fy2))
                    var logarithm = 0.0
                    if radius > 0:
                        logarithm = log(radius) * inv_log_q
                    var total = 0.0
                    for level in range(LEVELS):
                        var difference = logarithm - cptr[unsafe_offset=level]
                        var weight = exp(-(difference * difference) * 2.0)
                        wptr[unsafe_offset=level * Self.FREQUENCIES + i] = weight
                        total += weight
                    var inv_total = 1.0 / total
                    for level in range(LEVELS):
                        wptr[unsafe_offset=level * Self.FREQUENCIES + i] *= inv_total
            parallelize(fill_weights_row, Self.N, min(num_w, Self.N))
        else:
            for y in range(Self.N):
                var fy = min(y, Self.N - y)
                var fy2 = fy * fy
                var row_base = y * (Self.N // 2 + 1)
                for x in range(Self.N // 2 + 1):
                    var i = row_base + x
                    var radius = sqrt(Float64(x * x + fy2))
                    var logarithm = 0.0
                    if radius > 0:
                        logarithm = log(radius) * inv_log_q
                    var total = 0.0
                    for level in range(LEVELS):
                        var difference = logarithm - centers[level]
                        var weight = exp(-(difference * difference) * 2.0)
                        self.weights[level * Self.FREQUENCIES + i] = weight
                        total += weight
                    var inv_total = 1.0 / total
                    for level in range(LEVELS):
                        self.weights[level * Self.FREQUENCIES + i] *= inv_total
        for level in range(LEVELS):
            self.weights[level * Self.FREQUENCIES] = Float64(level == 0)

        var aligned = List[Float64](length=3 * Self.PIXELS, fill=0)
        var aligned_ptr = data(aligned)
        var dir_ptr = data(self.direction)
        if num_w > 1 and Self.N >= 192:
            var low0 = minimum[Self.SIZE](input)
            var low1 = minimum[Self.SIZE](input + Self.PIXELS)
            def align_row_task(task: Int) {imm}:
                var y = task % Self.N
                var kind = task // Self.N
                if kind == 0:
                    align_row[Self.SIZE](input, velocity, 2, aligned_ptr, low0, y, velocity32)
                elif kind == 1:
                    align_row[Self.SIZE](input + Self.PIXELS, velocity, 1, aligned_ptr + Self.PIXELS, low1, y, velocity32)
                else:
                    var row = y * Self.N
                    for x in range(Self.N):
                        var i = row + x
                        aligned_ptr[unsafe_offset=2 * Self.PIXELS + i] = input[unsafe_offset=2 * Self.PIXELS + i]
                        var vx = velocity[unsafe_offset=i]
                        var vy = velocity[unsafe_offset=Self.PIXELS + i]
                        var length = sqrt(vx * vx + vy * vy)
                        if velocity32:
                            var x32 = Float32(vx)
                            var y32 = Float32(vy)
                            var length32 = sqrt(x32 * x32 + y32 * y32)
                            length = Float64(length32)
                        if length > 1e-12:
                            dir_ptr[unsafe_offset=i] = vx / length
                            dir_ptr[unsafe_offset=Self.PIXELS + i] = vy / length
                            if velocity32:
                                dir_ptr[unsafe_offset=i] = Float64(Float32(vx) / Float32(length))
                                dir_ptr[unsafe_offset=Self.PIXELS + i] = Float64(Float32(vy) / Float32(length))
            parallelize(align_row_task, 3 * Self.N, min(num_w, 3 * Self.N))
        elif num_w > 1:
            def align_task(task: Int) {imm}:
                if task == 0:
                    align[Self.SIZE](input, velocity, 2, aligned_ptr, velocity32)
                elif task == 1:
                    align[Self.SIZE](input + Self.PIXELS, velocity, 1, aligned_ptr + Self.PIXELS, velocity32)
                else:
                    for i in range(Self.PIXELS):
                        aligned_ptr[unsafe_offset=2 * Self.PIXELS + i] = input[unsafe_offset=2 * Self.PIXELS + i]
                        var vx = velocity[unsafe_offset=i]
                        var vy = velocity[unsafe_offset=Self.PIXELS + i]
                        var length = sqrt(vx * vx + vy * vy)
                        if velocity32:
                            var x32 = Float32(vx)
                            var y32 = Float32(vy)
                            var length32 = sqrt(x32 * x32 + y32 * y32)
                            length = Float64(length32)
                        if length > 1e-12:
                            dir_ptr[unsafe_offset=i] = vx / length
                            dir_ptr[unsafe_offset=Self.PIXELS + i] = vy / length
                            if velocity32:
                                dir_ptr[unsafe_offset=i] = Float64(Float32(vx) / Float32(length))
                                dir_ptr[unsafe_offset=Self.PIXELS + i] = Float64(Float32(vy) / Float32(length))
            parallelize(align_task, 3, min(num_w, 3))
        else:
            align[Self.SIZE](input, velocity, 2, aligned_ptr, velocity32)
            align[Self.SIZE](input + Self.PIXELS, velocity, 1, aligned_ptr + Self.PIXELS, velocity32)
            for i in range(Self.PIXELS):
                aligned[2 * Self.PIXELS + i] = input[unsafe_offset=2 * Self.PIXELS + i]
                var vx = velocity[unsafe_offset=i]
                var vy = velocity[unsafe_offset=Self.PIXELS + i]
                var length = sqrt(vx * vx + vy * vy)
                if velocity32:
                    var x32 = Float32(vx)
                    var y32 = Float32(vy)
                    var length32 = sqrt(x32 * x32 + y32 * y32)
                    length = Float64(length32)
                if length > 1e-12:
                    self.direction[i] = vx / length
                    self.direction[Self.PIXELS + i] = vy / length
                    if velocity32:
                        self.direction[i] = Float64(Float32(vx) / Float32(length))
                        self.direction[Self.PIXELS + i] = Float64(Float32(vy) / Float32(length))

        var low = minimum[Self.SIZE](aligned_ptr)
        low = min(low, minimum[Self.SIZE](aligned_ptr + Self.PIXELS))
        low = min(low, minimum[Self.SIZE](aligned_ptr + 2 * Self.PIXELS))
        var first_wet = Float64(1e300)
        for i in range(3 * Self.PIXELS):
            var v = aligned[i]
            if v > low:
                first_wet = min(first_wet, v)
        var discontinuity = first_wet - low

        var frame_spectra = List[Float64](length=3 * 2 * Self.FREQUENCIES, fill=0)
        var fs_ptr = data(frame_spectra)
        var aligned_spectra = List[Float64](length=3 * 2 * Self.FREQUENCIES, fill=0)
        var as_ptr = data(aligned_spectra)
        var cascades = List[Float64](length=3 * LEVELS * Self.PIXELS, fill=0)
        var casc_ptr = data(cascades)
        var frame_means = List[Float64](length=3 * LEVELS, fill=0)
        var frame_devs = List[Float64](length=3 * LEVELS, fill=0)
        var fm_ptr = data(frame_means)
        var fd_ptr = data(frame_devs)

        def forward_frame(frame: Int) {imm}:
            var fft = FFT[Self.SIZE]()
            var rptr = data(fft.real)
            var fc = data(fft.complex)
            var frame_min = Float64(1e300)
            var src = aligned_ptr + frame * Self.PIXELS
            for i in range(Self.PIXELS):
                var value = src[unsafe_offset=i]
                if value > low:
                    value -= discontinuity
                rptr[unsafe_offset=i] = value
                frame_min = min(frame_min, value)
            var inv_n = 1.0 / Float64(Self.N)
            for iy in range(Self.N):
                var yy = Float64(iy) * inv_n - 0.5
                var yy2 = yy * yy
                var row = iy * Self.N
                for ix in range(Self.N):
                    var xx = Float64(ix) * inv_n - 0.5
                    var radius = sqrt(xx * xx + yy2)
                    var taper = 1.0
                    if radius >= 0.5:
                        taper = 0.0
                    elif radius > 0.4:
                        taper = 0.5 * (1.0 + cos(PI * (radius / 0.1 - 4.0)))
                    var idx = row + ix
                    rptr[unsafe_offset=idx] = (rptr[unsafe_offset=idx] - frame_min) * taper
            fft.forward_inplace()
            var dst_s = fs_ptr + frame * 2 * Self.FREQUENCIES
            for i in range(2 * Self.FREQUENCIES):
                dst_s[unsafe_offset=i] = fc[unsafe_offset=i]
            fft.forward(src)
            var dst_a = as_ptr + frame * 2 * Self.FREQUENCIES
            for i in range(2 * Self.FREQUENCIES):
                dst_a[unsafe_offset=i] = fc[unsafe_offset=i]
            _ = fft

        if num_w > 1:
            parallelize(forward_frame, 3, min(num_w, 3))
        else:
            for frame in range(3):
                forward_frame(frame)

        def inverse_band(task: Int) {imm}:
            var frame = task // LEVELS
            var level = task % LEVELS
            var fft = FFT[Self.SIZE]()
            var sp = as_ptr + frame * 2 * Self.FREQUENCIES
            var fc = data(fft.complex)
            var lwptr = wptr + level * Self.FREQUENCIES
            var k = 0
            while k <= Self.FREQUENCIES - 2:
                var w0 = lwptr[unsafe_offset=k]
                var w1 = lwptr[unsafe_offset=k + 1]
                var wv = SIMD[DType.float64, 4](w0, w0, w1, w1)
                fc.unsafe_store[width=4](2 * k, sp.unsafe_load[width=4](2 * k) * wv)
                k += 2
            while k < Self.FREQUENCIES:
                var w = lwptr[unsafe_offset=k]
                fc[unsafe_offset=2 * k] = sp[unsafe_offset=2 * k] * w
                fc[unsafe_offset=2 * k + 1] = sp[unsafe_offset=2 * k + 1] * w
                k += 1
            fft.inverse()
            var mean, deviation = normalize_into[Self.SIZE](data(fft.real), casc_ptr + (frame * LEVELS + level) * Self.PIXELS)
            fm_ptr[unsafe_offset=frame * LEVELS + level] = mean
            fd_ptr[unsafe_offset=frame * LEVELS + level] = deviation
            _ = fft

        if num_w > 1:
            parallelize(inverse_band, 3 * LEVELS, min(num_w, 3 * LEVELS))
        else:
            for task in range(3 * LEVELS):
                inverse_band(task)

        for level in range(LEVELS):
            self.means[level] = frame_means[2 * LEVELS + level]
            self.deviations[level] = frame_devs[2 * LEVELS + level]

        var nf_ptr = data(self.noise_filter)
        var cf_ptr = data(self.combined_filters)
        if num_w > 1 and Self.N >= 192:
            def build_filters_row(y: Int) {imm}:
                var row_base = y * (Self.N // 2 + 1)
                for x in range(Self.N // 2 + 1):
                    var i = row_base + x
                    var re = (fs_ptr[unsafe_offset=2 * i] + fs_ptr[unsafe_offset=2 * Self.FREQUENCIES + 2 * i] + fs_ptr[unsafe_offset=4 * Self.FREQUENCIES + 2 * i]) / 3.0
                    var im = (fs_ptr[unsafe_offset=2 * i + 1] + fs_ptr[unsafe_offset=2 * Self.FREQUENCIES + 2 * i + 1] + fs_ptr[unsafe_offset=4 * Self.FREQUENCIES + 2 * i + 1]) / 3.0
                    var nf = sqrt(re * re + im * im)
                    nf_ptr[unsafe_offset=i] = nf
                    comptime for level in range(LEVELS):
                        cf_ptr[unsafe_offset=level * Self.FREQUENCIES + i] = nf * wptr[unsafe_offset=level * Self.FREQUENCIES + i]
            parallelize(build_filters_row, Self.N, min(num_w, Self.N))
        else:
            for i in range(Self.FREQUENCIES):
                var re = (fs_ptr[unsafe_offset=2 * i] + fs_ptr[unsafe_offset=2 * Self.FREQUENCIES + 2 * i] + fs_ptr[unsafe_offset=4 * Self.FREQUENCIES + 2 * i]) / 3.0
                var im = (fs_ptr[unsafe_offset=2 * i + 1] + fs_ptr[unsafe_offset=2 * Self.FREQUENCIES + 2 * i + 1] + fs_ptr[unsafe_offset=4 * Self.FREQUENCIES + 2 * i + 1]) / 3.0
                var nf = sqrt(re * re + im * im)
                nf_ptr[unsafe_offset=i] = nf
                for level in range(LEVELS):
                    cf_ptr[unsafe_offset=level * Self.FREQUENCIES + i] = nf * wptr[unsafe_offset=level * Self.FREQUENCIES + i]

        var coeff_ptr = data(self.coefficients)
        var init_ptr = data(self.initial)

        def fit_level(level: Int) {imm}:
            var latest = casc_ptr + 2 * LEVELS * Self.PIXELS + level * Self.PIXELS
            var lag1 = casc_ptr + LEVELS * Self.PIXELS + level * Self.PIXELS
            var lag2 = casc_ptr + level * Self.PIXELS
            var g1 = correlation[Self.SIZE](latest, lag1)
            var g2 = correlation[Self.SIZE](latest, lag2)
            g2 = max(g2, 2.0 * g1 * g2 - 1.0)
            var square = g1 * g1
            var bound = 0.0
            if square > 1e-20:
                bound = (3.0 * square - 2.0 + 2.0 * pow(1.0 - square, 1.5)) / square
            g2 = max(g2, bound)
            var p1 = (g2 - square) / (1.0 - square)
            var p0 = g1 - g1 * p1
            var innovation = 1.0 - g1 * p0
            innovation -= g2 * p1
            coeff_ptr[unsafe_offset=3 * level] = p0
            coeff_ptr[unsafe_offset=3 * level + 1] = p1
            coeff_ptr[unsafe_offset=3 * level + 2] = sqrt(max(0.0, innovation))
            var dst_lag1 = init_ptr + level * Self.PIXELS
            var dst_latest = init_ptr + (LEVELS + level) * Self.PIXELS
            var i = 0
            while i <= Self.PIXELS - 4:
                dst_lag1.store[width=4](i, lag1.load[width=4](i))
                dst_latest.store[width=4](i, latest.load[width=4](i))
                i += 4
            while i < Self.PIXELS:
                dst_lag1[unsafe_offset=i] = lag1[unsafe_offset=i]
                dst_latest[unsafe_offset=i] = latest[unsafe_offset=i]
                i += 1

        if num_w > 1:
            parallelize(fit_level, LEVELS, min(num_w, LEVELS))
        else:
            for level in range(LEVELS):
                fit_level(level)

        var latest_in = input + 2 * Self.PIXELS
        var tmin = minimum[Self.SIZE](latest_in)
        var t_keys0 = List[UInt64](length=Self.PIXELS, fill=0)
        var t_keys1 = List[UInt64](length=Self.PIXELS, fill=0)
        var t_idx0 = List[Int32](length=Self.PIXELS, fill=0)
        var t_idx1 = List[Int32](length=Self.PIXELS, fill=0)
        var tk0 = t_keys0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var tk1 = t_keys1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var ti0 = t_idx0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var ti1 = t_idx1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var twet = 0
        for i in range(Self.PIXELS):
            var v = latest_in[unsafe_offset=i]
            if v > tmin:
                tk0[unsafe_offset=twet] = float64_to_sortable_u64(v)
                ti0[unsafe_offset=twet] = Int32(i)
                twet += 1
        var tdry = Self.PIXELS - twet
        for i in range(tdry):
            self.target[i] = tmin
        var in_alt = radix_sort_pairs(tk0, tk1, ti0, ti1, twet)
        var fi = ti1 if in_alt else ti0
        for r in range(twet):
            self.target[tdry + r] = latest_in[unsafe_offset=Int(fi[unsafe_offset=r])]
        self.target_wet = twet
        _ = centers
        _ = aligned
        _ = frame_spectra
        _ = aligned_spectra
        _ = frame_means
        _ = frame_devs
        _ = cascades
        _ = t_keys0
        _ = t_keys1
        _ = t_idx0
        _ = t_idx1


struct MemberWorkspace[SIZE: Int = 192](Movable):
    comptime PIXELS = Self.SIZE * Self.SIZE
    comptime FREQUENCIES = Self.SIZE * (Self.SIZE // 2 + 1)
    var fft: FFT[Self.SIZE]
    var spectrum: List[Float64]
    var state: List[Float64]
    var field: List[Float64]
    var matched: List[Float64]
    var mask: List[UInt8]
    var displacement: List[Float64]
    var perturbed_velocity: List[Float64]
    var keys0: List[UInt64]
    var keys1: List[UInt64]
    var idx0: List[Int32]
    var idx1: List[Int32]

    def __init__(out self):
        self.fft = FFT[Self.SIZE]()
        self.spectrum = List[Float64](length=2 * Self.FREQUENCIES, fill=0)
        self.state = List[Float64](length=2 * LEVELS * Self.PIXELS, fill=0)
        self.field = List[Float64](length=Self.PIXELS, fill=0)
        self.matched = List[Float64](length=Self.PIXELS, fill=0)
        self.mask = List[UInt8](length=Self.PIXELS, fill=0)
        self.displacement = List[Float64](length=2 * Self.PIXELS, fill=0)
        self.perturbed_velocity = List[Float64](length=2 * Self.PIXELS, fill=0)
        self.keys0 = List[UInt64](length=Self.PIXELS, fill=0)
        self.keys1 = List[UInt64](length=Self.PIXELS, fill=0)
        self.idx0 = List[Int32](length=Self.PIXELS, fill=0)
        self.idx1 = List[Int32](length=Self.PIXELS, fill=0)


def simulate_member_ws[SIZE: Int = 192](
    mut ws: MemberWorkspace[SIZE],
    combined_filters: F64Ptr, initial: F64Ptr,
    means: F64Ptr, deviations: F64Ptr, coefficients: F64Ptr,
    target: F64Ptr, target_wet: Int, direction: F64Ptr, velocity: F64Ptr,
    initial_mask: U8Ptr, seed: UInt32, eps_par: Float64, eps_perp: Float64,
    leads: Int, output: F64Ptr, options: RuntimeOptions,
    member_id: Int = 0,
):
    comptime PIXELS = SIZE * SIZE
    comptime FREQUENCIES = SIZE * (SIZE // 2 + 1)
    var t_start = 0
    var t_setup = 0
    var t_rng = 0
    var t_noise_fft = 0
    var t_decompose = 0
    var t_evolve = 0
    var t_cdf = 0
    var t_mask = 0
    var t_advect = 0
    comptime if CPU_PROFILE:
        t_start = perf_counter_ns()
    var rng = MT19937(seed)
    _ = rng.below(UInt32(1000000000))
    var state_ptr = data(ws.state)
    var mask_ptr = ws.mask.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var disp_ptr = data(ws.displacement)
    var i_init = 0
    while i_init <= 2 * LEVELS * PIXELS - 4:
        state_ptr.store[width=4](i_init, initial.load[width=4](i_init))
        i_init += 4
    while i_init < 2 * LEVELS * PIXELS:
        state_ptr[unsafe_offset=i_init] = initial[unsafe_offset=i_init]
        i_init += 1
    var i_m = 0
    while i_m <= PIXELS - 4:
        mask_ptr.unsafe_store[width=4](i_m, initial_mask.unsafe_load[width=4](i_m))
        i_m += 4
    while i_m < PIXELS:
        mask_ptr[unsafe_offset=i_m] = initial_mask[unsafe_offset=i_m]
        i_m += 1
    var sp = data(ws.spectrum)
    var fc = data(ws.fft.complex)
    var fr = data(ws.fft.real)
    var fld = data(ws.field)
    var mtd = data(ws.matched)
    var pv = data(ws.perturbed_velocity)
    var k0 = ws.keys0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var k1 = ws.keys1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var ix0 = ws.idx0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var ix1 = ws.idx1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var inv_vel_scale = 1.0 / options.velocity_scale()
    comptime if CPU_PROFILE:
        var now = perf_counter_ns()
        t_setup += now - t_start
        t_start = now
    for lead in range(leads):
        rng.fill_normals(fr, PIXELS)
        comptime if CPU_PROFILE:
            var now = perf_counter_ns()
            t_rng += now - t_start
            t_start = now
        ws.fft.forward_inplace()
        comptime if CPU_PROFILE:
            var now = perf_counter_ns()
            t_noise_fft += now - t_start
            t_start = now
        var low = Float64(1e300)
        var old_slot = lead & 1
        var rec_slot = 1 - old_slot
        for level in range(LEVELS):
            var wptr = combined_filters + level * FREQUENCIES
            if level == 0:
                # Fuse saving the raw spectrum into sp with level-0 filter multiply into fc.
                var k = 0
                while k <= FREQUENCIES - 2:
                    var c4 = fc.unsafe_load[width=4](2 * k)
                    sp.unsafe_store[width=4](2 * k, c4)
                    var w0 = wptr[unsafe_offset=k]
                    var w1 = wptr[unsafe_offset=k + 1]
                    fc.unsafe_store[width=4](2 * k, c4 * SIMD[DType.float64, 4](w0, w0, w1, w1))
                    k += 2
                while k < FREQUENCIES:
                    var c0 = fc[unsafe_offset=2 * k]
                    var c1 = fc[unsafe_offset=2 * k + 1]
                    sp[unsafe_offset=2 * k] = c0
                    sp[unsafe_offset=2 * k + 1] = c1
                    var w = wptr[unsafe_offset=k]
                    fc[unsafe_offset=2 * k] = c0 * w
                    fc[unsafe_offset=2 * k + 1] = c1 * w
                    k += 1
            else:
                var k = 0
                while k <= FREQUENCIES - 2:
                    var w0 = wptr[unsafe_offset=k]
                    var w1 = wptr[unsafe_offset=k + 1]
                    var wv = SIMD[DType.float64, 4](w0, w0, w1, w1)
                    fc.unsafe_store[width=4](2 * k, sp.unsafe_load[width=4](2 * k) * wv)
                    k += 2
                while k < FREQUENCIES:
                    var w = wptr[unsafe_offset=k]
                    fc[unsafe_offset=2 * k] = sp[unsafe_offset=2 * k] * w
                    fc[unsafe_offset=2 * k + 1] = sp[unsafe_offset=2 * k + 1] * w
                    k += 1
            ws.fft.inverse_unscaled()
            # Single-pass sum + sum_sq, then fused normalize + AR(2) evolve (ping-pong state) + recompose
            var n_sum, n_sumsq = sum_and_sumsq(fr, PIXELS)
            comptime INV_PIXELS = 1.0 / Float64(PIXELS)
            var n_mean = n_sum * INV_PIXELS
            var n_dev = sqrt(max(1e-300, n_sumsq * INV_PIXELS - n_mean * n_mean))
            var inv_ndev = 1.0 / n_dev
            var p0_v = SIMD[DType.float64, 4](coefficients[unsafe_offset=level * 3])
            var p1_v = SIMD[DType.float64, 4](coefficients[unsafe_offset=level * 3 + 1])
            var pe_v = SIMD[DType.float64, 4](coefficients[unsafe_offset=level * 3 + 2] * inv_ndev)
            var nm_v = SIMD[DType.float64, 4](n_mean)
            var dev_v = SIMD[DType.float64, 4](deviations[unsafe_offset=level])
            var mean_v = SIMD[DType.float64, 4](means[unsafe_offset=level])
            var old_ptr = state_ptr + (old_slot * LEVELS + level) * PIXELS
            var rec_ptr = state_ptr + (rec_slot * LEVELS + level) * PIXELS
            var save_state = lead + 1 < leads
            if level == 0:
                var p = 0
                while p <= PIXELS - 4:
                    var recent = rec_ptr.unsafe_load[width=4](p)
                    var n_val = fr.unsafe_load[width=4](p) - nm_v
                    var val = p0_v * recent + p1_v * old_ptr.unsafe_load[width=4](p) + pe_v * n_val
                    if save_state:
                        old_ptr.unsafe_store[width=4](p, val)
                    fld.unsafe_store[width=4](p, val * dev_v + mean_v)
                    p += 4
            elif level == LEVELS - 1:
                var low_v = SIMD[DType.float64, 4](1e300)
                var p = 0
                while p <= PIXELS - 4:
                    var recent = rec_ptr.unsafe_load[width=4](p)
                    var n_val = fr.unsafe_load[width=4](p) - nm_v
                    var val = p0_v * recent + p1_v * old_ptr.unsafe_load[width=4](p) + pe_v * n_val
                    if save_state:
                        old_ptr.unsafe_store[width=4](p, val)
                    var acc = fld.unsafe_load[width=4](p) + (val * dev_v + mean_v)
                    fld.unsafe_store[width=4](p, acc)
                    low_v = min(low_v, acc)
                    p += 4
                low = min(min(low_v[0], low_v[1]), min(low_v[2], low_v[3]))
            else:
                var p = 0
                while p <= PIXELS - 4:
                    var recent = rec_ptr.unsafe_load[width=4](p)
                    var n_val = fr.unsafe_load[width=4](p) - nm_v
                    var val = p0_v * recent + p1_v * old_ptr.unsafe_load[width=4](p) + pe_v * n_val
                    if save_state:
                        old_ptr.unsafe_store[width=4](p, val)
                    fld.unsafe_store[width=4](p, fld.unsafe_load[width=4](p) + (val * dev_v + mean_v))
                    p += 4
        comptime if CPU_PROFILE:
            var now = perf_counter_ns()
            t_decompose += now - t_start
            t_start = now
        mask_and_probability_match_fast[SIZE](fld, mask_ptr, target, low, target_wet, k0, k1, ix0, ix1, mtd)
        comptime if CPU_PROFILE:
            var now = perf_counter_ns()
            t_cdf += now - t_start
            t_start = now
        if lead + 1 < leads:
            dilated_mask_u8[SIZE](mtd, mask_ptr, ix0, options.precip_thr, options.mask_radius())
        comptime if CPU_PROFILE:
            var now = perf_counter_ns()
            t_mask += now - t_start
            t_start = now
        var minutes = Float64(lead + 1) * options.timestep
        var along = (10.88 * pow(minutes, 0.23) - 7.68) * eps_par * inv_vel_scale
        var across = (5.76 * pow(minutes, 0.31) - 2.72) * eps_perp * inv_vel_scale
        var along_v = SIMD[DType.float64, 4](along)
        var across_v = SIMD[DType.float64, 4](across)
        var vel_y = velocity + PIXELS
        var dir_y = direction + PIXELS
        var iv = 0
        while iv <= PIXELS - 4:
            var vx = direction.unsafe_load[width=4](iv)
            var vy = dir_y.unsafe_load[width=4](iv)
            var px = velocity.unsafe_load[width=4](iv) + (along_v * vx - across_v * vy)
            var py = vel_y.unsafe_load[width=4](iv) + (along_v * vy + across_v * vx)
            pv.unsafe_store[width=2](2 * iv, SIMD[DType.float64, 2](px[0], py[0]))
            pv.unsafe_store[width=2](2 * (iv + 1), SIMD[DType.float64, 2](px[1], py[1]))
            pv.unsafe_store[width=2](2 * (iv + 2), SIMD[DType.float64, 2](px[2], py[2]))
            pv.unsafe_store[width=2](2 * (iv + 3), SIMD[DType.float64, 2](px[3], py[3]))
            iv += 4
        advect_interleaved[SIZE](mtd, pv, disp_ptr, lead == 0, lead + 1 < leads, output + lead * PIXELS)
        comptime if CPU_PROFILE:
            var now = perf_counter_ns()
            t_advect += now - t_start
            t_start = now
    comptime if CPU_PROFILE:
        if member_id == 0:
            print("STEPS_CPU_M0 setup", Float64(t_setup) * 1e-6, "rng", Float64(t_rng) * 1e-6, "noise_fft", Float64(t_noise_fft) * 1e-6, "decompose", Float64(t_decompose) * 1e-6, "evolve", Float64(t_evolve) * 1e-6, "cdf", Float64(t_cdf) * 1e-6, "mask", Float64(t_mask) * 1e-6, "advect", Float64(t_advect) * 1e-6)


def forecast_native[SIZE: Int = 192](
    input: F64Ptr, velocity: F64Ptr, output: F64Ptr,
    members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32, options: RuntimeOptions = RuntimeOptions(),
) -> Int32:
    comptime PIXELS = SIZE * SIZE
    if members < 1 or members > 4096 or leads < 1 or leads > 288 or workers < 1 or velocity_float32 < 0 or velocity_float32 > 1:
        return 1
    for i in range(3 * PIXELS):
        if not isfinite(input[unsafe_offset=i]):
            return 2
    for i in range(2 * PIXELS):
        if not isfinite(velocity[unsafe_offset=i]):
            return 2
    var echoes = 0
    for i in range(3 * PIXELS):
        echoes += Int(input[unsafe_offset=i] >= options.precip_thr)
    if echoes < 16:
        for member in range(members):
            for lead in range(leads):
                for i in range(PIXELS):
                    output[unsafe_offset=(member * leads + lead) * PIXELS + i] = input[unsafe_offset=2 * PIXELS + i]
        return 0
    initialize_runtime()
    var model = Model[SIZE](input, velocity, velocity_float32 != 0, workers)
    for i in range(LEVELS):
        if not isfinite(model.deviations[i]) or model.deviations[i] <= 0:
            return 2
    for i in range(3 * LEVELS):
        if not isfinite(model.coefficients[i]):
            return 2
    var initial_mask = List[UInt8](length=PIXELS, fill=0)
    var init_dist = List[Int32](length=PIXELS, fill=0)
    dilated_mask_u8[SIZE](
        input + 2 * PIXELS,
        initial_mask.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        init_dist.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        options.precip_thr, options.mask_radius(),
    )
    var seeds = List[UInt32](length=members, fill=0)
    var par = List[Float64](length=members, fill=0)
    var perp = List[Float64](length=members, fill=0)
    var next_seed = seed
    for member in range(members):
        seeds[member] = next_seed
        var precip_rng = MT19937(next_seed)
        next_seed = precip_rng.below(UInt32(1000000000))
        var motion_rng = MT19937(next_seed)
        next_seed = motion_rng.below(UInt32(1000000000))
        par[member] = motion_rng.laplace()
        perp[member] = motion_rng.laplace()
    var seed_pointer = seeds.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var par_pointer = data(par)
    var perp_pointer = data(perp)
    var combined_filters = data(model.combined_filters)
    var initial = data(model.initial)
    var means = data(model.means)
    var deviations = data(model.deviations)
    var coefficients = data(model.coefficients)
    var target = data(model.target)
    var target_wet = model.target_wet
    var direction = data(model.direction)
    var initial_mask_ptr = initial_mask.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var num_workers = min(workers, members)
    var next_member = Atomic[Int64](0)
    var counter_ptr = Pointer(to=next_member).unsafe_origin_cast[MutUntrackedOrigin]()

    def worker_loop(_worker_id: Int) {imm}:
        var ws = MemberWorkspace[SIZE]()
        while True:
            var member = Int(counter_ptr[].fetch_add(1))
            if member >= members:
                break
            simulate_member_ws[SIZE](
                ws, combined_filters, initial, means, deviations, coefficients,
                target, target_wet, direction, velocity, initial_mask_ptr,
                seed_pointer[unsafe_offset=member], par_pointer[unsafe_offset=member],
                perp_pointer[unsafe_offset=member], leads,
                output + member * leads * PIXELS, options, member,
            )

    if num_workers == 1:
        worker_loop(0)
    else:
        parallelize(worker_loop, num_workers, num_workers)
    # Mojo drops values at their last use; raw-pointer captures do not extend
    # ownership. Retain the model and RNG/perturbation arrays through the join.
    _ = next_member
    _ = initial_mask
    _ = init_dist
    _ = model
    _ = seeds
    _ = par
    _ = perp
    return 0


@export
def steps_native_model_probe(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, velocity_float32: Int32) abi("C"):
    var model = Model[192](input, velocity, velocity_float32 != 0)
    var position = 0
    for i in range(LEVELS):
        output[unsafe_offset=position] = model.means[i]
        position += 1
    for i in range(LEVELS):
        output[unsafe_offset=position] = model.deviations[i]
        position += 1
    for i in range(3 * LEVELS):
        output[unsafe_offset=position] = model.coefficients[i]
        position += 1
    for i in range(FREQUENCIES):
        output[unsafe_offset=position] = model.noise_filter[i]
        position += 1


@export
def steps_forecast_native(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32) abi("C") -> Int32:
    if members > 96 or leads > 14:
        return 1
    return forecast_native[192](input, velocity, output, members, leads, seed, workers, velocity_float32)


@export
def steps_forecast_cpu_v2(input: F64Ptr, velocity: F64Ptr, output: F64Ptr, size: Int, members: Int, leads: Int, seed: UInt32, workers: Int, velocity_float32: Int32, kmperpixel: Float64, timestep: Float64, precip_thr: Float64, norain_thr: Float64) abi("C") -> Int32:
    var options = RuntimeOptions(kmperpixel, timestep, precip_thr, norain_thr)
    if not options.valid():
        return 1
    if size == 64:
        return forecast_native[64](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 128:
        return forecast_native[128](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 192:
        return forecast_native[192](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 256:
        return forecast_native[256](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    if size == 512:
        return forecast_native[512](input, velocity, output, members, leads, seed, workers, velocity_float32, options)
    return 1
