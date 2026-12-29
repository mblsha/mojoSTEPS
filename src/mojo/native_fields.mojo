# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""Spatial statistics, interpolation, CDF matching and masks in native Mojo."""

from std.math import floor, sqrt, nan
from native_fft import N, PIXELS, F64Ptr
from native_config import PRECIP_THR, MASK_RADIUS
from std.memory import Pointer, bitcast

comptime IndexPtr = Pointer[Int, MutUntrackedOrigin]
comptime U64Ptr = Pointer[UInt64, MutUntrackedOrigin]
comptime I32Ptr = Pointer[Int32, MutUntrackedOrigin]
comptime I16Ptr = Pointer[Int16, MutUntrackedOrigin]
comptime U8Ptr = Pointer[UInt8, MutUntrackedOrigin]


def sum_values(values: F64Ptr, count: Int) -> Float64:
    if count < 8:
        var total = -0.0
        for i in range(count):
            total += values[unsafe_offset=i]
        return total
    if count > 128:
        var half = count // 2
        half -= half % 8
        return sum_values(values, half) + sum_values(values + half, count - half)
    var s0 = values.load[width=4](0)
    var s1 = values.load[width=4](4)
    var i = 8
    while i <= count - 8:
        s0 += values.load[width=4](i)
        s1 += values.load[width=4](i + 4)
        i += 8
    var result = ((s0[0] + s0[1]) + (s0[2] + s0[3])) + ((s1[0] + s1[1]) + (s1[2] + s1[3]))
    while i < count:
        result += values[unsafe_offset=i]
        i += 1
    return result


def sum_and_sumsq(values: F64Ptr, count: Int) -> Tuple[Float64, Float64]:
    if count < 16:
        var s = -0.0
        var q = -0.0
        for i in range(count):
            var v = values[unsafe_offset=i]
            s += v
            q += v * v
        return s, q
    if count > 2048:
        var half = count // 2
        half -= half % 16
        var s0, q0 = sum_and_sumsq(values, half)
        var s1, q1 = sum_and_sumsq(values + half, count - half)
        return s0 + s1, q0 + q1
    var v0 = values.unsafe_load[width=4](0)
    var v1 = values.unsafe_load[width=4](4)
    var v2 = values.unsafe_load[width=4](8)
    var v3 = values.unsafe_load[width=4](12)
    var s0 = v0; var s1 = v1; var s2 = v2; var s3 = v3
    var q0 = v0 * v0; var q1 = v1 * v1; var q2 = v2 * v2; var q3 = v3 * v3
    var i = 16
    while i <= count - 16:
        var a0 = values.unsafe_load[width=4](i)
        var a1 = values.unsafe_load[width=4](i + 4)
        var a2 = values.unsafe_load[width=4](i + 8)
        var a3 = values.unsafe_load[width=4](i + 12)
        s0 += a0; s1 += a1; s2 += a2; s3 += a3
        q0 += a0 * a0; q1 += a1 * a1; q2 += a2 * a2; q3 += a3 * a3
        i += 16
    var sa = (s0 + s1) + (s2 + s3)
    var qa = (q0 + q1) + (q2 + q3)
    var s = (sa[0] + sa[1]) + (sa[2] + sa[3])
    var q = (qa[0] + qa[1]) + (qa[2] + qa[3])
    while i < count:
        var v = values[unsafe_offset=i]
        s += v
        q += v * v
        i += 1
    return s, q


def sum_sq_diff(values: F64Ptr, count: Int, mean: Float64) -> Float64:
    if count < 8:
        var total = -0.0
        for i in range(count):
            var d = values[unsafe_offset=i] - mean
            total += d * d
        return total
    if count > 128:
        var half = count // 2
        half -= half % 8
        return sum_sq_diff(values, half, mean) + sum_sq_diff(values + half, count - half, mean)
    var mv = SIMD[DType.float64, 4](mean)
    var d0 = values.load[width=4](0) - mv
    var d1 = values.load[width=4](4) - mv
    var s0 = d0 * d0
    var s1 = d1 * d1
    var i = 8
    while i <= count - 8:
        var a0 = values.load[width=4](i) - mv
        var a1 = values.load[width=4](i + 4) - mv
        s0 += a0 * a0
        s1 += a1 * a1
        i += 8
    var result = ((s0[0] + s0[1]) + (s0[2] + s0[3])) + ((s1[0] + s1[1]) + (s1[2] + s1[3]))
    while i < count:
        var d = values[unsafe_offset=i] - mean
        result += d * d
        i += 1
    return result


def statistics[SIZE: Int = 192](values: F64Ptr, scratch: F64Ptr) -> Tuple[Float64, Float64]:
    comptime PIXELS = SIZE * SIZE
    var mean = sum_values(values, PIXELS) / Float64(PIXELS)
    return mean, sqrt(sum_sq_diff(values, PIXELS, mean) / Float64(PIXELS))


def normalize[SIZE: Int = 192](values: F64Ptr, scratch: F64Ptr) -> Tuple[Float64, Float64]:
    comptime PIXELS = SIZE * SIZE
    var mean, deviation = statistics[SIZE](values, scratch)
    var inv_dev = 1.0 / deviation
    var mv = SIMD[DType.float64, 4](mean)
    var iv = SIMD[DType.float64, 4](inv_dev)
    var i = 0
    while i <= PIXELS - 4:
        values.store[width=4](i, (values.load[width=4](i) - mv) * iv)
        i += 4
    while i < PIXELS:
        values[unsafe_offset=i] = (values[unsafe_offset=i] - mean) * inv_dev
        i += 1
    return mean, deviation


def normalize_into[SIZE: Int = 192](values: F64Ptr, output: F64Ptr) -> Tuple[Float64, Float64]:
    comptime PIXELS = SIZE * SIZE
    var mean = sum_values(values, PIXELS) / Float64(PIXELS)
    var deviation = sqrt(sum_sq_diff(values, PIXELS, mean) / Float64(PIXELS))
    var inv_dev = 1.0 / deviation
    var mv = SIMD[DType.float64, 4](mean)
    var iv = SIMD[DType.float64, 4](inv_dev)
    var i = 0
    while i <= PIXELS - 4:
        output.store[width=4](i, (values.load[width=4](i) - mv) * iv)
        i += 4
    while i < PIXELS:
        output[unsafe_offset=i] = (values[unsafe_offset=i] - mean) * inv_dev
        i += 1
    return mean, deviation


def minimum[SIZE: Int = 192](values: F64Ptr) -> Float64:
    comptime PIXELS = SIZE * SIZE
    var v = values.load[width=4](0)
    var i = 4
    while i <= PIXELS - 4:
        v = min(v, values.load[width=4](i))
        i += 4
    var result = min(min(v[0], v[1]), min(v[2], v[3]))
    while i < PIXELS:
        result = min(result, values[unsafe_offset=i])
        i += 1
    return result


@inline(.always)
def bilinear[SIZE: Int = 192](values: F64Ptr, x: Float64, y: Float64, nearest: Bool, outside: Float64) -> Float64:
    comptime N = SIZE
    comptime N_F = Float64(N - 1)
    var xx = x
    var yy = y
    if nearest:
        xx = max(0.0, min(N_F, xx))
        yy = max(0.0, min(N_F, yy))
    elif xx < 0.0 or yy < 0.0 or xx > N_F or yy > N_F:
        return outside
    var ix = Int(floor(xx))
    var iy = Int(floor(yy))
    var ix1 = min(ix + 1, N - 1)
    var iy1 = min(iy + 1, N - 1)
    var fx = xx - Float64(ix)
    var fy = yy - Float64(iy)
    var rx = 1.0 - fx
    var ry = 1.0 - fy
    var row0 = iy * N
    var row1 = iy1 * N
    var result = values[unsafe_offset=row0 + ix] * ry * rx
    result += values[unsafe_offset=row0 + ix1] * ry * fx
    result += values[unsafe_offset=row1 + ix] * fy * rx
    result += values[unsafe_offset=row1 + ix1] * fy * fx
    return result


@inline(.always)
def motion_sample[SIZE: Int = 192](velocity: F64Ptr, x: Float64, y: Float64, velocity32: Bool) -> Float64:
    var value = bilinear[SIZE](velocity, x, y, True, 0)
    # scipy.ndimage.map_coordinates preserves the source array's dtype.
    if velocity32:
        value = Float64(Float32(value))
    return value


@inline(.always)
def bilinear_pair_nearest[SIZE: Int = 192](
    vx_arr: F64Ptr, vy_arr: F64Ptr, x: Float64, y: Float64
) -> Tuple[Float64, Float64]:
    comptime N = SIZE
    comptime N_F = Float64(N - 1)
    var xx = max(0.0, min(N_F, x))
    var yy = max(0.0, min(N_F, y))
    var ix = Int(floor(xx))
    var iy = Int(floor(yy))
    var ix1 = min(ix + 1, N - 1)
    var iy1 = min(iy + 1, N - 1)
    var fx = xx - Float64(ix)
    var fy = yy - Float64(iy)
    var rx = 1.0 - fx
    var ry = 1.0 - fy
    var w00 = ry * rx
    var w01 = ry * fx
    var w10 = fy * rx
    var w11 = fy * fx
    var i00 = iy * N + ix
    var i01 = iy * N + ix1
    var i10 = iy1 * N + ix
    var i11 = iy1 * N + ix1
    var rx_val = vx_arr[unsafe_offset=i00] * w00 + vx_arr[unsafe_offset=i01] * w01 + vx_arr[unsafe_offset=i10] * w10 + vx_arr[unsafe_offset=i11] * w11
    var ry_val = vy_arr[unsafe_offset=i00] * w00 + vy_arr[unsafe_offset=i01] * w01 + vy_arr[unsafe_offset=i10] * w10 + vy_arr[unsafe_offset=i11] * w11
    return rx_val, ry_val


def align_row[SIZE: Int = 192](
    source: F64Ptr, velocity: F64Ptr, steps: Int, output: F64Ptr,
    low: Float64, iy: Int, velocity32: Bool = False,
):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var vel_y = velocity + PIXELS
    var y = Float64(iy)
    var row = iy * N
    for ix in range(N):
        var i = row + ix
        var x = Float64(ix)
        var dx = 0.0
        var dy = 0.0
        var vx = velocity[unsafe_offset=i]
        var vy = vel_y[unsafe_offset=i]
        for _ in range(steps):
            var hx = x + (dx - vx * 0.5)
            var hy = y + (dy - vy * 0.5)
            vx, vy = bilinear_pair_nearest[SIZE](velocity, vel_y, hx, hy)
            if velocity32:
                vx = Float64(Float32(vx))
                vy = Float64(Float32(vy))
            dx -= vx
            dy -= vy
            vx, vy = bilinear_pair_nearest[SIZE](velocity, vel_y, x + dx, y + dy)
            if velocity32:
                vx = Float64(Float32(vx))
                vy = Float64(Float32(vy))
        output[unsafe_offset=i] = bilinear[SIZE](source, x + dx, y + dy, False, low)


def align[SIZE: Int = 192](source: F64Ptr, velocity: F64Ptr, steps: Int, output: F64Ptr, velocity32: Bool = False):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var low = minimum[SIZE](source)
    var vel_y = velocity + PIXELS
    for iy in range(N):
        var y = Float64(iy)
        var row = iy * N
        for ix in range(N):
            var i = row + ix
            var x = Float64(ix)
            var dx = 0.0
            var dy = 0.0
            var vx = velocity[unsafe_offset=i]
            var vy = vel_y[unsafe_offset=i]
            for _ in range(steps):
                var hx = x + (dx - vx * 0.5)
                var hy = y + (dy - vy * 0.5)
                vx, vy = bilinear_pair_nearest[SIZE](velocity, vel_y, hx, hy)
                if velocity32:
                    vx = Float64(Float32(vx))
                    vy = Float64(Float32(vy))
                dx -= vx
                dy -= vy
                vx, vy = bilinear_pair_nearest[SIZE](velocity, vel_y, x + dx, y + dy)
                if velocity32:
                    vx = Float64(Float32(vx))
                    vy = Float64(Float32(vy))
            output[unsafe_offset=i] = bilinear[SIZE](source, x + dx, y + dy, False, low)


@inline(.always)
def bilinear_perturbed_nearest[SIZE: Int = 192](
    vx_arr: F64Ptr, vy_arr: F64Ptr, dx_arr: F64Ptr, dy_arr: F64Ptr,
    x: Float64, y: Float64, along: Float64, across: Float64,
) -> Tuple[Float64, Float64]:
    comptime N = SIZE
    comptime N_F = Float64(N - 1)
    var xx = max(0.0, min(N_F, x))
    var yy = max(0.0, min(N_F, y))
    var ix = Int(floor(xx))
    var iy = Int(floor(yy))
    var ix1 = min(ix + 1, N - 1)
    var iy1 = min(iy + 1, N - 1)
    var fx = xx - Float64(ix)
    var fy = yy - Float64(iy)
    var rx = 1.0 - fx
    var ry = 1.0 - fy
    var w00 = ry * rx
    var w01 = ry * fx
    var w10 = fy * rx
    var w11 = fy * fx
    var i00 = iy * N + ix
    var i01 = iy * N + ix1
    var i10 = iy1 * N + ix
    var i11 = iy1 * N + ix1
    var bvx = vx_arr[unsafe_offset=i00] * w00 + vx_arr[unsafe_offset=i01] * w01 + vx_arr[unsafe_offset=i10] * w10 + vx_arr[unsafe_offset=i11] * w11
    var bvy = vy_arr[unsafe_offset=i00] * w00 + vy_arr[unsafe_offset=i01] * w01 + vy_arr[unsafe_offset=i10] * w10 + vy_arr[unsafe_offset=i11] * w11
    var ddx = dx_arr[unsafe_offset=i00] * w00 + dx_arr[unsafe_offset=i01] * w01 + dx_arr[unsafe_offset=i10] * w10 + dx_arr[unsafe_offset=i11] * w11
    var ddy = dy_arr[unsafe_offset=i00] * w00 + dy_arr[unsafe_offset=i01] * w01 + dy_arr[unsafe_offset=i10] * w10 + dy_arr[unsafe_offset=i11] * w11
    return bvx + (along * ddx - across * ddy), bvy + (along * ddy + across * ddx)


def advect_perturbed[SIZE: Int = 192](
    source: F64Ptr, velocity: F64Ptr, direction: F64Ptr,
    along: Float64, across: Float64, displacement: F64Ptr,
    first: Bool, output: F64Ptr,
):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var outside = nan[DType.float64]()
    var vel_y = velocity + PIXELS
    var dir_y = direction + PIXELS
    var disp_y = displacement + PIXELS
    if first:
        for iy in range(N):
            var y = Float64(iy)
            var row = iy * N
            for ix in range(N):
                var i = row + ix
                var x = Float64(ix)
                var ddx = direction[unsafe_offset=i]
                var ddy = dir_y[unsafe_offset=i]
                var vx = velocity[unsafe_offset=i] + (along * ddx - across * ddy)
                var vy = vel_y[unsafe_offset=i] + (along * ddy + across * ddx)
                var hx = x - vx * 0.5
                var hy = y - vy * 0.5
                var dvx, dvy = bilinear_perturbed_nearest[SIZE](velocity, vel_y, direction, dir_y, hx, hy, along, across)
                var dx = -dvx
                var dy = -dvy
                displacement[unsafe_offset=i] = dx
                disp_y[unsafe_offset=i] = dy
                output[unsafe_offset=i] = bilinear[SIZE](source, x + dx, y + dy, False, outside)
    else:
        for iy in range(N):
            var y = Float64(iy)
            var row = iy * N
            for ix in range(N):
                var i = row + ix
                var x = Float64(ix)
                var dx = displacement[unsafe_offset=i]
                var dy = disp_y[unsafe_offset=i]
                var vx, vy = bilinear_perturbed_nearest[SIZE](velocity, vel_y, direction, dir_y, x + dx, y + dy, along, across)
                var hx = x + (dx - vx * 0.5)
                var hy = y + (dy - vy * 0.5)
                var dvx, dvy = bilinear_perturbed_nearest[SIZE](velocity, vel_y, direction, dir_y, hx, hy, along, across)
                dx -= dvx
                dy -= dvy
                displacement[unsafe_offset=i] = dx
                disp_y[unsafe_offset=i] = dy
                output[unsafe_offset=i] = bilinear[SIZE](source, x + dx, y + dy, False, outside)


@inline(.always)
def bilinear_interleaved_nearest[SIZE: Int = 192](
    pv: F64Ptr, x: Float64, y: Float64
) -> SIMD[DType.float64, 2]:
    comptime N = SIZE
    comptime N_F = Float64(N - 1)
    var xx = max(0.0, min(N_F, x))
    var yy = max(0.0, min(N_F, y))
    var ix = Int(floor(xx))
    var iy = Int(floor(yy))
    var ix1 = min(ix + 1, N - 1)
    var iy1 = min(iy + 1, N - 1)
    var fx = xx - Float64(ix)
    var fy = yy - Float64(iy)
    var rx = 1.0 - fx
    var ry = 1.0 - fy
    var w00 = SIMD[DType.float64, 2](ry * rx)
    var w01 = SIMD[DType.float64, 2](ry * fx)
    var w10 = SIMD[DType.float64, 2](fy * rx)
    var w11 = SIMD[DType.float64, 2](fy * fx)
    var row0 = iy * N
    var row1 = iy1 * N
    return (
        pv.unsafe_load[width=2](2 * (row0 + ix)) * w00
        + pv.unsafe_load[width=2](2 * (row0 + ix1)) * w01
        + pv.unsafe_load[width=2](2 * (row1 + ix)) * w10
        + pv.unsafe_load[width=2](2 * (row1 + ix1)) * w11
    )


def advect_interleaved[SIZE: Int = 192](
    source: F64Ptr, pv: F64Ptr, displacement: F64Ptr, first: Bool, save_disp: Bool, output: F64Ptr,
):
    """Advect using interleaved [vx, vy] velocity pairs (128-bit NEON loads) and 4-wide SIMD coords."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime N_F = Float64(N - 1)
    comptime Z4 = SIMD[DType.float64, 4](0.0)
    comptime NF4 = SIMD[DType.float64, 4](N_F)
    comptime HALF4 = SIMD[DType.float64, 4](0.5)
    comptime ONE4 = SIMD[DType.float64, 4](1.0)
    comptime X_OFF = SIMD[DType.float64, 4](0.0, 1.0, 2.0, 3.0)
    var outside = nan[DType.float64]()
    var disp_y = displacement + PIXELS
    if first:
        for iy in range(N):
            var yv = SIMD[DType.float64, 4](Float64(iy))
            var row = iy * N
            var ix = 0
            while ix <= N - 4:
                var i = row + ix
                var xv = SIMD[DType.float64, 4](Float64(ix)) + X_OFF
                var v0 = pv.unsafe_load[width=2](2 * i)
                var v1 = pv.unsafe_load[width=2](2 * (i + 1))
                var v2 = pv.unsafe_load[width=2](2 * (i + 2))
                var v3 = pv.unsafe_load[width=2](2 * (i + 3))
                var vx = SIMD[DType.float64, 4](v0[0], v1[0], v2[0], v3[0])
                var vy = SIMD[DType.float64, 4](v0[1], v1[1], v2[1], v3[1])
                var hx = max(Z4, min(NF4, xv - vx * HALF4))
                var hy = max(Z4, min(NF4, yv - vy * HALF4))
                var hix = floor(hx)
                var hiy = floor(hy)
                var hfx = hx - hix
                var hfy = hy - hiy
                var hrx = ONE4 - hfx
                var hry = ONE4 - hfy
                var hw00 = hry * hrx
                var hw01 = hry * hfx
                var hw10 = hfy * hrx
                var hw11 = hfy * hfx
                var dx = SIMD[DType.float64, 4](0.0)
                var dy = SIMD[DType.float64, 4](0.0)
                comptime for lane in range(4):
                    var cix = Int(hix[lane])
                    var ciy = Int(hiy[lane])
                    var cix1 = min(cix + 1, N - 1)
                    var ciy1 = min(ciy + 1, N - 1)
                    var r0 = ciy * N
                    var r1 = ciy1 * N
                    var dv = (
                        pv.unsafe_load[width=2](2 * (r0 + cix)) * SIMD[DType.float64, 2](hw00[lane])
                        + pv.unsafe_load[width=2](2 * (r0 + cix1)) * SIMD[DType.float64, 2](hw01[lane])
                        + pv.unsafe_load[width=2](2 * (r1 + cix)) * SIMD[DType.float64, 2](hw10[lane])
                        + pv.unsafe_load[width=2](2 * (r1 + cix1)) * SIMD[DType.float64, 2](hw11[lane])
                    )
                    dx[lane] = -dv[0]
                    dy[lane] = -dv[1]
                if save_disp:
                    displacement.unsafe_store[width=4](i, dx)
                    disp_y.unsafe_store[width=4](i, dy)
                var sx = xv + dx
                var sy = yv + dy
                var out_v = SIMD[DType.float64, 4](outside)
                var inb = sx.ge(Z4) & sy.ge(Z4) & sx.le(NF4) & sy.le(NF4)
                var csx = max(Z4, min(NF4, sx))
                var csy = max(Z4, min(NF4, sy))
                var six = floor(csx)
                var siy = floor(csy)
                var sfx = csx - six
                var sfy = csy - siy
                var srx = ONE4 - sfx
                var sry = ONE4 - sfy
                var sw00 = sry * srx
                var sw01 = sry * sfx
                var sw10 = sfy * srx
                var sw11 = sfy * sfx
                comptime for lane in range(4):
                    if inb[lane]:
                        var cix = Int(six[lane])
                        var ciy = Int(siy[lane])
                        var cix1 = min(cix + 1, N - 1)
                        var ciy1 = min(ciy + 1, N - 1)
                        var r0 = ciy * N
                        var r1 = ciy1 * N
                        out_v[lane] = (
                            source[unsafe_offset=r0 + cix] * sw00[lane]
                            + source[unsafe_offset=r0 + cix1] * sw01[lane]
                            + source[unsafe_offset=r1 + cix] * sw10[lane]
                            + source[unsafe_offset=r1 + cix1] * sw11[lane]
                        )
                output.unsafe_store[width=4](i, out_v)
                ix += 4
    else:
        for iy in range(N):
            var yv = SIMD[DType.float64, 4](Float64(iy))
            var row = iy * N
            var ix = 0
            while ix <= N - 4:
                var i = row + ix
                var xv = SIMD[DType.float64, 4](Float64(ix)) + X_OFF
                var dx = displacement.unsafe_load[width=4](i)
                var dy = disp_y.unsafe_load[width=4](i)
                var px = max(Z4, min(NF4, xv + dx))
                var py = max(Z4, min(NF4, yv + dy))
                var pix = floor(px)
                var piy = floor(py)
                var pfx = px - pix
                var pfy = py - piy
                var prx = ONE4 - pfx
                var pry = ONE4 - pfy
                var pw00 = pry * prx
                var pw01 = pry * pfx
                var pw10 = pfy * prx
                var pw11 = pfy * pfx
                var vx = SIMD[DType.float64, 4](0.0)
                var vy = SIMD[DType.float64, 4](0.0)
                comptime for lane in range(4):
                    var cix = Int(pix[lane])
                    var ciy = Int(piy[lane])
                    var cix1 = min(cix + 1, N - 1)
                    var ciy1 = min(ciy + 1, N - 1)
                    var r0 = ciy * N
                    var r1 = ciy1 * N
                    var v = (
                        pv.unsafe_load[width=2](2 * (r0 + cix)) * SIMD[DType.float64, 2](pw00[lane])
                        + pv.unsafe_load[width=2](2 * (r0 + cix1)) * SIMD[DType.float64, 2](pw01[lane])
                        + pv.unsafe_load[width=2](2 * (r1 + cix)) * SIMD[DType.float64, 2](pw10[lane])
                        + pv.unsafe_load[width=2](2 * (r1 + cix1)) * SIMD[DType.float64, 2](pw11[lane])
                    )
                    vx[lane] = v[0]
                    vy[lane] = v[1]
                var hx = max(Z4, min(NF4, xv + (dx - vx * HALF4)))
                var hy = max(Z4, min(NF4, yv + (dy - vy * HALF4)))
                var hix = floor(hx)
                var hiy = floor(hy)
                var hfx = hx - hix
                var hfy = hy - hiy
                var hrx = ONE4 - hfx
                var hry = ONE4 - hfy
                var hw00 = hry * hrx
                var hw01 = hry * hfx
                var hw10 = hfy * hrx
                var hw11 = hfy * hfx
                comptime for lane in range(4):
                    var cix = Int(hix[lane])
                    var ciy = Int(hiy[lane])
                    var cix1 = min(cix + 1, N - 1)
                    var ciy1 = min(ciy + 1, N - 1)
                    var r0 = ciy * N
                    var r1 = ciy1 * N
                    var dv = (
                        pv.unsafe_load[width=2](2 * (r0 + cix)) * SIMD[DType.float64, 2](hw00[lane])
                        + pv.unsafe_load[width=2](2 * (r0 + cix1)) * SIMD[DType.float64, 2](hw01[lane])
                        + pv.unsafe_load[width=2](2 * (r1 + cix)) * SIMD[DType.float64, 2](hw10[lane])
                        + pv.unsafe_load[width=2](2 * (r1 + cix1)) * SIMD[DType.float64, 2](hw11[lane])
                    )
                    dx[lane] -= dv[0]
                    dy[lane] -= dv[1]
                if save_disp:
                    displacement.unsafe_store[width=4](i, dx)
                    disp_y.unsafe_store[width=4](i, dy)
                var sx = xv + dx
                var sy = yv + dy
                var out_v = SIMD[DType.float64, 4](outside)
                var inb = sx.ge(Z4) & sy.ge(Z4) & sx.le(NF4) & sy.le(NF4)
                var csx = max(Z4, min(NF4, sx))
                var csy = max(Z4, min(NF4, sy))
                var six = floor(csx)
                var siy = floor(csy)
                var sfx = csx - six
                var sfy = csy - siy
                var srx = ONE4 - sfx
                var sry = ONE4 - sfy
                var sw00 = sry * srx
                var sw01 = sry * sfx
                var sw10 = sfy * srx
                var sw11 = sfy * sfx
                comptime for lane in range(4):
                    if inb[lane]:
                        var cix = Int(six[lane])
                        var ciy = Int(siy[lane])
                        var cix1 = min(cix + 1, N - 1)
                        var ciy1 = min(ciy + 1, N - 1)
                        var r0 = ciy * N
                        var r1 = ciy1 * N
                        out_v[lane] = (
                            source[unsafe_offset=r0 + cix] * sw00[lane]
                            + source[unsafe_offset=r0 + cix1] * sw01[lane]
                            + source[unsafe_offset=r1 + cix] * sw10[lane]
                            + source[unsafe_offset=r1 + cix1] * sw11[lane]
                        )
                output.unsafe_store[width=4](i, out_v)
                ix += 4


def advect[SIZE: Int = 192](source: F64Ptr, velocity: F64Ptr, displacement: F64Ptr, first: Bool, output: F64Ptr):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var outside = nan[DType.float64]()
    var vel_y = velocity + PIXELS
    var disp_y = displacement + PIXELS
    if first:
        for iy in range(N):
            var y = Float64(iy)
            var row = iy * N
            for ix in range(N):
                var i = row + ix
                var x = Float64(ix)
                var vx = velocity[unsafe_offset=i]
                var vy = vel_y[unsafe_offset=i]
                var hx = x - vx * 0.5
                var hy = y - vy * 0.5
                var dvx, dvy = bilinear_pair_nearest[SIZE](velocity, vel_y, hx, hy)
                var dx = -dvx
                var dy = -dvy
                displacement[unsafe_offset=i] = dx
                disp_y[unsafe_offset=i] = dy
                output[unsafe_offset=i] = bilinear[SIZE](source, x + dx, y + dy, False, outside)
    else:
        for iy in range(N):
            var y = Float64(iy)
            var row = iy * N
            for ix in range(N):
                var i = row + ix
                var x = Float64(ix)
                var dx = displacement[unsafe_offset=i]
                var dy = disp_y[unsafe_offset=i]
                var vx, vy = bilinear_pair_nearest[SIZE](velocity, vel_y, x + dx, y + dy)
                var hx = x + (dx - vx * 0.5)
                var hy = y + (dy - vy * 0.5)
                var dvx, dvy = bilinear_pair_nearest[SIZE](velocity, vel_y, hx, hy)
                dx -= dvx
                dy -= dvy
                displacement[unsafe_offset=i] = dx
                disp_y[unsafe_offset=i] = dy
                output[unsafe_offset=i] = bilinear[SIZE](source, x + dx, y + dy, False, outside)


def dilated_mask_u8[SIZE: Int = 192](
    field: F64Ptr, output: U8Ptr, distance: I32Ptr, threshold: Float64 = 10.0, radius: Int = 4,
):
    """L1 distance transform using native 32-bit Int32 distance emitting 1-byte UInt8 mask (0..11, 255=NaN)."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var has_wet = False
    for i in range(PIXELS):
        if field[unsafe_offset=i] >= threshold:
            has_wet = True
            break
    if not has_wet:
        for i in range(PIXELS):
            output[unsafe_offset=i] = UInt8(255)
        return
    var d0 = Int32(0) if field[unsafe_offset=0] >= threshold else Int32(100000)
    distance[unsafe_offset=0] = d0
    for x in range(1, N):
        d0 = Int32(0) if field[unsafe_offset=x] >= threshold else d0 + Int32(1)
        distance[unsafe_offset=x] = d0
    for y in range(1, N):
        var row = y * N
        var prev = row - N
        var v = Int32(0) if field[unsafe_offset=row] >= threshold else min(Int32(100000), distance[unsafe_offset=prev] + Int32(1))
        distance[unsafe_offset=row] = v
        for x in range(1, N):
            var i = row + x
            if field[unsafe_offset=i] >= threshold:
                v = Int32(0)
            else:
                v = min(v + Int32(1), distance[unsafe_offset=prev + x] + Int32(1))
            distance[unsafe_offset=i] = v
    var base_r = Int32(radius + 11)
    var last_row = (N - 1) * N
    var v_last = distance[unsafe_offset=last_row + N - 1]
    output[unsafe_offset=last_row + N - 1] = UInt8(max(Int32(0), min(Int32(11), base_r - v_last)))
    for xx in range(1, N):
        var x = N - 1 - xx
        var i = last_row + x
        v_last = min(distance[unsafe_offset=i], v_last + Int32(1))
        distance[unsafe_offset=i] = v_last
        output[unsafe_offset=i] = UInt8(max(Int32(0), min(Int32(11), base_r - v_last)))
    for yy in range(1, N):
        var y = N - 1 - yy
        var row = y * N
        var next = row + N
        var i_end = row + N - 1
        var v = min(distance[unsafe_offset=i_end], distance[unsafe_offset=next + N - 1] + Int32(1))
        distance[unsafe_offset=i_end] = v
        output[unsafe_offset=i_end] = UInt8(max(Int32(0), min(Int32(11), base_r - v)))
        for xx in range(1, N):
            var x = N - 1 - xx
            var i = row + x
            v = min(distance[unsafe_offset=i], min(v + Int32(1), distance[unsafe_offset=next + x] + Int32(1)))
            distance[unsafe_offset=i] = v
            output[unsafe_offset=i] = UInt8(max(Int32(0), min(Int32(11), base_r - v)))


def dilated_mask_i32[SIZE: Int = 192](field: F64Ptr, output: F64Ptr, distance: I32Ptr, threshold: Float64 = 10.0, radius: Int = 4):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var has_wet = False
    for i in range(PIXELS):
        if field[unsafe_offset=i] >= threshold:
            has_wet = True
            break
    if not has_wet:
        for i in range(PIXELS):
            output[unsafe_offset=i] = nan[DType.float64]()
        return
    var d0 = Int32(0) if field[unsafe_offset=0] >= threshold else Int32(100000)
    distance[unsafe_offset=0] = d0
    for x in range(1, N):
        d0 = Int32(0) if field[unsafe_offset=x] >= threshold else d0 + Int32(1)
        distance[unsafe_offset=x] = d0
    for y in range(1, N):
        var row = y * N
        var prev = row - N
        var v = Int32(0) if field[unsafe_offset=row] >= threshold else min(Int32(100000), distance[unsafe_offset=prev] + Int32(1))
        distance[unsafe_offset=row] = v
        for x in range(1, N):
            var i = row + x
            if field[unsafe_offset=i] >= threshold:
                v = Int32(0)
            else:
                v = min(v + Int32(1), distance[unsafe_offset=prev + x] + Int32(1))
            distance[unsafe_offset=i] = v
    comptime INV11 = 1.0 / 11.0
    var base_r = Int32(radius + 11)
    var last_row = (N - 1) * N
    var v_last = distance[unsafe_offset=last_row + N - 1]
    output[unsafe_offset=last_row + N - 1] = Float64(max(Int32(0), min(Int32(11), base_r - v_last))) * INV11
    for xx in range(1, N):
        var x = N - 1 - xx
        var i = last_row + x
        v_last = min(distance[unsafe_offset=i], v_last + Int32(1))
        distance[unsafe_offset=i] = v_last
        output[unsafe_offset=i] = Float64(max(Int32(0), min(Int32(11), base_r - v_last))) * INV11
    for yy in range(1, N):
        var y = N - 1 - yy
        var row = y * N
        var next = row + N
        var i_end = row + N - 1
        var v = min(distance[unsafe_offset=i_end], distance[unsafe_offset=next + N - 1] + Int32(1))
        distance[unsafe_offset=i_end] = v
        output[unsafe_offset=i_end] = Float64(max(Int32(0), min(Int32(11), base_r - v))) * INV11
        for xx in range(1, N):
            var x = N - 1 - xx
            var i = row + x
            v = min(distance[unsafe_offset=i], min(v + Int32(1), distance[unsafe_offset=next + x] + Int32(1)))
            distance[unsafe_offset=i] = v
            output[unsafe_offset=i] = Float64(max(Int32(0), min(Int32(11), base_r - v))) * INV11


def dilated_mask[SIZE: Int = 192](field: F64Ptr, output: F64Ptr, distance: IndexPtr, threshold: Float64 = 10.0, radius: Int = 4):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var has_wet = False
    for i in range(PIXELS):
        if field[unsafe_offset=i] >= threshold:
            has_wet = True
            break
    if not has_wet:
        # pySTEPS normalizes this all-zero mask by its zero maximum.
        for i in range(PIXELS):
            output[unsafe_offset=i] = nan[DType.float64]()
        return
    # Top row
    var d0 = 0 if field[unsafe_offset=0] >= threshold else 100000
    distance[unsafe_offset=0] = d0
    for x in range(1, N):
        d0 = 0 if field[unsafe_offset=x] >= threshold else d0 + 1
        distance[unsafe_offset=x] = d0
    # Remaining rows top-down
    for y in range(1, N):
        var row = y * N
        var prev = row - N
        var v = 0 if field[unsafe_offset=row] >= threshold else min(100000, distance[unsafe_offset=prev] + 1)
        distance[unsafe_offset=row] = v
        for x in range(1, N):
            var i = row + x
            if field[unsafe_offset=i] >= threshold:
                v = 0
            else:
                v = min(v + 1, distance[unsafe_offset=prev + x] + 1)
            distance[unsafe_offset=i] = v
    # Bottom row + remaining rows bottom-up
    comptime INV11 = 1.0 / 11.0
    var base_r = radius + 11
    var last_row = (N - 1) * N
    var v_last = distance[unsafe_offset=last_row + N - 1]
    output[unsafe_offset=last_row + N - 1] = Float64(max(0, min(11, base_r - v_last))) * INV11
    for xx in range(1, N):
        var x = N - 1 - xx
        var i = last_row + x
        v_last = min(distance[unsafe_offset=i], v_last + 1)
        distance[unsafe_offset=i] = v_last
        output[unsafe_offset=i] = Float64(max(0, min(11, base_r - v_last))) * INV11
    for yy in range(1, N):
        var y = N - 1 - yy
        var row = y * N
        var next = row + N
        var i_end = row + N - 1
        var v = min(distance[unsafe_offset=i_end], distance[unsafe_offset=next + N - 1] + 1)
        distance[unsafe_offset=i_end] = v
        output[unsafe_offset=i_end] = Float64(max(0, min(11, base_r - v))) * INV11
        for xx in range(1, N):
            var x = N - 1 - xx
            var i = row + x
            v = min(distance[unsafe_offset=i], min(v + 1, distance[unsafe_offset=next + x] + 1))
            distance[unsafe_offset=i] = v
            output[unsafe_offset=i] = Float64(max(0, min(11, base_r - v))) * INV11


@inline(.always)
def float64_to_sortable_u64(v: Float64) -> UInt64:
    var bits = bitcast[DType.uint64](v)
    var mask = UInt64(0xffffffffffffffff) if (bits >> 63) != 0 else UInt64(0x8000000000000000)
    return bits ^ mask


def radix_sort_pairs(
    keys0: U64Ptr, keys1: U64Ptr, idx0: I32Ptr, idx1: I32Ptr, count: Int
) -> Bool:
    """Sort (UInt64 key, Int32 index) in ascending key order.
    Returns True if final sorted arrays are in (keys1, idx1), False if in (keys0, idx0).
    Uses 4-pass 8-bit LSB radix sort on the top 32 bits (skipping constant bytes)
    followed by an exact 64-bit insertion-sort fixup.
    """
    if count <= 1:
        return False
    var in_alt = False
    var hist = List[Int32](length=256, fill=0)
    var hp = hist.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for byte_idx in range(4, 8):
        var shift = UInt64(byte_idx * 8)
        var sk = keys1 if in_alt else keys0
        var dk = keys0 if in_alt else keys1
        var si = idx1 if in_alt else idx0
        var di = idx0 if in_alt else idx1
        for b in range(256):
            hp[unsafe_offset=b] = 0
        for i in range(count):
            var bucket = Int((sk[unsafe_offset=i] >> shift) & 0xFF)
            hp[unsafe_offset=bucket] += 1
        var first_bucket = Int((sk[unsafe_offset=0] >> shift) & 0xFF)
        if Int(hp[unsafe_offset=first_bucket]) == count:
            continue
        var total = Int32(0)
        for b in range(256):
            var c = hp[unsafe_offset=b]
            hp[unsafe_offset=b] = total
            total += c
        for i in range(count):
            var k = sk[unsafe_offset=i]
            var bucket = Int((k >> shift) & 0xFF)
            var pos = Int(hp[unsafe_offset=bucket])
            hp[unsafe_offset=bucket] = Int32(pos + 1)
            dk[unsafe_offset=pos] = k
            di[unsafe_offset=pos] = si[unsafe_offset=i]
        in_alt = not in_alt
    var fk = keys1 if in_alt else keys0
    var fi = idx1 if in_alt else idx0
    for i in range(1, count):
        var k = fk[unsafe_offset=i]
        if k < fk[unsafe_offset=i - 1]:
            var ix = fi[unsafe_offset=i]
            var j = i - 1
            while j >= 0 and fk[unsafe_offset=j] > k:
                fk[unsafe_offset=j + 1] = fk[unsafe_offset=j]
                fi[unsafe_offset=j + 1] = fi[unsafe_offset=j]
                j -= 1
            fk[unsafe_offset=j + 1] = k
            fi[unsafe_offset=j + 1] = ix
    _ = hist
    return in_alt


def sort_indices(values: F64Ptr, order: IndexPtr, left: Int, right: Int):
    var count = right - left + 1
    if count <= 1:
        return
    var keys0 = List[UInt64](length=count, fill=0)
    var keys1 = List[UInt64](length=count, fill=0)
    var idx0 = List[Int32](length=count, fill=0)
    var idx1 = List[Int32](length=count, fill=0)
    var k0 = keys0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var k1 = keys1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var i0 = idx0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var i1 = idx1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(count):
        var idx = order[unsafe_offset=left + i]
        k0[unsafe_offset=i] = float64_to_sortable_u64(values[unsafe_offset=idx])
        i0[unsafe_offset=i] = Int32(idx)
    var in_alt = radix_sort_pairs(k0, k1, i0, i1, count)
    var fi = i1 if in_alt else i0
    for i in range(count):
        order[unsafe_offset=left + i] = Int(fi[unsafe_offset=i])
    _ = keys0
    _ = keys1
    _ = idx0
    _ = idx1


def mask_and_probability_match_fast[SIZE: Int = 192](
    field: F64Ptr, mask: U8Ptr, target_sorted: F64Ptr, low: Float64, target_wet: Int,
    keys0: U64Ptr, keys1: U64Ptr, idx0: I32Ptr, idx1: I32Ptr, output: F64Ptr,
):
    """Fused UInt8 mask application + wet-only radix sort + CDF matching (skips field read when mask==0)."""
    comptime PIXELS = SIZE * SIZE
    comptime INV11 = 1.0 / 11.0
    var target_min = target_sorted[unsafe_offset=0]
    var wet = 0
    for i in range(PIXELS):
        var mv = mask[unsafe_offset=i]
        if mv == UInt8(0):
            output[unsafe_offset=i] = target_min
        else:
            var v: Float64
            if mv == UInt8(11):
                v = field[unsafe_offset=i]
            elif mv == UInt8(255):
                v = nan[DType.float64]()
            else:
                v = low + (field[unsafe_offset=i] - low) * (Float64(mv) * INV11)
            if v > low:
                keys0[unsafe_offset=wet] = float64_to_sortable_u64(v)
                idx0[unsafe_offset=wet] = Int32(i)
                wet += 1
            else:
                output[unsafe_offset=i] = target_min
    var cutoff = target_min
    if target_wet > wet:
        var rank = (1.0 - Float64(wet) / Float64(PIXELS)) * Float64(PIXELS - 1)
        var r = Int(floor(rank))
        var fraction = rank - Float64(r)
        cutoff = target_sorted[unsafe_offset=r] * (1.0 - fraction) + target_sorted[unsafe_offset=min(r + 1, PIXELS - 1)] * fraction
    var in_alt = radix_sort_pairs(keys0, keys1, idx0, idx1, wet)
    var fi = idx1 if in_alt else idx0
    var dry = PIXELS - wet
    for r in range(wet):
        var rank = dry + r
        var value = target_sorted[unsafe_offset=rank]
        if value < cutoff:
            value = target_min
        output[unsafe_offset=Int(fi[unsafe_offset=r])] = value


def probability_match_fast[SIZE: Int = 192](
    field: F64Ptr, target_sorted: F64Ptr, low: Float64, target_wet: Int,
    keys0: U64Ptr, keys1: U64Ptr, idx0: I32Ptr, idx1: I32Ptr, output: F64Ptr,
):
    comptime PIXELS = SIZE * SIZE
    var target_min = target_sorted[unsafe_offset=0]
    var wet = 0
    for i in range(PIXELS):
        var v = field[unsafe_offset=i]
        if v > low:
            keys0[unsafe_offset=wet] = float64_to_sortable_u64(v)
            idx0[unsafe_offset=wet] = Int32(i)
            wet += 1
        else:
            output[unsafe_offset=i] = target_min
    var cutoff = target_min
    if target_wet > wet:
        var rank = (1.0 - Float64(wet) / Float64(PIXELS)) * Float64(PIXELS - 1)
        var r = Int(floor(rank))
        var fraction = rank - Float64(r)
        cutoff = target_sorted[unsafe_offset=r] * (1.0 - fraction) + target_sorted[unsafe_offset=min(r + 1, PIXELS - 1)] * fraction
    var in_alt = radix_sort_pairs(keys0, keys1, idx0, idx1, wet)
    var fi = idx1 if in_alt else idx0
    var dry = PIXELS - wet
    for r in range(wet):
        var rank = dry + r
        var value = target_sorted[unsafe_offset=rank]
        if value < cutoff:
            value = target_min
        output[unsafe_offset=Int(fi[unsafe_offset=r])] = value


def probability_match[SIZE: Int = 192](field: F64Ptr, target_sorted: F64Ptr, order: IndexPtr, output: F64Ptr):
    comptime PIXELS = SIZE * SIZE
    var low = minimum[SIZE](field)
    var target_min = target_sorted[unsafe_offset=0]
    var target_wet = 0
    for i in range(PIXELS):
        target_wet += Int(target_sorted[unsafe_offset=i] > target_min)
    var keys0 = List[UInt64](length=PIXELS, fill=0)
    var keys1 = List[UInt64](length=PIXELS, fill=0)
    var idx0 = List[Int32](length=PIXELS, fill=0)
    var idx1 = List[Int32](length=PIXELS, fill=0)
    probability_match_fast[SIZE](
        field, target_sorted, low, target_wet,
        keys0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        keys1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        idx0.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        idx1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        output,
    )
    _ = keys0
    _ = keys1
    _ = idx0
    _ = idx1
