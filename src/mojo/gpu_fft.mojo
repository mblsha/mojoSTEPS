# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""Native MAX GPU mixed-radix 192x192 FFT primitives and focused probes.

Each complex value uses two float32 components per real/imaginary part. This
keeps approximately 48 significant bits without requiring native GPU float64.
The CPU forecast implementation is unchanged.
"""

from native_config import RuntimeOptions, merge_passes
from std.math import cos, sin, fma
from std.memory import unsafe_stack_allocation
from std.runtime import initialize_runtime
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext, DeviceBuffer
from native_fft import F64Ptr, N, PIXELS

comptime D2 = SIMD[DType.float32, 2]
comptime C4 = SIMD[DType.float32, 4]


@inline(.always)
def dd_add(a: D2, b: D2) -> D2:
    var s = a[0] + b[0]
    var v = s - a[0]
    var error = (a[0] - (s - v)) + (b[0] - v)
    error += a[1] + b[1]
    var hi = s + error
    return D2(hi, error - (hi - s))


@inline(.always)
def dd_mul(a: D2, b: D2) -> D2:
    var product = a[0] * b[0]
    var error = fma(a[0], b[0], -product)
    error += a[0] * b[1] + a[1] * b[0]
    var hi = product + error
    return D2(hi, error - (hi - product))


@inline(.always)
def complex_add(a: C4, b: C4) -> C4:
    var r = dd_add(D2(a[0], a[1]), D2(b[0], b[1]))
    var i = dd_add(D2(a[2], a[3]), D2(b[2], b[3]))
    return C4(r[0], r[1], i[0], i[1])


@inline(.always)
def complex_mul(a: C4, b: C4) -> C4:
    var ar = D2(a[0], a[1])
    var ai = D2(a[2], a[3])
    var br = D2(b[0], b[1])
    var bi = D2(b[2], b[3])
    var r = dd_add(dd_mul(ar, br), -dd_mul(ai, bi))
    var i = dd_add(dd_mul(ar, bi), dd_mul(ai, br))
    return C4(r[0], r[1], i[0], i[1])


@inline(.always)
def load_complex(p: MutPointer[Float32, MutAnyOrigin], i: Int) -> C4:
    return p.unsafe_load[width=4](4 * i)


@inline(.always)
def store_complex(p: MutPointer[Float32, MutAnyOrigin], i: Int, v: C4):
    p.unsafe_store[width=4](4 * i, v)


@inline(.always)
def mul_j[INV: Bool](a: C4) -> C4:
    # Forward (INV=False): multiply by -i => (im, -re)
    # Inverse (INV=True):  multiply by +i => (-im, re)
    comptime if INV:
        return C4(-a[2], -a[3], a[0], a[1])
    else:
        return C4(a[2], a[3], -a[0], -a[1])


@inline(.always)
def mul_w8_1[INV: Bool](a: C4) -> C4:
    # W8^1: Forward = c*(1 - i), Inverse = c*(1 + i), c = sqrt(2)/2
    comptime S = 0.707106781186547524400844362104849039
    comptime C = D2(Float32(S), Float32(S - Float64(Float32(S))))
    var ar = D2(a[0], a[1])
    var ai = D2(a[2], a[3])
    comptime if INV:
        var r = dd_mul(dd_add(ar, -ai), C)
        var i = dd_mul(dd_add(ar, ai), C)
        return C4(r[0], r[1], i[0], i[1])
    else:
        var r = dd_mul(dd_add(ar, ai), C)
        var i = dd_mul(dd_add(ai, -ar), C)
        return C4(r[0], r[1], i[0], i[1])


@inline(.always)
def mul_w8_3[INV: Bool](a: C4) -> C4:
    # W8^3: Forward = c*(-1 - i), Inverse = c*(-1 + i), c = sqrt(2)/2
    comptime S = 0.707106781186547524400844362104849039
    comptime C = D2(Float32(S), Float32(S - Float64(Float32(S))))
    var ar = D2(a[0], a[1])
    var ai = D2(a[2], a[3])
    comptime if INV:
        var r = dd_mul(dd_add(-ar, -ai), C)
        var i = dd_mul(dd_add(ar, -ai), C)
        return C4(r[0], r[1], i[0], i[1])
    else:
        var r = dd_mul(dd_add(ai, -ar), C)
        var i = dd_mul(dd_add(-ar, -ai), C)
        return C4(r[0], r[1], i[0], i[1])


@inline(.always)
def dft8[INV: Bool](
    a0: C4, a1: C4, a2: C4, a3: C4, a4: C4, a5: C4, a6: C4, a7: C4,
    mut y0: C4, mut y1: C4, mut y2: C4, mut y3: C4,
    mut y4: C4, mut y5: C4, mut y6: C4, mut y7: C4,
):
    var e0 = complex_add(a0, a4)
    var e1 = complex_add(a0, -a4)
    var e2 = complex_add(a2, a6)
    var e3 = mul_j[INV](complex_add(a2, -a6))
    var E0 = complex_add(e0, e2)
    var E2 = complex_add(e0, -e2)
    var E1 = complex_add(e1, e3)
    var E3 = complex_add(e1, -e3)

    var o0 = complex_add(a1, a5)
    var o1 = complex_add(a1, -a5)
    var o2 = complex_add(a3, a7)
    var o3 = mul_j[INV](complex_add(a3, -a7))
    var O0 = complex_add(o0, o2)
    var O2 = mul_j[INV](complex_add(o0, -o2))
    var O1 = mul_w8_1[INV](complex_add(o1, o3))
    var O3 = mul_w8_3[INV](complex_add(o1, -o3))

    y0 = complex_add(E0, O0)
    y4 = complex_add(E0, -O0)
    y1 = complex_add(E1, O1)
    y5 = complex_add(E1, -O1)
    y2 = complex_add(E2, O2)
    y6 = complex_add(E2, -O2)
    y3 = complex_add(E3, O3)
    y7 = complex_add(E3, -O3)


@inline(.always)
def dft3[INV: Bool](a0: C4, a1: C4, a2: C4, mut y0: C4, mut y1: C4, mut y2: C4):
    # W3^1 = -0.5 - i*sqrt(3)/2 (forward), -0.5 + i*sqrt(3)/2 (inverse)
    comptime S3 = 0.866025403784438646763723170752936183
    comptime S = D2(Float32(S3), Float32(S3 - Float64(Float32(S3))))
    var t1 = complex_add(a1, a2)
    var t2 = complex_add(a1, -a2)
    y0 = complex_add(a0, t1)
    var half_t1 = C4(-0.5 * t1[0], -0.5 * t1[1], -0.5 * t1[2], -0.5 * t1[3])
    var m1 = complex_add(a0, half_t1)
    var sr = dd_mul(D2(t2[0], t2[1]), S)
    var si = dd_mul(D2(t2[2], t2[3]), S)
    var m2 = mul_j[INV](C4(sr[0], sr[1], si[0], si[1]))
    y1 = complex_add(m1, m2)
    y2 = complex_add(m1, -m2)


def fft_rows_512[INV: Bool](
    source: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin],
    twiddles: MutPointer[Float32, MutAnyOrigin],
):
    """Coalesced 512-point row FFT: 2 rows per threadgroup (block_dim=128), Stockham Radix-8."""
    var tid = thread_idx.x
    var row_local = tid >> 6
    var t = tid & 63
    var global_row = block_idx.x * 2 + row_local
    var base = global_row * 512
    var shared = unsafe_stack_allocation[1024, C4, address_space=.SHARED]()
    var sbase = row_local * 512

    # Stage 0: L = 1, stride = 64 (coalesced loads)
    var a0 = load_complex(source, base + t)
    var a1 = load_complex(source, base + 64 + t)
    var a2 = load_complex(source, base + 128 + t)
    var a3 = load_complex(source, base + 192 + t)
    var a4 = load_complex(source, base + 256 + t)
    var a5 = load_complex(source, base + 320 + t)
    var a6 = load_complex(source, base + 384 + t)
    var a7 = load_complex(source, base + 448 + t)
    var y0 = C4(0); var y1 = C4(0); var y2 = C4(0); var y3 = C4(0)
    var y4 = C4(0); var y5 = C4(0); var y6 = C4(0); var y7 = C4(0)
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    shared[sbase + 8 * t + 0] = y0
    shared[sbase + 8 * t + 1] = y1
    shared[sbase + 8 * t + 2] = y2
    shared[sbase + 8 * t + 3] = y3
    shared[sbase + 8 * t + 4] = y4
    shared[sbase + 8 * t + 5] = y5
    shared[sbase + 8 * t + 6] = y6
    shared[sbase + 8 * t + 7] = y7
    barrier()

    # Stage 1: L = 8, j = t % 8, k = t // 8
    var j1 = t & 7
    var k1 = t >> 3
    a0 = shared[sbase + t]
    a1 = complex_mul(shared[sbase + 64 + t], load_complex(twiddles, 1 * j1 * 8))
    a2 = complex_mul(shared[sbase + 128 + t], load_complex(twiddles, 2 * j1 * 8))
    a3 = complex_mul(shared[sbase + 192 + t], load_complex(twiddles, 3 * j1 * 8))
    a4 = complex_mul(shared[sbase + 256 + t], load_complex(twiddles, 4 * j1 * 8))
    a5 = complex_mul(shared[sbase + 320 + t], load_complex(twiddles, 5 * j1 * 8))
    a6 = complex_mul(shared[sbase + 384 + t], load_complex(twiddles, 6 * j1 * 8))
    a7 = complex_mul(shared[sbase + 448 + t], load_complex(twiddles, 7 * j1 * 8))
    barrier()
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    var o1 = sbase + k1 * 64 + j1
    shared[o1 + 0] = y0
    shared[o1 + 8] = y1
    shared[o1 + 16] = y2
    shared[o1 + 24] = y3
    shared[o1 + 32] = y4
    shared[o1 + 40] = y5
    shared[o1 + 48] = y6
    shared[o1 + 56] = y7
    barrier()

    # Stage 2: L = 64, j = t, k = 0 (coalesced stores)
    a0 = shared[sbase + t]
    a1 = complex_mul(shared[sbase + 64 + t], load_complex(twiddles, 1 * t))
    a2 = complex_mul(shared[sbase + 128 + t], load_complex(twiddles, 2 * t))
    a3 = complex_mul(shared[sbase + 192 + t], load_complex(twiddles, 3 * t))
    a4 = complex_mul(shared[sbase + 256 + t], load_complex(twiddles, 4 * t))
    a5 = complex_mul(shared[sbase + 320 + t], load_complex(twiddles, 5 * t))
    a6 = complex_mul(shared[sbase + 384 + t], load_complex(twiddles, 6 * t))
    a7 = complex_mul(shared[sbase + 448 + t], load_complex(twiddles, 7 * t))
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    store_complex(output, base + t, y0)
    store_complex(output, base + 64 + t, y1)
    store_complex(output, base + 128 + t, y2)
    store_complex(output, base + 192 + t, y3)
    store_complex(output, base + 256 + t, y4)
    store_complex(output, base + 320 + t, y5)
    store_complex(output, base + 384 + t, y6)
    store_complex(output, base + 448 + t, y7)


def fft_cols_512[INV: Bool](
    source: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin],
    twiddles: MutPointer[Float32, MutAnyOrigin],
):
    """Coalesced 512-point column FFT: 4 adjacent columns per threadgroup (block_dim=256), Stockham Radix-8."""
    var tid = thread_idx.x
    var col_local = tid & 3
    var t = tid >> 2
    var col_group = block_idx.x % 128
    var batch = block_idx.x // 128
    var col = col_group * 4 + col_local
    var base = batch * (512 * 512) + col
    var shared = unsafe_stack_allocation[2048, C4, address_space=.SHARED]()

    # Stage 0: L = 1, stride = 64 (4 adjacent threads read 4 adjacent C4 = 64B coalesced!)
    var a0 = load_complex(source, base + (0 + t) * 512)
    var a1 = load_complex(source, base + (64 + t) * 512)
    var a2 = load_complex(source, base + (128 + t) * 512)
    var a3 = load_complex(source, base + (192 + t) * 512)
    var a4 = load_complex(source, base + (256 + t) * 512)
    var a5 = load_complex(source, base + (320 + t) * 512)
    var a6 = load_complex(source, base + (384 + t) * 512)
    var a7 = load_complex(source, base + (448 + t) * 512)
    var y0 = C4(0); var y1 = C4(0); var y2 = C4(0); var y3 = C4(0)
    var y4 = C4(0); var y5 = C4(0); var y6 = C4(0); var y7 = C4(0)
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    shared[(8 * t + 0) * 4 + col_local] = y0
    shared[(8 * t + 1) * 4 + col_local] = y1
    shared[(8 * t + 2) * 4 + col_local] = y2
    shared[(8 * t + 3) * 4 + col_local] = y3
    shared[(8 * t + 4) * 4 + col_local] = y4
    shared[(8 * t + 5) * 4 + col_local] = y5
    shared[(8 * t + 6) * 4 + col_local] = y6
    shared[(8 * t + 7) * 4 + col_local] = y7
    barrier()

    # Stage 1: L = 8
    var j1 = t & 7
    var k1 = t >> 3
    a0 = shared[(0 + t) * 4 + col_local]
    a1 = complex_mul(shared[(64 + t) * 4 + col_local], load_complex(twiddles, 1 * j1 * 8))
    a2 = complex_mul(shared[(128 + t) * 4 + col_local], load_complex(twiddles, 2 * j1 * 8))
    a3 = complex_mul(shared[(192 + t) * 4 + col_local], load_complex(twiddles, 3 * j1 * 8))
    a4 = complex_mul(shared[(256 + t) * 4 + col_local], load_complex(twiddles, 4 * j1 * 8))
    a5 = complex_mul(shared[(320 + t) * 4 + col_local], load_complex(twiddles, 5 * j1 * 8))
    a6 = complex_mul(shared[(384 + t) * 4 + col_local], load_complex(twiddles, 6 * j1 * 8))
    a7 = complex_mul(shared[(448 + t) * 4 + col_local], load_complex(twiddles, 7 * j1 * 8))
    barrier()
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    var o1 = k1 * 64 + j1
    shared[(o1 + 0) * 4 + col_local] = y0
    shared[(o1 + 8) * 4 + col_local] = y1
    shared[(o1 + 16) * 4 + col_local] = y2
    shared[(o1 + 24) * 4 + col_local] = y3
    shared[(o1 + 32) * 4 + col_local] = y4
    shared[(o1 + 40) * 4 + col_local] = y5
    shared[(o1 + 48) * 4 + col_local] = y6
    shared[(o1 + 56) * 4 + col_local] = y7
    barrier()

    # Stage 2: L = 64 (4 adjacent threads write 4 adjacent C4 = 64B coalesced!)
    a0 = shared[(0 + t) * 4 + col_local]
    a1 = complex_mul(shared[(64 + t) * 4 + col_local], load_complex(twiddles, 1 * t))
    a2 = complex_mul(shared[(128 + t) * 4 + col_local], load_complex(twiddles, 2 * t))
    a3 = complex_mul(shared[(192 + t) * 4 + col_local], load_complex(twiddles, 3 * t))
    a4 = complex_mul(shared[(256 + t) * 4 + col_local], load_complex(twiddles, 4 * t))
    a5 = complex_mul(shared[(320 + t) * 4 + col_local], load_complex(twiddles, 5 * t))
    a6 = complex_mul(shared[(384 + t) * 4 + col_local], load_complex(twiddles, 6 * t))
    a7 = complex_mul(shared[(448 + t) * 4 + col_local], load_complex(twiddles, 7 * t))
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    store_complex(output, base + (0 + t) * 512, y0)
    store_complex(output, base + (64 + t) * 512, y1)
    store_complex(output, base + (128 + t) * 512, y2)
    store_complex(output, base + (192 + t) * 512, y3)
    store_complex(output, base + (256 + t) * 512, y4)
    store_complex(output, base + (320 + t) * 512, y5)
    store_complex(output, base + (384 + t) * 512, y6)
    store_complex(output, base + (448 + t) * 512, y7)


def fft_rows_192[INV: Bool](
    source: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin],
    twiddles: MutPointer[Float32, MutAnyOrigin],
):
    """Coalesced 192-point row FFT: 4 rows per threadgroup (block_dim=96), Stockham 8x8x3."""
    var tid = thread_idx.x
    var row_local = tid // 24
    var t = tid % 24
    var global_row = block_idx.x * 4 + row_local
    var base = global_row * 192
    var shared = unsafe_stack_allocation[768, C4, address_space=.SHARED]()
    var sbase = row_local * 192

    # Stage 0: Radix-8, L = 1, stride = 24
    var a0 = load_complex(source, base + 0 + t)
    var a1 = load_complex(source, base + 24 + t)
    var a2 = load_complex(source, base + 48 + t)
    var a3 = load_complex(source, base + 72 + t)
    var a4 = load_complex(source, base + 96 + t)
    var a5 = load_complex(source, base + 120 + t)
    var a6 = load_complex(source, base + 144 + t)
    var a7 = load_complex(source, base + 168 + t)
    var y0 = C4(0); var y1 = C4(0); var y2 = C4(0); var y3 = C4(0)
    var y4 = C4(0); var y5 = C4(0); var y6 = C4(0); var y7 = C4(0)
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    shared[sbase + 8 * t + 0] = y0
    shared[sbase + 8 * t + 1] = y1
    shared[sbase + 8 * t + 2] = y2
    shared[sbase + 8 * t + 3] = y3
    shared[sbase + 8 * t + 4] = y4
    shared[sbase + 8 * t + 5] = y5
    shared[sbase + 8 * t + 6] = y6
    shared[sbase + 8 * t + 7] = y7
    barrier()

    # Stage 1: Radix-8, L = 8, j = t % 8, k = t // 8
    var j1 = t & 7
    var k1 = t >> 3
    a0 = shared[sbase + 0 + t]
    a1 = complex_mul(shared[sbase + 24 + t], load_complex(twiddles, 1 * j1 * 3))
    a2 = complex_mul(shared[sbase + 48 + t], load_complex(twiddles, 2 * j1 * 3))
    a3 = complex_mul(shared[sbase + 72 + t], load_complex(twiddles, 3 * j1 * 3))
    a4 = complex_mul(shared[sbase + 96 + t], load_complex(twiddles, 4 * j1 * 3))
    a5 = complex_mul(shared[sbase + 120 + t], load_complex(twiddles, 5 * j1 * 3))
    a6 = complex_mul(shared[sbase + 144 + t], load_complex(twiddles, 6 * j1 * 3))
    a7 = complex_mul(shared[sbase + 168 + t], load_complex(twiddles, 7 * j1 * 3))
    barrier()
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    var o1 = sbase + k1 * 64 + j1
    shared[o1 + 0] = y0
    shared[o1 + 8] = y1
    shared[o1 + 16] = y2
    shared[o1 + 24] = y3
    shared[o1 + 32] = y4
    shared[o1 + 40] = y5
    shared[o1 + 48] = y6
    shared[o1 + 56] = y7
    barrier()

    # Stage 2: Radix-3, L = 64 (256 butterflies across 96 threads)
    var u = tid
    while u < 256:
        var rl = u >> 6
        var j2 = u & 63
        var sb = rl * 192
        var gb = (block_idx.x * 4 + rl) * 192
        var b0 = shared[sb + j2]
        var b1 = complex_mul(shared[sb + 64 + j2], load_complex(twiddles, j2))
        var b2 = complex_mul(shared[sb + 128 + j2], load_complex(twiddles, 2 * j2))
        var z0 = C4(0); var z1 = C4(0); var z2 = C4(0)
        dft3[INV](b0, b1, b2, z0, z1, z2)
        store_complex(output, gb + j2, z0)
        store_complex(output, gb + 64 + j2, z1)
        store_complex(output, gb + 128 + j2, z2)
        u += 96


def fft_cols_192[INV: Bool](
    source: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin],
    twiddles: MutPointer[Float32, MutAnyOrigin],
):
    """Coalesced 192-point column FFT: 4 adjacent columns per threadgroup (block_dim=96), Stockham 8x8x3."""
    var tid = thread_idx.x
    var col_local = tid & 3
    var t = tid >> 2
    var col_group = block_idx.x % 48
    var batch = block_idx.x // 48
    var col = col_group * 4 + col_local
    var base = batch * (192 * 192) + col
    var shared = unsafe_stack_allocation[768, C4, address_space=.SHARED]()

    # Stage 0: Radix-8, L = 1, stride = 24
    var a0 = load_complex(source, base + (0 + t) * 192)
    var a1 = load_complex(source, base + (24 + t) * 192)
    var a2 = load_complex(source, base + (48 + t) * 192)
    var a3 = load_complex(source, base + (72 + t) * 192)
    var a4 = load_complex(source, base + (96 + t) * 192)
    var a5 = load_complex(source, base + (120 + t) * 192)
    var a6 = load_complex(source, base + (144 + t) * 192)
    var a7 = load_complex(source, base + (168 + t) * 192)
    var y0 = C4(0); var y1 = C4(0); var y2 = C4(0); var y3 = C4(0)
    var y4 = C4(0); var y5 = C4(0); var y6 = C4(0); var y7 = C4(0)
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    shared[(8 * t + 0) * 4 + col_local] = y0
    shared[(8 * t + 1) * 4 + col_local] = y1
    shared[(8 * t + 2) * 4 + col_local] = y2
    shared[(8 * t + 3) * 4 + col_local] = y3
    shared[(8 * t + 4) * 4 + col_local] = y4
    shared[(8 * t + 5) * 4 + col_local] = y5
    shared[(8 * t + 6) * 4 + col_local] = y6
    shared[(8 * t + 7) * 4 + col_local] = y7
    barrier()

    # Stage 1: Radix-8, L = 8
    var j1 = t & 7
    var k1 = t >> 3
    a0 = shared[(0 + t) * 4 + col_local]
    a1 = complex_mul(shared[(24 + t) * 4 + col_local], load_complex(twiddles, 1 * j1 * 3))
    a2 = complex_mul(shared[(48 + t) * 4 + col_local], load_complex(twiddles, 2 * j1 * 3))
    a3 = complex_mul(shared[(72 + t) * 4 + col_local], load_complex(twiddles, 3 * j1 * 3))
    a4 = complex_mul(shared[(96 + t) * 4 + col_local], load_complex(twiddles, 4 * j1 * 3))
    a5 = complex_mul(shared[(120 + t) * 4 + col_local], load_complex(twiddles, 5 * j1 * 3))
    a6 = complex_mul(shared[(144 + t) * 4 + col_local], load_complex(twiddles, 6 * j1 * 3))
    a7 = complex_mul(shared[(168 + t) * 4 + col_local], load_complex(twiddles, 7 * j1 * 3))
    barrier()
    dft8[INV](a0, a1, a2, a3, a4, a5, a6, a7, y0, y1, y2, y3, y4, y5, y6, y7)
    var o1 = k1 * 64 + j1
    shared[(o1 + 0) * 4 + col_local] = y0
    shared[(o1 + 8) * 4 + col_local] = y1
    shared[(o1 + 16) * 4 + col_local] = y2
    shared[(o1 + 24) * 4 + col_local] = y3
    shared[(o1 + 32) * 4 + col_local] = y4
    shared[(o1 + 40) * 4 + col_local] = y5
    shared[(o1 + 48) * 4 + col_local] = y6
    shared[(o1 + 56) * 4 + col_local] = y7
    barrier()

    # Stage 2: Radix-3, L = 64 (256 butterflies across 96 threads, coalesced 4-column stores!)
    var u = tid
    while u < 256:
        var cl = u & 3
        var j2 = u >> 2
        var gb = batch * (192 * 192) + col_group * 4 + cl
        var b0 = shared[j2 * 4 + cl]
        var b1 = complex_mul(shared[(64 + j2) * 4 + cl], load_complex(twiddles, j2))
        var b2 = complex_mul(shared[(128 + j2) * 4 + cl], load_complex(twiddles, 2 * j2))
        var z0 = C4(0); var z1 = C4(0); var z2 = C4(0)
        dft3[INV](b0, b1, b2, z0, z1, z2)
        store_complex(output, gb + j2 * 192, z0)
        store_complex(output, gb + (64 + j2) * 192, z1)
        store_complex(output, gb + (128 + j2) * 192, z2)
        u += 96


def enqueue_fft_2d[SIZE: Int, INV: Bool](
    context: DeviceContext,
    src: DeviceBuffer[DType.float32],
    tmp: DeviceBuffer[DType.float32],
    dst: DeviceBuffer[DType.float32],
    twiddles: DeviceBuffer[DType.float32],
    batches: Int,
) raises:
    comptime if SIZE == 512:
        context.enqueue_function[fft_rows_512[INV]](src, tmp, twiddles, grid_dim=batches * 256, block_dim=128)
        context.enqueue_function[fft_cols_512[INV]](tmp, dst, twiddles, grid_dim=batches * 128, block_dim=256)
    elif SIZE == 192:
        context.enqueue_function[fft_rows_192[INV]](src, tmp, twiddles, grid_dim=batches * 48, block_dim=96)
        context.enqueue_function[fft_cols_192[INV]](tmp, dst, twiddles, grid_dim=batches * 48, block_dim=96)
    else:
        context.enqueue_function[fft_axis[SIZE]](src, tmp, twiddles, grid_dim=batches * SIZE, block_dim=SIZE)
        context.enqueue_function[fft_axis[SIZE]](tmp, dst, twiddles, grid_dim=batches * SIZE, block_dim=SIZE)


def fft_axis[SIZE: Int = 192](
    source: MutPointer[Float32, MutAnyOrigin],
    output: MutPointer[Float32, MutAnyOrigin],
    twiddles: MutPointer[Float32, MutAnyOrigin],
):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime if N == 192:
        var t = thread_idx.x
        var line = block_idx.x % N
        var batch = block_idx.x // N
        var group = t // 64
        var k = t % 64
        var reverse = 0
        var bits = k
        comptime for _ in range(6):
            reverse = (reverse << 1) | (bits & 1)
            bits >>= 1
        var shared = unsafe_stack_allocation[N, C4, address_space=.SHARED]()
        shared[t] = load_complex(source, batch * PIXELS + line * N + 3 * reverse + group)
        barrier()
        comptime for stage in range(6):
            comptime half = 1 << stage
            # One lane computes both butterfly outputs, sharing the expensive
            # paired-float complex product instead of repeating it twice.
            var base = group * 64 + (k // half) * (2 * half)
            var j = k % half
            var upper = C4(0)
            var lower = C4(0)
            if k < 32:
                var a = shared[base + j]
                var b = complex_mul(shared[base + j + half], load_complex(twiddles, j * (192 // (2 * half))))
                upper = complex_add(a, b)
                lower = complex_add(a, -b)
            barrier()
            if k < 32:
                shared[base + j] = upper
                shared[base + j + half] = lower
            barrier()
        var a = shared[t % 64]
        var b = complex_mul(shared[64 + t % 64], load_complex(twiddles, t))
        var c = complex_mul(shared[128 + t % 64], load_complex(twiddles, (2 * t) % 192))
        var result = complex_add(complex_add(a, b), c)
        var index = 4 * (batch * PIXELS + t * N + line)
        comptime for component in range(4):
            output[index + component] = result[component]
    else:
        var t = thread_idx.x
        var line = block_idx.x % N
        var batch = block_idx.x // N
        var reverse = 0
        var bits = t
        var width = N
        while width > 1:
            reverse = (reverse << 1) | (bits & 1)
            bits >>= 1
            width >>= 1
        var shared = unsafe_stack_allocation[N, C4, address_space=.SHARED]()
        shared[t] = load_complex(source, batch * PIXELS + line * N + reverse)
        barrier()
        var half = 1
        while half < N:
            var base = (t // half) * (2 * half)
            var j = t % half
            var upper = C4(0)
            var lower = C4(0)
            if t < N // 2:
                var a = shared[base + j]
                var b = complex_mul(shared[base + j + half], load_complex(twiddles, j * (N // (2 * half))))
                upper = complex_add(a, b)
                lower = complex_add(a, -b)
            barrier()
            if t < N // 2:
                shared[base + j] = upper
                shared[base + j + half] = lower
            barrier()
            half *= 2
        var result = shared[t]
        comptime for component in range(4):
            output[4 * (batch * PIXELS + t * N + line) + component] = result[component]


def inspect_arithmetic[SIZE: Int = 192](source: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin], twiddles: MutPointer[Float32, MutAnyOrigin], mode: Int32):
    comptime N = SIZE
    var t = thread_idx.x
    var index = block_idx.x * N + t
    if mode == 8:
        comptime for component in range(4):
            output[4 * index + component] = source[4 * index + component]
        return
    var a = load_complex(source, index)
    var value = a
    if mode == 4:
        value = complex_add(a, C4(0))
    elif mode == 5:
        value = complex_mul(a, load_complex(twiddles, 0))
    elif mode == 6:
        var shared = unsafe_stack_allocation[N, C4, address_space=.SHARED]()
        shared[t] = a
        barrier()
        value = shared[t]
    elif mode == 7:
        value = C4(3, 0, 4, 0)
    comptime for i in range(4):
        output[4 * index + i] = value[i]


struct GpuFFT[SIZE: Int = 192](Movable):
    comptime N = Self.SIZE
    comptime PIXELS = Self.SIZE * Self.SIZE
    var context: DeviceContext
    var first: DeviceBuffer[DType.float32]
    var second: DeviceBuffer[DType.float32]
    var twiddles: DeviceBuffer[DType.float32]
    var batches: Int

    def __init__(out self, batches: Int, inverse: Bool = False) raises:
        self.context = DeviceContext()
        self.batches = batches
        self.first = self.context.enqueue_create_buffer[DType.float32](4 * Self.PIXELS * batches)
        self.second = self.context.enqueue_create_buffer[DType.float32](4 * Self.PIXELS * batches)
        self.twiddles = self.context.enqueue_create_buffer[DType.float32](4 * Self.N)
        with self.twiddles.map_to_host() as table:
            for k in range(Self.N):
                var angle = -2.0 * 3.14159265358979323846 * Float64(k) / Float64(Self.N)
                if inverse:
                    angle = -angle
                var r = cos(angle)
                var i = sin(angle)
                var rh = Float32(r)
                var ih = Float32(i)
                table[4 * k] = rh
                table[4 * k + 1] = Float32(r - Float64(rh))
                table[4 * k + 2] = ih
                table[4 * k + 3] = Float32(i - Float64(ih))

    def upload(mut self, source: F64Ptr) raises:
        with self.first.map_to_host() as target:
            for i in range(self.batches * Self.PIXELS):
                var r = source[unsafe_offset=2 * i]
                var im = source[unsafe_offset=2 * i + 1]
                var rh = Float32(r)
                var ih = Float32(im)
                target[4 * i] = rh
                target[4 * i + 1] = Float32(r - Float64(rh))
                target[4 * i + 2] = ih
                target[4 * i + 3] = Float32(im - Float64(ih))

    def execute(mut self) raises:
        self.context.enqueue_function[fft_axis[Self.SIZE]](self.first, self.second, self.twiddles, grid_dim=self.batches * Self.N, block_dim=Self.N)
        self.context.enqueue_function[fft_axis[Self.SIZE]](self.second, self.first, self.twiddles, grid_dim=self.batches * Self.N, block_dim=Self.N)

    def download(mut self, output: F64Ptr, inverse: Bool = False) raises:
        self.context.synchronize()
        var scale = Float64(Self.PIXELS) if inverse else 1.0
        with self.first.map_to_host() as result:
            for i in range(self.batches * Self.PIXELS):
                output[unsafe_offset=2 * i] = (Float64(result[4 * i]) + Float64(result[4 * i + 1])) / scale
                output[unsafe_offset=2 * i + 1] = (Float64(result[4 * i + 2]) + Float64(result[4 * i + 3])) / scale


@export
def steps_gpu_fft_probe(source: F64Ptr, output: F64Ptr, batches: Int, inverse: Int32) abi("C") -> Int32:
    try:
        initialize_runtime()
        var fft = GpuFFT[192](batches, inverse != 0)
        fft.upload(source)
        fft.execute()
        fft.download(output, inverse != 0)
        _ = fft
        return 0
    except error:
        print(error)
        return 1


@export
def steps_gpu_fft_stage_probe(source: F64Ptr, output: F64Ptr, stage: Int32) abi("C") -> Int32:
    try:
        initialize_runtime()
        var fft = GpuFFT[192](1)
        fft.upload(source)
        if stage == 1 or stage >= 3:
            if stage == 1:
                fft.context.enqueue_function[fft_axis[192]](fft.first, fft.second, fft.twiddles, grid_dim=N, block_dim=N)
            else:
                fft.context.enqueue_function[inspect_arithmetic[192]](fft.first, fft.second, fft.twiddles, stage, grid_dim=N, block_dim=N)
            fft.context.synchronize()
            with fft.second.map_to_host() as result:
                for i in range(PIXELS):
                    output[unsafe_offset=2 * i] = Float64(result[4 * i]) + Float64(result[4 * i + 1])
                    output[unsafe_offset=2 * i + 1] = Float64(result[4 * i + 2]) + Float64(result[4 * i + 3])
        else:
            if stage == 2:
                fft.execute()
            fft.download(output)
        _ = fft
        return 0
    except error:
        print(error)
        return 1
