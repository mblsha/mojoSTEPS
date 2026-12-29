# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""Paired-float GPU member evolution, sorting, masks and interpolation."""
from native_config import RuntimeOptions, merge_passes
from native_config import PRECIP_THR, MASK_RADIUS, VELOCITY_SCALE
from std.atomic import Atomic
from std.math import floor, nan
from std.memory import unsafe_stack_allocation, bitcast
from max.gpu import global_idx, block_idx, thread_idx
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from native_fft import N, PIXELS
from native_core import LEVELS
from gpu_fft import D2, dd_add, dd_mul
from gpu_noise import dd_div

comptime PARAM_TARGET = 60
comptime PARAM_DIRECTION = PARAM_TARGET + 2 * PIXELS
comptime PARAM_VELOCITY = PARAM_DIRECTION + 4 * PIXELS
comptime PARAM_EPS = PARAM_VELOCITY + 4 * PIXELS
comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]
comptime I16Ptr = MutPointer[Int16, MutAnyOrigin]
comptime U8Ptr = MutPointer[UInt8, MutAnyOrigin]

@inline(.always)
def get(p: FPtr, i: Int) -> D2:
    return p.load[width=2](2 * i)

@inline(.always)
def put(p: FPtr, i: Int, v: D2):
    p.unsafe_store[width=2](2 * i, v)

@inline(.always)
def less(a: D2, b: D2) -> Bool:
    return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1])

@inline(.always)
def equal(a: D2, b: D2) -> Bool:
    return a[0] == b[0] and a[1] == b[1]

@inline(.always)
def lesser(a: D2, b: D2) -> D2:
    if less(a, b):
        return a
    return b

@inline(.always)
def ordered(a: D2, ai: Int32, b: D2, bi: Int32) -> Bool:
    return less(a, b) or (equal(a, b) and ai < bi)

@inline(.always)
def dd_floor(a: D2) -> Int:
    var base = Int(floor(a[0]))
    if less(a, D2(Float32(base), 0)):
        base -= 1
    elif not less(a, D2(Float32(base + 1), 0)):
        base += 1
    return base

@inline(.always)
def sample[SIZE: Int = 192](p: FPtr, offset: Int, x0: D2, y0: D2, nearest: Bool, affine: Bool = False) -> D2:
    comptime N = SIZE
    var x = x0
    var y = y0
    if nearest:
        if less(x, D2(0)):
            x = D2(0)
        if less(D2(Float32(N - 1), 0), x):
            x = D2(Float32(N - 1), 0)
        if less(y, D2(0)):
            y = D2(0)
        if less(D2(Float32(N - 1), 0), y):
            y = D2(Float32(N - 1), 0)
    elif less(x, D2(0)) or less(y, D2(0)) or less(D2(Float32(N - 1), 0), x) or less(D2(Float32(N - 1), 0), y):
        return D2(nan[DType.float32](), 0)
    var ix = dd_floor(x)
    var iy = dd_floor(y)
    var ix1 = min(ix + 1, N - 1)
    var iy1 = min(iy + 1, N - 1)
    var fx = dd_add(x, -D2(Float32(ix), 0))
    var fy = dd_add(y, -D2(Float32(iy), 0))
    var rx = dd_add(D2(1, 0), -fx)
    var ry = dd_add(D2(1, 0), -fy)
    if affine:
        var a = get(p, offset + iy * N + ix)
        var b = get(p, offset + iy * N + ix1)
        var c = get(p, offset + iy1 * N + ix)
        var d = get(p, offset + iy1 * N + ix1)
        var top = dd_add(a, dd_mul(dd_add(b, -a), fx))
        var bottom = dd_add(c, dd_mul(dd_add(d, -c), fx))
        return dd_add(top, dd_mul(dd_add(bottom, -top), fy))
    var w00 = dd_mul(ry, rx)
    var w01 = dd_mul(ry, fx)
    var w10 = dd_mul(fy, rx)
    var w11 = dd_mul(fy, fx)
    var v = dd_mul(get(p, offset + iy * N + ix), w00)
    v = dd_add(v, dd_mul(get(p, offset + iy * N + ix1), w01))
    v = dd_add(v, dd_mul(get(p, offset + iy1 * N + ix), w10))
    v = dd_add(v, dd_mul(get(p, offset + iy1 * N + ix1), w11))
    return v


def initialize_members[SIZE: Int = 192](initial: FPtr, state: FPtr, field: FPtr, displacement: FPtr, count: Int32):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i < Int(count) * 2 * LEVELS * PIXELS:
        put(state, i, get(initial, i % (2 * LEVELS * PIXELS)))
    if i < Int(count) * PIXELS:
        put(field, i, get(initial, 2 * LEVELS * PIXELS + i % PIXELS))
        put(displacement, 2 * i, D2(0))
        put(displacement, 2 * i + 1, D2(0))


def initialize_members_paired[SIZE: Int = 192](
    initial: FPtr, state: FPtr, field: FPtr, count: Int32,
):
    """Initialize level-paired C4 state layout (displacement is initialized by lead==0 advection)."""
    comptime PIXELS = SIZE * SIZE
    comptime PAIRS = LEVELS // 2
    var i = global_idx.x
    var total_pairs = Int(count) * 2 * PAIRS * PIXELS
    if i < total_pairs:
        var pixel = i % PIXELS
        var rem = i // PIXELS
        var pair = rem % PAIRS
        rem = rem // PAIRS
        var slot = rem & 1
        var src_base = (slot * LEVELS + 2 * pair) * PIXELS + pixel
        var a = get(initial, src_base)
        var b = get(initial, src_base + PIXELS)
        state.unsafe_store[width=4](4 * i, SIMD[DType.float32, 4](a[0], a[1], b[0], b[1]))
    if i < Int(count) * PIXELS:
        put(field, i, get(initial, 2 * LEVELS * PIXELS + i % PIXELS))


def pack_vel_dir[SIZE: Int = 192](params: FPtr, vel_dir: FPtr):
    """Pack [vel_x, vel_y, dir_x, dir_y] per pixel (32B/pixel) so bilinear gathers hit 4x fewer cache lines."""
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_DIR = 60 + 2 * PIXELS
    comptime PARAM_VEL = 60 + 6 * PIXELS
    var p = global_idx.x
    if p >= PIXELS:
        return
    var vx = get(params + PARAM_VEL, p)
    var vy = get(params + PARAM_VEL, PIXELS + p)
    var dx = get(params + PARAM_DIR, p)
    var dy = get(params + PARAM_DIR, PIXELS + p)
    vel_dir.unsafe_store[width=4](8 * p, SIMD[DType.float32, 4](vx[0], vx[1], vy[0], vy[1]))
    vel_dir.unsafe_store[width=4](8 * p + 4, SIMD[DType.float32, 4](dx[0], dx[1], dy[0], dy[1]))


def evolve_paired[SIZE: Int = 192, WRITE_STATE: Bool = True](
    state: FPtr, cascades: FPtr, stats: FPtr, params: FPtr, field: FPtr,
    block_lows: FPtr, lead: Int32, count: Int32,
):
    """Fused normalize + AR(2) evolve (ping-pong C4 level-paired state) + recompose + block minimum."""
    comptime PIXELS = SIZE * SIZE
    comptime PAIRS = LEVELS // 2
    var i = global_idx.x
    var t = thread_idx.x
    var member = (block_idx.x * 256) // PIXELS
    var old_slot = Int(lead & 1)
    var rec_slot = 1 - old_slot
    var s_params = unsafe_stack_allocation[30, D2, address_space=.SHARED]()
    var s_stats = unsafe_stack_allocation[6, SIMD[DType.float32, 4], address_space=.SHARED]()
    var s_min = unsafe_stack_allocation[256, D2, address_space=.SHARED]()
    if t < 30:
        s_params[t] = get(params, t)
    if t < 6 and member < Int(count):
        s_stats[t] = stats.unsafe_load[width=4](4 * (member * LEVELS + t))
    barrier()
    var result = D2(3.4e38, 0)
    if i < Int(count) * PIXELS:
        var pixel = i % PIXELS
        result = D2(0)
        var old_base = ((member * 2 + old_slot) * PAIRS) * PIXELS + pixel
        var rec_base = ((member * 2 + rec_slot) * PAIRS) * PIXELS + pixel
        comptime for pair in range(PAIRS):
            var c = cascades.unsafe_load[width=4](4 * ((member * PAIRS + pair) * PIXELS + pixel))
            var old_c = state.unsafe_load[width=4](4 * (old_base + pair * PIXELS))
            var rec_c = state.unsafe_load[width=4](4 * (rec_base + pair * PIXELS))
            comptime l0 = 2 * pair
            var st0 = s_stats[l0]
            var innov0 = dd_mul(dd_add(D2(c[0], c[1]), -D2(st0[0], st0[1])), D2(st0[2], st0[3]))
            var val0 = dd_mul(s_params[12 + 3 * l0], D2(rec_c[0], rec_c[1]))
            val0 = dd_add(val0, dd_mul(s_params[12 + 3 * l0 + 1], D2(old_c[0], old_c[1])))
            val0 = dd_add(val0, dd_mul(s_params[12 + 3 * l0 + 2], innov0))
            result = dd_add(result, dd_add(dd_mul(val0, s_params[6 + l0]), s_params[l0]))

            comptime l1 = 2 * pair + 1
            var st1 = s_stats[l1]
            var innov1 = dd_mul(dd_add(D2(c[2], c[3]), -D2(st1[0], st1[1])), D2(st1[2], st1[3]))
            var val1 = dd_mul(s_params[12 + 3 * l1], D2(rec_c[2], rec_c[3]))
            val1 = dd_add(val1, dd_mul(s_params[12 + 3 * l1 + 1], D2(old_c[2], old_c[3])))
            val1 = dd_add(val1, dd_mul(s_params[12 + 3 * l1 + 2], innov1))
            result = dd_add(result, dd_add(dd_mul(val1, s_params[6 + l1]), s_params[l1]))

            comptime if WRITE_STATE:
                state.unsafe_store[width=4](4 * (old_base + pair * PIXELS), SIMD[DType.float32, 4](val0[0], val0[1], val1[0], val1[1]))
        put(field, i, result)
    s_min[t] = result
    barrier()
    comptime for stage in range(8):
        comptime half = 128 >> stage
        if t < half:
            s_min[t] = lesser(s_min[t], s_min[t + half])
        barrier()
    if t == 0:
        put(block_lows, block_idx.x, s_min[0])


def field_minimum_from_blocks[SIZE: Int = 192](block_lows: FPtr, lows: FPtr, wet_count: IPtr):
    comptime BLOCKS = (SIZE * SIZE) // 256
    var member = block_idx.x
    var t = thread_idx.x
    var low = D2(3.4e38, 0)
    for b in range(t, BLOCKS, 256):
        low = lesser(low, get(block_lows, member * BLOCKS + b))
    var shared = unsafe_stack_allocation[256, D2, address_space=.SHARED]()
    shared[t] = low
    barrier()
    comptime for stage in range(8):
        comptime half = 128 >> stage
        if t < half:
            shared[t] = lesser(shared[t], shared[t + half])
        barrier()
    if t == 0:
        put(lows, member, shared[0])
        wet_count[member] = Int32(0)


@inline(.always)
def sample_perturbed_vel[SIZE: Int](
    params: FPtr, x0: D2, y0: D2, along_m: D2, across_m: D2,
    mut out_vx: D2, mut out_vy: D2,
):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_DIR = 60 + 2 * PIXELS
    comptime PARAM_VEL = 60 + 6 * PIXELS
    var x = x0
    var y = y0
    if less(x, D2(0)):
        x = D2(0)
    if less(D2(Float32(N - 1), 0), x):
        x = D2(Float32(N - 1), 0)
    if less(y, D2(0)):
        y = D2(0)
    if less(D2(Float32(N - 1), 0), y):
        y = D2(Float32(N - 1), 0)
    var ix = dd_floor(x)
    var iy = dd_floor(y)
    var ix1 = min(ix + 1, N - 1)
    var iy1 = min(iy + 1, N - 1)
    var fx = dd_add(x, -D2(Float32(ix), 0))
    var fy = dd_add(y, -D2(Float32(iy), 0))
    var rx = dd_add(D2(1, 0), -fx)
    var ry = dd_add(D2(1, 0), -fy)
    var w00 = dd_mul(ry, rx)
    var w01 = dd_mul(ry, fx)
    var w10 = dd_mul(fy, rx)
    var w11 = dd_mul(fy, fx)
    var i00 = iy * N + ix
    var i01 = iy * N + ix1
    var i10 = iy1 * N + ix
    var i11 = iy1 * N + ix1
    var vp = params + PARAM_VEL
    var dp = params + PARAM_DIR
    var bvx = dd_add(dd_add(dd_mul(get(vp, i00), w00), dd_mul(get(vp, i01), w01)), dd_add(dd_mul(get(vp, i10), w10), dd_mul(get(vp, i11), w11)))
    var bvy = dd_add(dd_add(dd_mul(get(vp, PIXELS + i00), w00), dd_mul(get(vp, PIXELS + i01), w01)), dd_add(dd_mul(get(vp, PIXELS + i10), w10), dd_mul(get(vp, PIXELS + i11), w11)))
    var dx = dd_add(dd_add(dd_mul(get(dp, i00), w00), dd_mul(get(dp, i01), w01)), dd_add(dd_mul(get(dp, i10), w10), dd_mul(get(dp, i11), w11)))
    var dy = dd_add(dd_add(dd_mul(get(dp, PIXELS + i00), w00), dd_mul(get(dp, PIXELS + i01), w01)), dd_add(dd_mul(get(dp, PIXELS + i10), w10), dd_mul(get(dp, PIXELS + i11), w11)))
    out_vx = dd_add(bvx, dd_add(dd_mul(along_m, dx), -dd_mul(across_m, dy)))
    out_vy = dd_add(bvy, dd_add(dd_mul(along_m, dy), dd_mul(across_m, dx)))


def advection_fused[SIZE: Int = 192](
    field: FPtr, params: FPtr, displacement: FPtr, output: FPtr,
    along_h: Float32, along_l: Float32, across_h: Float32, across_l: Float32,
    lead: Int32, leads: Int32, count: Int32,
):
    """Fused perturb + advection with C4 interleaved displacement (128-bit load/store, skips unused reads/writes)."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_DIR = 60 + 2 * PIXELS
    comptime PARAM_VEL = 60 + 6 * PIXELS
    comptime PARAM_EPS = 60 + 10 * PIXELS
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var p = i % PIXELS
    var x = D2(Float32(p % N), 0)
    var y = D2(Float32(p // N), 0)
    var dx = D2(0)
    var dy = D2(0)
    if lead != 0:
        var dc = displacement.unsafe_load[width=4](4 * i)
        dx = D2(dc[0], dc[1])
        dy = D2(dc[2], dc[3])
    var along_m = dd_mul(D2(along_h, along_l), get(params + PARAM_EPS, 2 * m))
    var across_m = dd_mul(D2(across_h, across_l), get(params + PARAM_EPS, 2 * m + 1))
    var vx = D2(0)
    var vy = D2(0)
    if lead == 0:
        var dir_x = get(params + PARAM_DIR, p)
        var dir_y = get(params + PARAM_DIR, PIXELS + p)
        vx = dd_add(get(params + PARAM_VEL, p), dd_add(dd_mul(along_m, dir_x), -dd_mul(across_m, dir_y)))
        vy = dd_add(get(params + PARAM_VEL, PIXELS + p), dd_add(dd_mul(along_m, dir_y), dd_mul(across_m, dir_x)))
    else:
        sample_perturbed_vel[SIZE](params, dd_add(x, dx), dd_add(y, dy), along_m, across_m, vx, vy)
    var hx = dd_add(x, dd_add(dx, -dd_mul(vx, D2(0.5, 0))))
    var hy = dd_add(y, dd_add(dy, -dd_mul(vy, D2(0.5, 0))))
    var hvx = D2(0)
    var hvy = D2(0)
    sample_perturbed_vel[SIZE](params, hx, hy, along_m, across_m, hvx, hvy)
    dx = dd_add(dx, -hvx)
    dy = dd_add(dy, -hvy)
    if lead + 1 < leads:
        displacement.unsafe_store[width=4](4 * i, SIMD[DType.float32, 4](dx[0], dx[1], dy[0], dy[1]))
    put(output, (m * Int(leads) + Int(lead)) * PIXELS + p, sample[SIZE](field, m * PIXELS, dd_add(x, dx), dd_add(y, dy), False))


def evolve[SIZE: Int = 192](state: FPtr, innovation: FPtr, params: FPtr, field: FPtr, count: Int32):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var member = i // PIXELS
    var pixel = i % PIXELS
    var result = D2(0)
    for level in range(LEVELS):
        var old = (member * 2 * LEVELS + level) * PIXELS + pixel
        var recent = old + LEVELS * PIXELS
        var previous = get(state, recent)
        var value = dd_mul(get(params, 12 + 3 * level), previous)
        value = dd_add(value, dd_mul(get(params, 12 + 3 * level + 1), get(state, old)))
        value = dd_add(value, dd_mul(get(params, 12 + 3 * level + 2), get(innovation, (member * LEVELS + level) * PIXELS + pixel)))
        put(state, old, previous)
        put(state, recent, value)
        result = dd_add(result, dd_add(dd_mul(value, get(params, 6 + level)), get(params, level)))
    put(field, i, result)


def field_minimum_zero_dry[SIZE: Int = 192](field: FPtr, lows: FPtr, dry: IPtr):
    comptime PIXELS = SIZE * SIZE
    var member = block_idx.x
    var t = thread_idx.x
    var low = D2(3.4e38, 0)
    for p in range(t, PIXELS, 256):
        low = lesser(low, get(field, member * PIXELS + p))
    var shared = unsafe_stack_allocation[256, D2, address_space=.SHARED]()
    shared[t] = low
    barrier()
    comptime for stage in range(8):
        comptime half = 128 >> stage
        if t < half:
            shared[t] = lesser(shared[t], shared[t + half])
        barrier()
    if t == 0:
        put(lows, member, shared[0])
        dry[member] = Int32(0)


def field_minimum[SIZE: Int = 192](field: FPtr, lows: FPtr):
    comptime PIXELS = SIZE * SIZE
    var member = block_idx.x
    var t = thread_idx.x
    var low = D2(3.4e38, 0)
    for p in range(t, PIXELS, 256):
        low = lesser(low, get(field, member * PIXELS + p))
    var shared = unsafe_stack_allocation[256, D2, address_space=.SHARED]()
    shared[t] = low
    barrier()
    comptime for stage in range(8):
        comptime half = 128 >> stage
        if t < half:
            shared[t] = lesser(shared[t], shared[t + half])
        barrier()
    if t == 0:
        put(lows, member, shared[0])


def apply_mask[SIZE: Int = 192](field: FPtr, mask: FPtr, lows: FPtr, count: Int32):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var low = get(lows, i // PIXELS)
    var value = dd_add(low, dd_mul(dd_add(get(field, i), -low), get(mask, i)))
    if not less(low, value):
        value = low
    put(field, i, value)


def count_dry[SIZE: Int = 192](field: FPtr, lows: FPtr, dry: IPtr):
    comptime PIXELS = SIZE * SIZE
    var m = block_idx.x
    var t = thread_idx.x
    var count = Int32(0)
    var low = get(lows, m)
    for p in range(t, PIXELS, 256):
        count += Int32(equal(get(field, m * PIXELS + p), low))
    var s = unsafe_stack_allocation[256, Int32, address_space=.SHARED]()
    s[t] = count
    barrier()
    comptime for stage in range(8):
        comptime half = 128 >> stage
        if t < half:
            s[t] += s[t + half]
        barrier()
    if t == 0:
        dry[m] = s[0]


def local_sort[SIZE: Int = 192](field: FPtr, keys: FPtr, indices: IPtr):
    comptime PIXELS = SIZE * SIZE
    var t = thread_idx.x
    var group = block_idx.x
    var base = group * 1024
    var sk = unsafe_stack_allocation[1024, D2, address_space=.SHARED]()
    var si = unsafe_stack_allocation[1024, Int32, address_space=.SHARED]()
    for j in range(t, 1024, 256):
        sk[j] = get(field, base + j)
        si[j] = Int32((base + j) % PIXELS)
    barrier()
    comptime for power in range(1, 11):
        comptime size = 1 << power
        comptime for stage in range(power):
            comptime stride = 1 << (power - 1 - stage)
            for j in range(t, 1024, 256):
                var other = j ^ stride
                if other > j:
                    var a = sk[j]
                    var b = sk[other]
                    var ai = si[j]
                    var bi = si[other]
                    var ascending = (j & size) == 0
                    if ordered(b, bi, a, ai) == ascending:
                        sk[j] = b
                        sk[other] = a
                        si[j] = bi
                        si[other] = ai
            barrier()
    for j in range(t, 1024, 256):
        put(keys, base + j, sk[j])
        indices[base + j] = si[j]


def merge_sort[SIZE: Int = 192](source: FPtr, source_i: IPtr, target: FPtr, target_i: IPtr, width: Int32, total: Int32):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(total):
        return
    var member = i // PIXELS
    var pixel = i % PIXELS
    var w = Int(width)
    var start = (pixel // (2 * w)) * 2 * w
    var middle = min(start + w, PIXELS)
    var end = min(start + 2 * w, PIXELS)
    var left = start
    var right = middle
    var own_start = middle
    if pixel < middle:
        left = middle
        right = end
        own_start = start
    var key = get(source, i)
    var index = source_i[i]
    var begin = left
    while left < right:
        var mid = (left + right) // 2
        var other = member * PIXELS + mid
        if ordered(get(source, other), source_i[other], key, index):
            left = mid + 1
        else:
            right = mid
    var rank = start + (pixel - own_start) + (left - begin)
    var dest = member * PIXELS + rank
    put(target, dest, key)
    target_i[dest] = index


@inline(.always)
def member_cutoff[SIZE: Int](dry: IPtr, params: FPtr, m: Int) -> D2:
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_TARGET = 60
    var target = params + PARAM_TARGET
    var low = get(target, 0)
    var cutoff = low
    var wet = PIXELS - Int(dry[m])
    # A target rank calculation rather than a second count reduction. The
    # sorted target's first value above its minimum determines target wetness.
    var a = 0
    var b = PIXELS
    while a < b:
        var mid = (a + b) // 2
        if not less(low, get(target, mid)):
            a = mid + 1
        else:
            b = mid
    if PIXELS - a > wet:
        var r = dd_mul(dd_div(D2(Float32(dry[m]), 0), D2(Float32(PIXELS), 0)), D2(Float32(PIXELS - 1), 0))
        var index = dd_floor(r)
        var fraction = dd_add(r, -D2(Float32(index), 0))
        cutoff = dd_add(dd_mul(get(target, index), dd_add(D2(1, 0), -fraction)), dd_mul(get(target, min(index + 1, PIXELS - 1)), fraction))
    return cutoff


def prepare_cdf[SIZE: Int](dry: IPtr, params: FPtr, cutoffs: FPtr, count: Int32):
    var m = global_idx.x
    if m < Int(count):
        put(cutoffs, m, member_cutoff[SIZE](dry, params, m))


def apply_cdf[SIZE: Int](keys: FPtr, indices: IPtr, lows: FPtr, params: FPtr, cutoffs: FPtr, matched: FPtr, count: Int32):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var rank = i % PIXELS
    var target = params + 60
    var low = get(target, 0)
    var value = get(target, rank)
    if less(value, get(cutoffs, m)) or equal(get(keys, i), get(lows, m)):
        value = low
    put(matched, m * PIXELS + Int(indices[i]), value)


def cdf_match[SIZE: Int = 192](keys: FPtr, indices: IPtr, lows: FPtr, dry: IPtr, params: FPtr, matched: FPtr, count: Int32):
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_TARGET = 60
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var rank = i % PIXELS
    var target = params + PARAM_TARGET
    var low = get(target, 0)
    var cutoff = member_cutoff[SIZE](dry, params, m)
    var value = get(target, rank)
    if less(value, cutoff) or equal(get(keys, i), get(lows, m)):
        value = low
    put(matched, m * PIXELS + Int(indices[i]), value)


def mask_rows[SIZE: Int = 192](field: FPtr, distance: IPtr, threshold_hi: Float32, threshold_lo: Float32):
    comptime N = SIZE
    var row = global_idx.x
    var base = row * N
    var dist = Int32(100000)
    for x in range(N):
        if not less(get(field, base + x), D2(threshold_hi, threshold_lo)):
            dist = 0
        else:
            dist += 1
        distance[base + x] = dist
    dist = 100000
    for xx in range(N):
        var x = N - 1 - xx
        dist = min(distance[base + x], dist + 1)
        distance[base + x] = dist


def mask_columns[SIZE: Int = 192](distance: IPtr, mask: FPtr, radius: Int32):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var column = global_idx.x
    var m = column // N
    var x = column % N
    var dist = Int32(100000)
    for y in range(N):
        var i = m * PIXELS + y * N + x
        dist = min(distance[i], dist + 1)
        distance[i] = dist
    dist = Int32(100000)
    comptime INV11_F64 = Float64(1.0) / Float64(11.0)
    comptime INV11 = D2(Float32(INV11_F64), Float32(INV11_F64 - Float64(Float32(INV11_F64))))
    for yy in range(N):
        var y = N - 1 - yy
        var i = m * PIXELS + y * N + x
        dist = min(distance[i], dist + 1)
        # Empty fields have no finite distance anywhere, including this column.
        var clamped = max(0, min(11, Int(radius) + 11 - Int(dist)))
        var value = D2(1, 0) if clamped == 11 else (D2(0, 0) if clamped == 0 else dd_mul(D2(Float32(clamped), 0), INV11))
        if dist >= 100000:
            value = D2(nan[DType.float32](), 0)
        put(mask, i, value)


def perturb[SIZE: Int = 192](params: FPtr, velocity: FPtr, along_h: Float32, along_l: Float32, across_h: Float32, across_l: Float32, count: Int32, scale_hi: Float32, scale_lo: Float32):
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_DIRECTION = 60 + 2 * PIXELS
    comptime PARAM_VELOCITY = 60 + 6 * PIXELS
    comptime PARAM_EPS = 60 + 10 * PIXELS
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var p = i % PIXELS
    var vx = get(params + PARAM_DIRECTION, p)
    var vy = get(params + PARAM_DIRECTION, PIXELS + p)
    var along = dd_mul(D2(along_h, along_l), get(params + PARAM_EPS, 2 * m))
    var across = dd_mul(D2(across_h, across_l), get(params + PARAM_EPS, 2 * m + 1))
    put(velocity, (m * 2) * PIXELS + p, dd_add(get(params + PARAM_VELOCITY, p), dd_div(dd_add(dd_mul(along, vx), -dd_mul(across, vy)), D2(scale_hi, scale_lo))))
    put(velocity, (m * 2 + 1) * PIXELS + p, dd_add(get(params + PARAM_VELOCITY, PIXELS + p), dd_div(dd_add(dd_mul(along, vy), dd_mul(across, vx)), D2(scale_hi, scale_lo))))


def advection[SIZE: Int = 192](field: FPtr, velocity: FPtr, displacement: FPtr, output: FPtr, lead: Int32, leads: Int32, count: Int32):
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var p = i % PIXELS
    var base = m * 2 * PIXELS
    var x = D2(Float32(p % N), 0)
    var y = D2(Float32(p // N), 0)
    var dx = get(displacement, base + p)
    var dy = get(displacement, base + PIXELS + p)
    var vx = get(velocity, base + p)
    var vy = get(velocity, base + PIXELS + p)
    if lead != 0:
        vx = sample[SIZE](velocity, base, dd_add(x, dx), dd_add(y, dy), True)
        vy = sample[SIZE](velocity, base + PIXELS, dd_add(x, dx), dd_add(y, dy), True)
    var hx = dd_add(x, dd_add(dx, -dd_mul(vx, D2(0.5, 0))))
    var hy = dd_add(y, dd_add(dy, -dd_mul(vy, D2(0.5, 0))))
    dx = dd_add(dx, -sample[SIZE](velocity, base, hx, hy, True))
    dy = dd_add(dy, -sample[SIZE](velocity, base + PIXELS, hx, hy, True))
    put(displacement, base + p, dx)
    put(displacement, base + PIXELS + p, dy)
    put(output, (m * Int(leads) + Int(lead)) * PIXELS + p, sample[SIZE](field, m * PIXELS, dd_add(x, dx), dd_add(y, dy), False))


def merge_sorted_tiles[SIZE: Int = 192](source: FPtr, source_i: IPtr, target: FPtr, target_i: IPtr, width: Int32, total: Int32):
    """Merge-path partitions: one binary search per four contiguous results.

    Each thread merges four values in registers. Shared staging then writes a
    complete tile with consecutive lanes touching consecutive global addresses.
    The (paired-float key, original pixel index) ordering matches merge_sort.
    """
    comptime PIXELS = SIZE * SIZE
    var t = thread_idx.x
    var base = block_idx.x * 1024
    var member = base // PIXELS
    var pixel = base % PIXELS
    var w = Int(width)
    var start = (pixel // (2 * w)) * 2 * w
    var middle = min(start + w, PIXELS)
    var end = min(start + 2 * w, PIXELS)
    var diagonal = pixel - start + 4 * t
    var a_count = middle - start
    var b_count = end - middle
    var lo = max(0, diagonal - b_count)
    var hi = min(diagonal, a_count)
    var member_base = member * PIXELS
    while lo < hi:
        var a = (lo + hi) // 2
        var b = diagonal - a
        var ai = member_base + start + a
        var bi = member_base + middle + b - 1
        if b > 0 and a < a_count and ordered(get(source, ai), source_i[ai], get(source, bi), source_i[bi]):
            lo = a + 1
        else:
            hi = a
    var a = lo
    var b = diagonal - a
    var keys = unsafe_stack_allocation[1024, D2, address_space=.SHARED]()
    var indices = unsafe_stack_allocation[1024, Int32, address_space=.SHARED]()
    comptime for j in range(4):
        var take_a = b >= b_count
        if a < a_count and b < b_count:
            var ai = member_base + start + a
            var bi = member_base + middle + b
            take_a = ordered(get(source, ai), source_i[ai], get(source, bi), source_i[bi])
        var index = member_base + (start + a if take_a else middle + b)
        keys[4 * t + j] = get(source, index)
        indices[4 * t + j] = source_i[index]
        if take_a:
            a += 1
        else:
            b += 1
    barrier()
    comptime for j in range(4):
        var offset = t + 256 * j
        put(target, base + offset, keys[offset])
        target_i[base + offset] = indices[offset]


comptime U32Ptr = MutPointer[UInt32, MutAnyOrigin]


@inline(.always)
def f32_to_sortable_u32(v: Float32) -> UInt32:
    var bits = bitcast[DType.uint32](v)
    var mask = UInt32(0xffffffff) if (bits >> 31) != 0 else UInt32(0x80000000)
    return bits ^ mask


def radix_init[SIZE: Int = 192](field: FPtr, keys: U32Ptr, indices: IPtr, total: Int32):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(total):
        return
    keys[i] = f32_to_sortable_u32(field[2 * i])
    indices[i] = Int32(i % PIXELS)


def radix_hist[SIZE: Int = 192](keys_in: U32Ptr, tile_hist: U32Ptr, shift: UInt32):
    var s = unsafe_stack_allocation[256, UInt32, address_space=.SHARED]()
    var t = thread_idx.x
    s[t] = 0
    barrier()
    var base = block_idx.x * 1024
    comptime for j in range(4):
        var k = keys_in[base + t + 256 * j]
        var digit = Int((k >> shift) & UInt32(0xFF))
        _ = Atomic.fetch_add(s + digit, UInt32(1))
    barrier()
    tile_hist[block_idx.x * 256 + t] = s[t]


def radix_scan_tiles[SIZE: Int = 192](tile_hist: U32Ptr):
    comptime TILES = (SIZE * SIZE) // 1024
    var m = block_idx.x
    var b = thread_idx.x
    var base = m * TILES * 256
    var sum = UInt32(0)
    for tile in range(TILES):
        var idx = base + tile * 256 + b
        var c = tile_hist[idx]
        tile_hist[idx] = sum
        sum += c
    var sw = unsafe_stack_allocation[8, UInt32, address_space=.SHARED]()
    var lane = b & 31
    var wid = b >> 5
    var wscan = warp.prefix_sum[exclusive=True](sum)
    if lane == 31:
        sw[wid] = wscan + sum
    barrier()
    if wid == 0:
        var wv = sw[lane] if lane < 8 else UInt32(0)
        var ws = warp.prefix_sum[exclusive=True](wv)
        if lane < 8:
            sw[lane] = ws
    barrier()
    var bucket_offset = wscan + sw[wid]
    for tile in range(TILES):
        var idx = base + tile * 256 + b
        tile_hist[idx] += bucket_offset


def radix_scatter[SIZE: Int = 192](
    keys_in: U32Ptr, idx_in: IPtr, keys_out: U32Ptr, idx_out: IPtr,
    tile_hist: U32Ptr, shift: UInt32,
):
    comptime PIXELS = SIZE * SIZE
    comptime TILES = PIXELS // 1024
    var t = thread_idx.x
    var tile_global = block_idx.x
    var member = tile_global // TILES
    var member_base = member * PIXELS
    var tile_base = tile_global * 1024

    var sk0 = unsafe_stack_allocation[1024, UInt32, address_space=.SHARED]()
    var sk1 = unsafe_stack_allocation[1024, UInt32, address_space=.SHARED]()
    var si0 = unsafe_stack_allocation[1024, Int32, address_space=.SHARED]()
    var si1 = unsafe_stack_allocation[1024, Int32, address_space=.SHARED]()
    var scount = unsafe_stack_allocation[4096, UInt16, address_space=.SHARED]()
    var sblock = unsafe_stack_allocation[256, UInt16, address_space=.SHARED]()
    var gbase = unsafe_stack_allocation[256, UInt32, address_space=.SHARED]()

    comptime for j in range(4):
        var off = t + 256 * j
        sk0[off] = keys_in[tile_base + off]
        si0[off] = idx_in[tile_base + off]
    gbase[t] = tile_hist[tile_global * 256 + t]
    barrier()

    # Two 4-bit stable counting sorts in shared memory => 1024 elements sorted by 8-bit digit
    comptime for sub in range(2):
        var sub_shift = shift + UInt32(sub * 4)
        var c = SIMD[DType.uint16, 16](0)
        var k0: UInt32; var k1: UInt32; var k2: UInt32; var k3: UInt32
        var i0: Int32; var i1: Int32; var i2: Int32; var i3: Int32
        comptime if sub == 0:
            k0 = sk0[4 * t + 0]; i0 = si0[4 * t + 0]
            k1 = sk0[4 * t + 1]; i1 = si0[4 * t + 1]
            k2 = sk0[4 * t + 2]; i2 = si0[4 * t + 2]
            k3 = sk0[4 * t + 3]; i3 = si0[4 * t + 3]
        else:
            k0 = sk1[4 * t + 0]; i0 = si1[4 * t + 0]
            k1 = sk1[4 * t + 1]; i1 = si1[4 * t + 1]
            k2 = sk1[4 * t + 2]; i2 = si1[4 * t + 2]
            k3 = sk1[4 * t + 3]; i3 = si1[4 * t + 3]
        var d0 = Int((k0 >> sub_shift) & UInt32(15))
        var d1 = Int((k1 >> sub_shift) & UInt32(15))
        var d2 = Int((k2 >> sub_shift) & UInt32(15))
        var d3 = Int((k3 >> sub_shift) & UInt32(15))
        c[d0] += 1; c[d1] += 1; c[d2] += 1; c[d3] += 1
        comptime for b in range(16):
            scount[b * 256 + t] = c[b]
        barrier()
        var my_sum = UInt32(0)
        comptime for j in range(16):
            my_sum += UInt32(scount[16 * t + j])
        var sw = unsafe_stack_allocation[8, UInt32, address_space=.SHARED]()
        var lane = t & 31
        var wid = t >> 5
        var wscan = warp.prefix_sum[exclusive=True](my_sum)
        if lane == 31:
            sw[wid] = wscan + my_sum
        barrier()
        if wid == 0:
            var wv = sw[lane] if lane < 8 else UInt32(0)
            var ws = warp.prefix_sum[exclusive=True](wv)
            if lane < 8:
                sw[lane] = ws
        barrier()
        var run = UInt16(wscan + sw[wid])
        comptime for j in range(16):
            var v = scount[16 * t + j]
            scount[16 * t + j] = run
            run += v
        barrier()
        var p0 = Int(scount[d0 * 256 + t]); scount[d0 * 256 + t] = UInt16(p0 + 1)
        var p1 = Int(scount[d1 * 256 + t]); scount[d1 * 256 + t] = UInt16(p1 + 1)
        var p2 = Int(scount[d2 * 256 + t]); scount[d2 * 256 + t] = UInt16(p2 + 1)
        var p3 = Int(scount[d3 * 256 + t]); scount[d3 * 256 + t] = UInt16(p3 + 1)
        comptime if sub == 0:
            sk1[p0] = k0; si1[p0] = i0
            sk1[p1] = k1; si1[p1] = i1
            sk1[p2] = k2; si1[p2] = i2
            sk1[p3] = k3; si1[p3] = i3
        else:
            sk0[p0] = k0; si0[p0] = i0
            sk0[p1] = k1; si0[p1] = i1
            sk0[p2] = k2; si0[p2] = i2
            sk0[p3] = k3; si0[p3] = i3
        barrier()

    # Find start index of each 8-bit digit in the sorted 1024-element tile (reuse sblock)
    comptime for j in range(4):
        var idx = t + 256 * j
        var d = Int((sk0[idx] >> shift) & UInt32(0xFF))
        if idx == 0 or d != Int((sk0[idx - 1] >> shift) & UInt32(0xFF)):
            sblock[d] = UInt16(idx)
    barrier()

    # Coalesced global scatter
    comptime for j in range(4):
        var idx = t + 256 * j
        var k = sk0[idx]
        var ix = si0[idx]
        var d = Int((k >> shift) & UInt32(0xFF))
        var dst = member_base + Int(gbase[d]) + (idx - Int(sblock[d]))
        keys_out[dst] = k
        idx_out[dst] = ix


def radix_fixup_ties[SIZE: Int = 192](
    field: FPtr, keys: U32Ptr, indices: IPtr, lows: FPtr, total: Int32,
):
    """Exact (lo, idx) ordering for any rare wet pixels sharing identical float32 hi."""
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(total):
        return
    var m = i // PIXELS
    var r = i % PIXELS
    var k = keys[i]
    if k == f32_to_sortable_u32(lows[2 * m]):
        return
    if r > 0 and keys[i - 1] == k:
        return
    if r + 1 >= PIXELS or keys[i + 1] != k:
        return
    var base = m * PIXELS
    var end = r + 2
    while end < PIXELS and keys[base + end] == k:
        end += 1
    for a in range(r + 1, end):
        var ix = indices[base + a]
        var lo = field[2 * (base + Int(ix)) + 1]
        var b = a - 1
        while b >= r:
            var bix = indices[base + b]
            var blo = field[2 * (base + Int(bix)) + 1]
            if blo > lo or (blo == lo and bix > ix):
                indices[base + b + 1] = bix
                b -= 1
            else:
                break
        indices[base + b + 1] = ix


def apply_mask_radix_init_dry[SIZE: Int = 192](
    field: FPtr, mask: FPtr, lows: FPtr, dry: IPtr, keys: U32Ptr, indices: IPtr, count: Int32,
):
    """Fused apply_mask + count_dry + radix_init (PIXELS is a multiple of 256 so each block belongs to one member)."""
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    var t = thread_idx.x
    var is_dry = Int32(0)
    var m = i // PIXELS
    if i < Int(count) * PIXELS:
        var low = get(lows, m)
        var value = dd_add(low, dd_mul(dd_add(get(field, i), -low), get(mask, i)))
        if not less(low, value):
            value = low
            is_dry = Int32(1)
        put(field, i, value)
        keys[i] = f32_to_sortable_u32(value[0])
        indices[i] = Int32(i % PIXELS)
    var sw = unsafe_stack_allocation[8, Int32, address_space=.SHARED]()
    var lane = t & 31
    var wid = t >> 5
    var wsum = warp.sum(is_dry)
    if lane == 0:
        sw[wid] = wsum
    barrier()
    if wid == 0:
        var v = sw[lane] if lane < 8 else Int32(0)
        var bsum = warp.sum(v)
        if lane == 0 and bsum > 0:
            _ = Atomic.fetch_add(dry + m, bsum)


def mask_rows_coalesced[SIZE: Int = 192](
    field: FPtr, distance: IPtr, threshold_hi: Float32, threshold_lo: Float32,
):
    """Coalesced 16-row tile horizontal L1 distance sweep in Int16 shared memory."""
    comptime N = SIZE
    comptime ROWS = 16
    var t = thread_idx.x
    var row_group = block_idx.x * ROWS
    var sdist = unsafe_stack_allocation[ROWS * N, Int16, address_space=.SHARED]()
    var thr = D2(threshold_hi, threshold_lo)
    var r_ld = t >> 4
    var x0 = t & 15
    var g_row_base = (row_group + r_ld) * N
    var s_row_base = r_ld * N
    for x in range(x0, N, 16):
        var d = Int16(0) if not less(get(field, g_row_base + x), thr) else Int16(16384)
        sdist[s_row_base + x] = d
    barrier()
    if t < ROWS:
        var sb = t * N
        var d = Int16(16384)
        for x in range(N):
            var v = sdist[sb + x]
            d = Int16(0) if v == 0 else min(Int16(16384), d + Int16(1))
            sdist[sb + x] = d
        d = Int16(16384)
        for xx in range(N):
            var x = N - 1 - xx
            d = min(sdist[sb + x], d + Int16(1))
            sdist[sb + x] = d
    barrier()
    for x in range(x0, N, 16):
        var v = Int32(sdist[s_row_base + x])
        if v >= 16384:
            v = Int32(100000)
        distance[g_row_base + x] = v


def copy_eps[SIZE: Int = 192](eps_src: FPtr, params: FPtr, members: Int32):
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_EPS = 60 + 10 * PIXELS
    var i = global_idx.x
    if i < Int(members) * 4:
        params[PARAM_EPS + i] = eps_src[i]


def apply_mask_radix_init[SIZE: Int = 192](
    field: FPtr, mask: FPtr, lows: FPtr, keys: U32Ptr, indices: IPtr, count: Int32,
):
    """Fused apply_mask + radix_init: writes masked field and sortable UInt32 hi keys + indices."""
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var low = get(lows, m)
    var value = dd_add(low, dd_mul(dd_add(get(field, i), -low), get(mask, i)))
    if not less(low, value):
        value = low
    put(field, i, value)
    keys[i] = f32_to_sortable_u32(value[0])
    indices[i] = Int32(i % PIXELS)


def perturb_scaled[SIZE: Int = 192](
    params: FPtr, velocity: FPtr,
    along_h: Float32, along_l: Float32, across_h: Float32, across_l: Float32,
    count: Int32,
):
    """Perturb velocity using pre-divided along/scale and across/scale (zero dd_div)."""
    comptime PIXELS = SIZE * SIZE
    comptime PARAM_DIRECTION = 60 + 2 * PIXELS
    comptime PARAM_VELOCITY = 60 + 6 * PIXELS
    comptime PARAM_EPS = 60 + 10 * PIXELS
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var p = i % PIXELS
    var vx = get(params + PARAM_DIRECTION, p)
    var vy = get(params + PARAM_DIRECTION, PIXELS + p)
    var along = dd_mul(D2(along_h, along_l), get(params + PARAM_EPS, 2 * m))
    var across = dd_mul(D2(across_h, across_l), get(params + PARAM_EPS, 2 * m + 1))
    put(velocity, (m * 2) * PIXELS + p, dd_add(get(params + PARAM_VELOCITY, p), dd_add(dd_mul(along, vx), -dd_mul(across, vy))))
    put(velocity, (m * 2 + 1) * PIXELS + p, dd_add(get(params + PARAM_VELOCITY, PIXELS + p), dd_add(dd_mul(along, vy), dd_mul(across, vx))))


def apply_cdf_radix[SIZE: Int = 192](
    field: FPtr, indices: IPtr, lows: FPtr, params: FPtr, cutoffs: FPtr,
    matched: FPtr, count: Int32,
):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var rank = i % PIXELS
    var target = params + 60
    var low_t = get(target, 0)
    var value = get(target, rank)
    var px = Int(indices[i])
    if less(value, get(cutoffs, m)) or equal(get(field, m * PIXELS + px), get(lows, m)):
        value = low_t
    put(matched, m * PIXELS + px, value)


def mask_rows_coalesced_i16[SIZE: Int = 192](
    field: FPtr, distance: I16Ptr, threshold_hi: Float32, threshold_lo: Float32,
):
    """Coalesced 16-row tile horizontal L1 distance sweep writing Int16 (2x less DRAM traffic)."""
    comptime N = SIZE
    comptime ROWS = 16
    var t = thread_idx.x
    var row_group = block_idx.x * ROWS
    var sdist = unsafe_stack_allocation[ROWS * N, Int16, address_space=.SHARED]()
    var thr = D2(threshold_hi, threshold_lo)
    var r_ld = t >> 4
    var x0 = t & 15
    var g_row_base = (row_group + r_ld) * N
    var s_row_base = r_ld * N
    for x in range(x0, N, 16):
        var d = Int16(0) if not less(get(field, g_row_base + x), thr) else Int16(16384)
        sdist[s_row_base + x] = d
    barrier()
    if t < ROWS:
        var sb = t * N
        var d = Int16(16384)
        for x in range(N):
            var v = sdist[sb + x]
            d = Int16(0) if v == 0 else min(Int16(16384), d + Int16(1))
            sdist[sb + x] = d
        d = Int16(16384)
        for xx in range(N):
            var x = N - 1 - xx
            d = min(sdist[sb + x], d + Int16(1))
            sdist[sb + x] = d
    barrier()
    for x in range(x0, N, 16):
        distance[g_row_base + x] = sdist[s_row_base + x]


def mask_columns_u8[SIZE: Int = 192](distance: I16Ptr, mask: U8Ptr, radius: Int32):
    """Vertical L1 distance sweep over Int16 distance emitting 1-byte UInt8 mask (0..11, 255=NaN)."""
    comptime N = SIZE
    comptime PIXELS = SIZE * SIZE
    var column = global_idx.x
    var m = column // N
    var x = column % N
    var dist = Int16(16384)
    for y in range(N):
        var i = m * PIXELS + y * N + x
        dist = min(distance[i], dist + Int16(1))
        distance[i] = dist
    dist = Int16(16384)
    var base_r = Int16(radius + 11)
    for yy in range(N):
        var y = N - 1 - yy
        var i = m * PIXELS + y * N + x
        dist = min(distance[i], dist + Int16(1))
        if dist >= Int16(16384):
            mask[i] = UInt8(255)
        else:
            mask[i] = UInt8(max(Int16(0), min(Int16(11), base_r - dist)))


def apply_mask_compact_wet_u8[SIZE: Int = 192](
    field: FPtr, mask: U8Ptr, lows: FPtr, params: FPtr,
    wet_count: IPtr, keys: U32Ptr, indices: IPtr, matched: FPtr, count: Int32,
):
    """Fused UInt8 apply_mask + direct dry CDF write (skips field read when mask==0) + wet compaction."""
    comptime PIXELS = SIZE * SIZE
    comptime INV11_F64 = Float64(1.0) / Float64(11.0)
    comptime INV11 = D2(Float32(INV11_F64), Float32(INV11_F64 - Float64(Float32(INV11_F64))))
    var i = global_idx.x
    var t = thread_idx.x
    var m = (block_idx.x * 256) // PIXELS
    var is_wet = Int32(0)
    var key = UInt32(0)
    var px = Int32(0)
    if i < Int(count) * PIXELS:
        var mv = mask[i]
        if mv == UInt8(0):
            put(matched, i, get(params + 60, 0))
        else:
            var low = get(lows, m)
            var value: D2
            if mv == UInt8(11):
                value = get(field, i)
            elif mv == UInt8(255):
                value = D2(nan[DType.float32](), 0)
            else:
                var mval = dd_mul(D2(Float32(mv), 0), INV11)
                value = dd_add(low, dd_mul(dd_add(get(field, i), -low), mval))
            if less(low, value):
                put(field, i, value)
                is_wet = Int32(1)
                key = f32_to_sortable_u32(value[0])
                px = Int32(i % PIXELS)
            else:
                put(matched, i, get(params + 60, 0))
    var sw = unsafe_stack_allocation[8, Int32, address_space=.SHARED]()
    var sbase = unsafe_stack_allocation[1, Int32, address_space=.SHARED]()
    var lane = t & 31
    var wid = t >> 5
    var wscan = warp.prefix_sum[exclusive=True](is_wet)
    if lane == 31:
        sw[wid] = wscan + is_wet
    barrier()
    if wid == 0:
        var wv = sw[lane] if lane < 8 else Int32(0)
        var ws = warp.prefix_sum[exclusive=True](wv)
        if lane < 8:
            sw[lane] = ws
        if lane == 7:
            var block_wet = ws + wv
            if block_wet > 0:
                sbase[0] = Atomic.fetch_add(wet_count + m, block_wet)
            else:
                sbase[0] = Int32(0)
    barrier()
    if is_wet != 0:
        var dst = m * PIXELS + Int(sbase[0] + wscan + sw[wid])
        keys[dst] = key
        indices[dst] = px


def apply_mask_compact_wet[SIZE: Int = 192](
    field: FPtr, mask: FPtr, lows: FPtr, params: FPtr,
    wet_count: IPtr, keys: U32Ptr, indices: IPtr, matched: FPtr, count: Int32,
):
    """Fused apply_mask + direct dry CDF write + wet-pixel stream compaction for radix sort."""
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    var t = thread_idx.x
    var m = (block_idx.x * 256) // PIXELS
    var is_wet = Int32(0)
    var key = UInt32(0)
    var px = Int32(0)
    if i < Int(count) * PIXELS:
        var low = get(lows, m)
        var value = dd_add(low, dd_mul(dd_add(get(field, i), -low), get(mask, i)))
        if less(low, value):
            put(field, i, value)
            is_wet = Int32(1)
            key = f32_to_sortable_u32(value[0])
            px = Int32(i % PIXELS)
        else:
            put(matched, i, get(params + 60, 0))
    var sw = unsafe_stack_allocation[8, Int32, address_space=.SHARED]()
    var sbase = unsafe_stack_allocation[1, Int32, address_space=.SHARED]()
    var lane = t & 31
    var wid = t >> 5
    var wscan = warp.prefix_sum[exclusive=True](is_wet)
    if lane == 31:
        sw[wid] = wscan + is_wet
    barrier()
    if wid == 0:
        var wv = sw[lane] if lane < 8 else Int32(0)
        var ws = warp.prefix_sum[exclusive=True](wv)
        if lane < 8:
            sw[lane] = ws
        if lane == 7:
            var block_wet = ws + wv
            if block_wet > 0:
                sbase[0] = Atomic.fetch_add(wet_count + m, block_wet)
            else:
                sbase[0] = Int32(0)
    barrier()
    if is_wet != 0:
        var dst = m * PIXELS + Int(sbase[0] + wscan + sw[wid])
        keys[dst] = key
        indices[dst] = px


def radix_hist_wet[SIZE: Int = 192](keys_in: U32Ptr, wet_count: IPtr, tile_hist: U32Ptr, shift: UInt32):
    comptime TILES = (SIZE * SIZE) // 1024
    var tile_global = block_idx.x
    var m = tile_global // TILES
    var tile_in_m = tile_global % TILES
    var wc = Int(wet_count[m])
    var tile_start = tile_in_m * 1024
    if tile_start >= wc:
        return
    var s = unsafe_stack_allocation[256, UInt32, address_space=.SHARED]()
    var t = thread_idx.x
    s[t] = 0
    barrier()
    var base = tile_global * 1024
    var rem = wc - tile_start
    if rem >= 1024:
        comptime for j in range(4):
            var k = keys_in[base + t + 256 * j]
            var digit = Int((k >> shift) & UInt32(0xFF))
            _ = Atomic.fetch_add(s + digit, UInt32(1))
    else:
        comptime for j in range(4):
            var off = t + 256 * j
            if off < rem:
                var k = keys_in[base + off]
                var digit = Int((k >> shift) & UInt32(0xFF))
                _ = Atomic.fetch_add(s + digit, UInt32(1))
    barrier()
    tile_hist[tile_global * 256 + t] = s[t]


def radix_scan_tiles_wet[SIZE: Int = 192](wet_count: IPtr, tile_hist: U32Ptr):
    comptime TILES = (SIZE * SIZE) // 1024
    var m = block_idx.x
    var wc = Int(wet_count[m])
    if wc == 0:
        return
    var ntiles = (wc + 1023) // 1024
    var b = thread_idx.x
    var base = m * TILES * 256
    var sum = UInt32(0)
    for tile in range(ntiles):
        var idx = base + tile * 256 + b
        var c = tile_hist[idx]
        tile_hist[idx] = sum
        sum += c
    var sw = unsafe_stack_allocation[8, UInt32, address_space=.SHARED]()
    var lane = b & 31
    var wid = b >> 5
    var wscan = warp.prefix_sum[exclusive=True](sum)
    if lane == 31:
        sw[wid] = wscan + sum
    barrier()
    if wid == 0:
        var wv = sw[lane] if lane < 8 else UInt32(0)
        var ws = warp.prefix_sum[exclusive=True](wv)
        if lane < 8:
            sw[lane] = ws
    barrier()
    var bucket_offset = wscan + sw[wid]
    for tile in range(ntiles):
        var idx = base + tile * 256 + b
        tile_hist[idx] += bucket_offset


def radix_scatter_wet[SIZE: Int = 192](
    keys_in: U32Ptr, idx_in: IPtr, wet_count: IPtr,
    keys_out: U32Ptr, idx_out: IPtr, tile_hist: U32Ptr, shift: UInt32,
):
    comptime PIXELS = SIZE * SIZE
    comptime TILES = PIXELS // 1024
    var tile_global = block_idx.x
    var member = tile_global // TILES
    var tile_in_m = tile_global % TILES
    var wc = Int(wet_count[member])
    var tile_start = tile_in_m * 1024
    if tile_start >= wc:
        return
    var t = thread_idx.x
    var member_base = member * PIXELS
    var tile_base = tile_global * 1024
    var rem = wc - tile_start

    var sk0 = unsafe_stack_allocation[1024, UInt32, address_space=.SHARED]()
    var sk1 = unsafe_stack_allocation[1024, UInt32, address_space=.SHARED]()
    var si0 = unsafe_stack_allocation[1024, Int32, address_space=.SHARED]()
    var si1 = unsafe_stack_allocation[1024, Int32, address_space=.SHARED]()
    var scount = unsafe_stack_allocation[4096, UInt16, address_space=.SHARED]()
    var sblock = unsafe_stack_allocation[256, UInt16, address_space=.SHARED]()
    var gbase = unsafe_stack_allocation[256, UInt32, address_space=.SHARED]()

    if rem >= 1024:
        comptime for j in range(4):
            var off = t + 256 * j
            sk0[off] = keys_in[tile_base + off]
            si0[off] = idx_in[tile_base + off]
    else:
        comptime for j in range(4):
            var off = t + 256 * j
            if off < rem:
                sk0[off] = keys_in[tile_base + off]
                si0[off] = idx_in[tile_base + off]
            else:
                sk0[off] = UInt32(0xFFFFFFFF)
                si0[off] = Int32(-1)
    gbase[t] = tile_hist[tile_global * 256 + t]
    barrier()

    comptime for sub in range(2):
        var sub_shift = shift + UInt32(sub * 4)
        var c = SIMD[DType.uint16, 16](0)
        var k0: UInt32; var k1: UInt32; var k2: UInt32; var k3: UInt32
        var i0: Int32; var i1: Int32; var i2: Int32; var i3: Int32
        comptime if sub == 0:
            k0 = sk0[4 * t + 0]; i0 = si0[4 * t + 0]
            k1 = sk0[4 * t + 1]; i1 = si0[4 * t + 1]
            k2 = sk0[4 * t + 2]; i2 = si0[4 * t + 2]
            k3 = sk0[4 * t + 3]; i3 = si0[4 * t + 3]
        else:
            k0 = sk1[4 * t + 0]; i0 = si1[4 * t + 0]
            k1 = sk1[4 * t + 1]; i1 = si1[4 * t + 1]
            k2 = sk1[4 * t + 2]; i2 = si1[4 * t + 2]
            k3 = sk1[4 * t + 3]; i3 = si1[4 * t + 3]
        var d0 = Int((k0 >> sub_shift) & UInt32(15))
        var d1 = Int((k1 >> sub_shift) & UInt32(15))
        var d2 = Int((k2 >> sub_shift) & UInt32(15))
        var d3 = Int((k3 >> sub_shift) & UInt32(15))
        c[d0] += 1; c[d1] += 1; c[d2] += 1; c[d3] += 1
        comptime for b in range(16):
            scount[b * 256 + t] = c[b]
        barrier()
        var my_sum = UInt32(0)
        comptime for j in range(16):
            my_sum += UInt32(scount[16 * t + j])
        var sw = unsafe_stack_allocation[8, UInt32, address_space=.SHARED]()
        var lane = t & 31
        var wid = t >> 5
        var wscan = warp.prefix_sum[exclusive=True](my_sum)
        if lane == 31:
            sw[wid] = wscan + my_sum
        barrier()
        if wid == 0:
            var wv = sw[lane] if lane < 8 else UInt32(0)
            var ws = warp.prefix_sum[exclusive=True](wv)
            if lane < 8:
                sw[lane] = ws
        barrier()
        var run = UInt16(wscan + sw[wid])
        comptime for j in range(16):
            var v = scount[16 * t + j]
            scount[16 * t + j] = run
            run += v
        barrier()
        var p0 = Int(scount[d0 * 256 + t]); scount[d0 * 256 + t] = UInt16(p0 + 1)
        var p1 = Int(scount[d1 * 256 + t]); scount[d1 * 256 + t] = UInt16(p1 + 1)
        var p2 = Int(scount[d2 * 256 + t]); scount[d2 * 256 + t] = UInt16(p2 + 1)
        var p3 = Int(scount[d3 * 256 + t]); scount[d3 * 256 + t] = UInt16(p3 + 1)
        comptime if sub == 0:
            sk1[p0] = k0; si1[p0] = i0
            sk1[p1] = k1; si1[p1] = i1
            sk1[p2] = k2; si1[p2] = i2
            sk1[p3] = k3; si1[p3] = i3
        else:
            sk0[p0] = k0; si0[p0] = i0
            sk0[p1] = k1; si0[p1] = i1
            sk0[p2] = k2; si0[p2] = i2
            sk0[p3] = k3; si0[p3] = i3
        barrier()

    comptime for j in range(4):
        var idx = t + 256 * j
        var d = Int((sk0[idx] >> shift) & UInt32(0xFF))
        if idx == 0 or d != Int((sk0[idx - 1] >> shift) & UInt32(0xFF)):
            sblock[d] = UInt16(idx)
    barrier()

    comptime for j in range(4):
        var idx = t + 256 * j
        var ix = si0[idx]
        if ix >= 0:
            var k = sk0[idx]
            var d = Int((k >> shift) & UInt32(0xFF))
            var dst = member_base + Int(gbase[d]) + (idx - Int(sblock[d]))
            keys_out[dst] = k
            idx_out[dst] = ix


def radix_fixup_ties_wet[SIZE: Int = 192](
    field: FPtr, keys: U32Ptr, indices: IPtr, wet_count: IPtr, total: Int32,
):
    """Exact (lo, idx) ordering for any rare wet pixels sharing identical float32 hi."""
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(total):
        return
    var m = i // PIXELS
    var r = i % PIXELS
    var wc = Int(wet_count[m])
    if r >= wc:
        return
    var k = keys[i]
    if r > 0 and keys[i - 1] == k:
        return
    if r + 1 >= wc or keys[i + 1] != k:
        return
    var base = m * PIXELS
    var end = r + 2
    while end < wc and keys[base + end] == k:
        end += 1
    for a in range(r + 1, end):
        var ix = indices[base + a]
        var lo = field[2 * (base + Int(ix)) + 1]
        var b = a - 1
        while b >= r:
            var bix = indices[base + b]
            var blo = field[2 * (base + Int(bix)) + 1]
            if blo > lo or (blo == lo and bix > ix):
                indices[base + b + 1] = bix
                b -= 1
            else:
                break
        indices[base + b + 1] = ix


def prepare_cdf_wet[SIZE: Int](wet_count: IPtr, params: FPtr, cutoffs: FPtr, count: Int32):
    comptime PIXELS = SIZE * SIZE
    var m = global_idx.x
    if m < Int(count):
        var target = params + 60
        var low = get(target, 0)
        var cutoff = low
        var wet = Int(wet_count[m])
        var dry_m = PIXELS - wet
        var a = 0
        var b = PIXELS
        while a < b:
            var mid = (a + b) // 2
            if not less(low, get(target, mid)):
                a = mid + 1
            else:
                b = mid
        if PIXELS - a > wet:
            var r = dd_mul(dd_div(D2(Float32(dry_m), 0), D2(Float32(PIXELS), 0)), D2(Float32(PIXELS - 1), 0))
            var index = dd_floor(r)
            var fraction = dd_add(r, -D2(Float32(index), 0))
            cutoff = dd_add(dd_mul(get(target, index), dd_add(D2(1, 0), -fraction)), dd_mul(get(target, min(index + 1, PIXELS - 1)), fraction))
        put(cutoffs, m, cutoff)


def apply_cdf_wet[SIZE: Int = 192](
    indices: IPtr, wet_count: IPtr, params: FPtr, cutoffs: FPtr,
    matched: FPtr, count: Int32,
):
    comptime PIXELS = SIZE * SIZE
    var i = global_idx.x
    if i >= Int(count) * PIXELS:
        return
    var m = i // PIXELS
    var r = i % PIXELS
    var wc = Int(wet_count[m])
    if r >= wc:
        return
    var rank = (PIXELS - wc) + r
    var target = params + 60
    var low_t = get(target, 0)
    var value = get(target, rank)
    if less(value, get(cutoffs, m)):
        value = low_t
    put(matched, m * PIXELS + Int(indices[i]), value)
