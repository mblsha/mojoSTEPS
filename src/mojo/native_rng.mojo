# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
# Adapted algorithm notices: see NOTICE and third_party/.
"""MT19937 and legacy polar normals compatible with NumPy RandomState."""

from std.math import log, sqrt
from std.ffi import external_call
from native_fft import F64Ptr


struct MT19937(Movable):
    var state: List[UInt32]
    var position: Int
    var cached: Float64
    var has_cached: Bool

    def __init__(out self, seed: UInt32):
        self.state = List[UInt32](length=624, fill=0)
        self.state[0] = seed
        for i in range(1, 624):
            var previous = self.state[i - 1]
            self.state[i] = UInt32(1812433253) * (previous ^ (previous >> 30)) + UInt32(i)
        self.position = 624
        self.cached = 0
        self.has_cached = False

    @inline(.always)
    def twist(mut self):
        var s = self.state.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        comptime UPPER = SIMD[DType.uint32, 4](0x80000000)
        comptime LOWER = SIMD[DType.uint32, 4](0x7fffffff)
        comptime MATRIX_A = SIMD[DType.uint32, 4](0x9908b0df)
        comptime ONE = SIMD[DType.uint32, 4](1)
        var i = 0
        while i <= 223:
            var y = (s.unsafe_load[width=4](i) & UPPER) | (s.unsafe_load[width=4](i + 1) & LOWER)
            s.unsafe_store[width=4](i, s.unsafe_load[width=4](i + 397) ^ (y >> 1) ^ (MATRIX_A * (y & ONE)))
            i += 4
        while i < 227:
            var value = (s[unsafe_offset=i] & UInt32(0x80000000)) | (s[unsafe_offset=i + 1] & UInt32(0x7fffffff))
            s[unsafe_offset=i] = s[unsafe_offset=i + 397] ^ (value >> 1) ^ (UInt32(0x9908b0df) * (value & 1))
            i += 1
        while i <= 619:
            var y = (s.unsafe_load[width=4](i) & UPPER) | (s.unsafe_load[width=4](i + 1) & LOWER)
            s.unsafe_store[width=4](i, s.unsafe_load[width=4](i - 227) ^ (y >> 1) ^ (MATRIX_A * (y & ONE)))
            i += 4
        while i < 623:
            var value = (s[unsafe_offset=i] & UInt32(0x80000000)) | (s[unsafe_offset=i + 1] & UInt32(0x7fffffff))
            s[unsafe_offset=i] = s[unsafe_offset=i - 227] ^ (value >> 1) ^ (UInt32(0x9908b0df) * (value & 1))
            i += 1
        var last = (s[unsafe_offset=623] & UInt32(0x80000000)) | (s[unsafe_offset=0] & UInt32(0x7fffffff))
        s[unsafe_offset=623] = s[unsafe_offset=396] ^ (last >> 1) ^ (UInt32(0x9908b0df) * (last & 1))
        self.position = 0

    @inline(.always)
    def next_u32(mut self) -> UInt32:
        if self.position >= 624:
            self.twist()
        var value = self.state.unsafe_ptr()[self.position]
        self.position += 1
        value ^= value >> 11
        value ^= (value << 7) & UInt32(0x9d2c5680)
        value ^= (value << 15) & UInt32(0xefc60000)
        value ^= value >> 18
        return value

    @inline(.always)
    def uniform(mut self) -> Float64:
        var a = self.next_u32() >> 5
        var b = self.next_u32() >> 6
        return (Float64(a) * 67108864.0 + Float64(b)) * (1.0 / 9007199254740992.0)

    def below(mut self, limit: UInt32) -> UInt32:
        var mask = limit - 1
        mask |= mask >> 1
        mask |= mask >> 2
        mask |= mask >> 4
        mask |= mask >> 8
        mask |= mask >> 16
        var value = self.next_u32() & mask
        while value >= limit:
            value = self.next_u32() & mask
        return value

    @inline(.always)
    def normal(mut self) -> Float64:
        if self.has_cached:
            self.has_cached = False
            return self.cached
        var x = 0.0
        var y = 0.0
        var radius = 2.0
        while radius >= 1.0 or radius == 0.0:
            x = 2.0 * self.uniform() - 1.0
            y = 2.0 * self.uniform() - 1.0
            radius = x * x + y * y
        var scale = sqrt(-2.0 * log(radius) / radius)
        self.cached = scale * x
        self.has_cached = True
        return scale * y

    def fill_normals(mut self, dst: F64Ptr, count: Int):
        var i = 0
        if self.has_cached and count > 0:
            dst[unsafe_offset=0] = self.cached
            self.has_cached = False
            i = 1
        var s = self.state.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        comptime INV_2_53 = 1.0 / 9007199254740992.0
        while i + 7 < count:
            var xv = SIMD[DType.float64, 4](0.0)
            var yv = SIMD[DType.float64, 4](0.0)
            var rv = SIMD[DType.float64, 4](0.0)
            comptime for lane in range(4):
                var x: Float64
                var y: Float64
                var radius: Float64
                while True:
                    if self.position <= 620:
                        var w = s.unsafe_load[width=4](self.position)
                        self.position += 4
                        w ^= w >> 11
                        w ^= (w << 7) & UInt32(0x9d2c5680)
                        w ^= (w << 15) & UInt32(0xefc60000)
                        w ^= w >> 18
                        var u0 = (Float64(w[0] >> 5) * 67108864.0 + Float64(w[1] >> 6)) * INV_2_53
                        var u1 = (Float64(w[2] >> 5) * 67108864.0 + Float64(w[3] >> 6)) * INV_2_53
                        x = 2.0 * u0 - 1.0
                        y = 2.0 * u1 - 1.0
                    else:
                        x = 2.0 * self.uniform() - 1.0
                        y = 2.0 * self.uniform() - 1.0
                    radius = x * x + y * y
                    if radius < 1.0 and radius > 0.0:
                        break
                xv[lane] = x
                yv[lane] = y
                rv[lane] = radius
            var scale = sqrt(-2.0 * log(rv) / rv)
            var first = scale * yv
            var second = scale * xv
            dst[unsafe_offset=i] = first[0]
            dst[unsafe_offset=i + 1] = second[0]
            dst[unsafe_offset=i + 2] = first[1]
            dst[unsafe_offset=i + 3] = second[1]
            dst[unsafe_offset=i + 4] = first[2]
            dst[unsafe_offset=i + 5] = second[2]
            dst[unsafe_offset=i + 6] = first[3]
            dst[unsafe_offset=i + 7] = second[3]
            i += 8
        while i + 1 < count:
            var x: Float64
            var y: Float64
            var radius: Float64
            while True:
                x = 2.0 * self.uniform() - 1.0
                y = 2.0 * self.uniform() - 1.0
                radius = x * x + y * y
                if radius < 1.0 and radius > 0.0:
                    break
            var scale = sqrt(-2.0 * log(radius) / radius)
            dst[unsafe_offset=i] = scale * y
            dst[unsafe_offset=i + 1] = scale * x
            i += 2
        if i < count:
            dst[unsafe_offset=i] = self.normal()

    def laplace(mut self) -> Float64:
        var value = self.uniform()
        if value >= 0.5:
            return -log(2.0 - value - value) / sqrt(2.0)
        return log(value + value) / sqrt(2.0)
