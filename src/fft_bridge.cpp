// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Michael Pishchagin and mojoSTEPS contributors.
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "../third_party/pocketfft/pocketfft_hdronly.h"
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace {
std::mutex g_plan_cache_mutex;
std::unordered_set<int> g_cached_sizes;

void ensure_plan_cached(int n, const pocketfft::shape_t &shape,
                        const pocketfft::shape_t &axes,
                        const pocketfft::stride_t &real_stride,
                        const pocketfft::stride_t &frequency_stride) {
    std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
    if (g_cached_sizes.count(n)) return;
    std::vector<double> r(std::size_t(n) * std::size_t(n), 0.0);
    std::vector<std::complex<double>> f(std::size_t(n) * std::size_t(n / 2 + 1));
    pocketfft::r2c(shape, real_stride, frequency_stride, axes, true, r.data(), f.data(), 1.0, 1);
    pocketfft::c2r(shape, frequency_stride, real_stride, axes, false, f.data(), r.data(), 1.0, 1);
    g_cached_sizes.insert(n);
}

struct Plan {
    int n;
    double *real;
    std::complex<double> *frequency;
    bool inverse;
    pocketfft::shape_t shape;
    pocketfft::shape_t axes;
    pocketfft::stride_t real_stride;
    pocketfft::stride_t frequency_stride;
    Plan(int n_, double *r_, std::complex<double> *f_, bool inv_)
        : n(n_),
          real(r_),
          frequency(f_),
          inverse(inv_),
          shape{std::size_t(n_), std::size_t(n_)},
          axes{0, 1},
          real_stride{n_ * std::ptrdiff_t(sizeof(double)), sizeof(double)},
          frequency_stride{(n_ / 2 + 1) * std::ptrdiff_t(sizeof(std::complex<double>)),
                           sizeof(std::complex<double>)} {
        ensure_plan_cached(n_, shape, axes, real_stride, frequency_stride);
    }
};
}
extern "C" void *mojosteps_fft_plan(std::int32_t n, double *real,
                                     double *frequency, std::int32_t inverse) noexcept {
    try { return new Plan(n, real, reinterpret_cast<std::complex<double> *>(frequency), inverse != 0); }
    catch (...) { std::abort(); }
}
extern "C" void mojosteps_fft_destroy(void *plan) noexcept {
    delete static_cast<Plan *>(plan);
}
extern "C" void mojosteps_fft_execute(void *opaque) noexcept {
    auto &p = *static_cast<Plan *>(opaque);
    try {
        // Unscaled transforms preserve the existing Mojo inverse / N^2 convention.
        if (p.inverse)
            pocketfft::c2r(p.shape, p.frequency_stride, p.real_stride, p.axes, false,
                          p.frequency, p.real, 1.0, 1);
        else
            pocketfft::r2c(p.shape, p.real_stride, p.frequency_stride, p.axes, true,
                          p.real, p.frequency, 1.0, 1);
    } catch (...) { std::abort(); }
}

namespace {
struct GpuCacheSlot {
    int size = 0;
    int members = 0;
    int leads = 0;
    int flags = 0;
    void *ptr = nullptr;
    void (*destroy)(void *) = nullptr;
};
GpuCacheSlot g_gpu_cache;
}

extern "C" void *mojosteps_gpu_cache_get(std::int32_t size, std::int32_t members,
                                         std::int32_t leads, std::int32_t flags) noexcept {
    if (g_gpu_cache.ptr && g_gpu_cache.size == size &&
        g_gpu_cache.members == members && g_gpu_cache.leads == leads &&
        g_gpu_cache.flags == flags) {
        return g_gpu_cache.ptr;
    }
    return nullptr;
}

extern "C" void mojosteps_gpu_cache_set(std::int32_t size, std::int32_t members,
                                        std::int32_t leads, std::int32_t flags,
                                        void *ptr, void (*destroy)(void *)) noexcept {
    if (g_gpu_cache.ptr && g_gpu_cache.ptr != ptr && g_gpu_cache.destroy) {
        g_gpu_cache.destroy(g_gpu_cache.ptr);
    }
    g_gpu_cache.size = size;
    g_gpu_cache.members = members;
    g_gpu_cache.leads = leads;
    g_gpu_cache.flags = flags;
    g_gpu_cache.ptr = ptr;
    g_gpu_cache.destroy = destroy;
}
