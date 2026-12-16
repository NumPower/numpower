/* SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: benchmarks/README.md
 * References: none
 *
 * Plain C calibration loops (see nd_calib_kernels.h). Compiled once per variant; the build
 * defines ND_CALIB_SUFFIX (base or avx2) and the variant's ISA flags. Vectorization is left to
 * the compiler on purpose: these numbers calibrate the machine and the compiler, not NumPower.
 */
#include "nd_calib_kernels.h"

#ifndef ND_CALIB_SUFFIX
#  error "ND_CALIB_SUFFIX must name the variant (base or avx2)"
#endif

#define ND_CALIB_CAT2(a, b) a##b
#define ND_CALIB_CAT(a, b) ND_CALIB_CAT2(a, b)
#define ND_CALIB_FN(name) ND_CALIB_CAT(name, ND_CALIB_SUFFIX)

void ND_CALIB_FN(nd_calib_add_f32_)(float *ND_BENCH_RESTRICT c, const float *ND_BENCH_RESTRICT a,
                                    const float *ND_BENCH_RESTRICT b, int64_t n)
{
    int64_t i;
    for (i = 0; i < n; ++i)
        c[i] = a[i] + b[i];
}

void ND_CALIB_FN(nd_calib_copy_f32_)(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src, int64_t n)
{
    int64_t i;
    for (i = 0; i < n; ++i)
        dst[i] = src[i];
}

void ND_CALIB_FN(nd_calib_transpose_read_rows_f32_)(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src,
                                                    int64_t rows, int64_t cols)
{
    int64_t r, k;
    for (r = 0; r < rows; ++r) {
        const float *in = src + r * cols;
        for (k = 0; k < cols; ++k)
            dst[k * rows + r] = in[k];
    }
}

void ND_CALIB_FN(nd_calib_transpose_write_rows_f32_)(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src,
                                                     int64_t rows, int64_t cols)
{
    int64_t k, r;
    for (k = 0; k < cols; ++k) {
        float *out = dst + k * rows;
        for (r = 0; r < rows; ++r)
            out[r] = src[r * cols + k];
    }
}

void ND_CALIB_FN(nd_calib_transpose_tiled32_f32_)(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src,
                                                  int64_t rows, int64_t cols)
{
    enum { TILE = 32 };
    int64_t r0, k0, r, k;
    for (r0 = 0; r0 < rows; r0 += TILE) {
        int64_t r1 = r0 + TILE < rows ? r0 + TILE : rows;
        for (k0 = 0; k0 < cols; k0 += TILE) {
            int64_t k1 = k0 + TILE < cols ? k0 + TILE : cols;
            for (r = r0; r < r1; ++r)
                for (k = k0; k < k1; ++k)
                    dst[k * rows + r] = src[r * cols + k];
        }
    }
}
