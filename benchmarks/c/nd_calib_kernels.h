/* SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: benchmarks/README.md
 * References: none
 *
 * Calibration kernels for the P0 baseline machines. They are plain C loops written for this
 * harness: they show what the compiler and memory system deliver without any NumPower design
 * (no blocking heuristics, no explicit SIMD). They are not NumPower kernels.
 *
 * nd_calib_kernels.c is compiled once per variant with ND_CALIB_SUFFIX set to the variant name
 * (base: the compiler's default target; avx2: x86-64 with AVX2 enabled).
 */
#ifndef ND_CALIB_KERNELS_H
#define ND_CALIB_KERNELS_H

#include <stdint.h>

#include "nd_bench.h"

typedef void (*nd_calib_add_f32_fn)(float *ND_BENCH_RESTRICT c, const float *ND_BENCH_RESTRICT a,
                                     const float *ND_BENCH_RESTRICT b, int64_t n);
typedef void (*nd_calib_copy_f32_fn)(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src, int64_t n);
/* dst (cols x rows, C order) = transpose of src (rows x cols, C order) */
typedef void (*nd_calib_transpose_f32_fn)(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src,
                                          int64_t rows, int64_t cols);

typedef struct nd_calib_kernels {
    const char               *variant;
    nd_calib_add_f32_fn       add_f32;
    nd_calib_copy_f32_fn      copy_f32;
    nd_calib_transpose_f32_fn transpose_read_rows;  /* walks src rows: contiguous reads, strided writes */
    nd_calib_transpose_f32_fn transpose_write_rows; /* walks dst rows: contiguous writes, strided reads */
    nd_calib_transpose_f32_fn transpose_tiled32;    /* 32 x 32 square blocks, scalar inner loops */
} nd_calib_kernels;

#define ND_CALIB_DECLARE(sfx)                                                                       \
    void nd_calib_add_f32_##sfx(float *ND_BENCH_RESTRICT c, const float *ND_BENCH_RESTRICT a,       \
                                const float *ND_BENCH_RESTRICT b, int64_t n);                       \
    void nd_calib_copy_f32_##sfx(float *ND_BENCH_RESTRICT dst, const float *ND_BENCH_RESTRICT src,  \
                                 int64_t n);                                                        \
    void nd_calib_transpose_read_rows_f32_##sfx(float *ND_BENCH_RESTRICT dst,                       \
                                                const float *ND_BENCH_RESTRICT src,                 \
                                                int64_t rows, int64_t cols);                        \
    void nd_calib_transpose_write_rows_f32_##sfx(float *ND_BENCH_RESTRICT dst,                      \
                                                 const float *ND_BENCH_RESTRICT src,                \
                                                 int64_t rows, int64_t cols);                       \
    void nd_calib_transpose_tiled32_f32_##sfx(float *ND_BENCH_RESTRICT dst,                         \
                                              const float *ND_BENCH_RESTRICT src,                   \
                                              int64_t rows, int64_t cols);

ND_CALIB_DECLARE(base)
#if defined(ND_CALIB_HAVE_AVX2)
ND_CALIB_DECLARE(avx2)
#endif

#endif /* ND_CALIB_KERNELS_H */
