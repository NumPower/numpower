/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: System V x86-64 psABI (micro-architecture levels); Intel SDM Vol. 2A (CPUID leaves
 *             1, 7, 0x80000001, XGETBV); Arm Architecture Reference Manual (Advanced SIMD);
 *             ISO/IEC 9899:2011 (N1570) 6.7.3.1 (restrict)
 */

/*
 * CPU feature detection, ISA tier selection and the per-tier kernel table.
 *
 * The core holds no mutable global. Everything here is a pure function of its arguments, apart
 * from nd_cpu_detect, which reads the processor. The binding calls nd_cpu_detect once, resolves
 * the tier (docs/spec/build.md#isa-override) and fills ONE table with nd_kernel_table_fill during
 * module start-up; the table is only read afterwards.
 *
 * Tiers that are not compiled in (the compiler rejected their flags, or the architecture is
 * another one) fail nd_kernel_table_fill. The caller then tries the next lower tier; the
 * baseline of the target architecture is always compiled, so some tier always fills.
 */

#ifndef ND_DISPATCH_H
#define ND_DISPATCH_H

#include "nd_common.h"

/* Tiers. No enumerator is zero, so a zeroed variable is not a valid tier. */
/* The x86-64 tiers are ordered: a higher value needs a superset of the lower ones. */

typedef enum nd_isa_tier {
    ND_ISA_X86_64 = 1, /* baseline: the x86-64 base ISA (SSE2) */
    ND_ISA_X86_64_V2 = 2,
    ND_ISA_X86_64_V3 = 3,
    ND_ISA_X86_64_V4 = 4,
    ND_ISA_AARCH64 = 16 /* baseline of AArch64: Advanced SIMD (NEON) */
} nd_isa_tier;

/* CPU features. NumPower's own bit numbering (not the CPUID one). */

typedef struct nd_cpu_features {
    uint64_t bits;
} nd_cpu_features;

/* x86-64: instruction sets. */
#define ND_CPU_SSE3 (UINT64_C(1) << 0)
#define ND_CPU_SSSE3 (UINT64_C(1) << 1)
#define ND_CPU_SSE41 (UINT64_C(1) << 2)
#define ND_CPU_SSE42 (UINT64_C(1) << 3)
#define ND_CPU_POPCNT (UINT64_C(1) << 4)
#define ND_CPU_CX16 (UINT64_C(1) << 5)  /* CMPXCHG16B */
#define ND_CPU_LAHF (UINT64_C(1) << 6)  /* LAHF and SAHF in 64-bit mode */
#define ND_CPU_MOVBE (UINT64_C(1) << 7)
#define ND_CPU_LZCNT (UINT64_C(1) << 8) /* reported as ABM on AMD */
#define ND_CPU_AVX (UINT64_C(1) << 9)
#define ND_CPU_AVX2 (UINT64_C(1) << 10)
#define ND_CPU_FMA (UINT64_C(1) << 11)
#define ND_CPU_F16C (UINT64_C(1) << 12)
#define ND_CPU_BMI1 (UINT64_C(1) << 13)
#define ND_CPU_BMI2 (UINT64_C(1) << 14)
#define ND_CPU_AVX512F (UINT64_C(1) << 15)
#define ND_CPU_AVX512DQ (UINT64_C(1) << 16)
#define ND_CPU_AVX512CD (UINT64_C(1) << 17)
#define ND_CPU_AVX512BW (UINT64_C(1) << 18)
#define ND_CPU_AVX512VL (UINT64_C(1) << 19)

/* x86-64: operating-system state (XGETBV with index 0, only read when OSXSAVE is set). */
#define ND_CPU_OSXSAVE (UINT64_C(1) << 20)
#define ND_CPU_OS_YMM (UINT64_C(1) << 21) /* XCR0 bits 1 and 2: SSE and AVX state enabled */
#define ND_CPU_OS_ZMM (UINT64_C(1) << 22) /* XCR0 bits 1, 2, 5, 6 and 7: also opmask and ZMM */

/* AArch64: Advanced SIMD is architectural (always set there); the rest comes from the hwcaps. */
#define ND_CPU_NEON (UINT64_C(1) << 32)
#define ND_CPU_A64_FP16 (UINT64_C(1) << 33)
#define ND_CPU_A64_DOTPROD (UINT64_C(1) << 34)
#define ND_CPU_A64_I8MM (UINT64_C(1) << 35)
#define ND_CPU_A64_BF16 (UINT64_C(1) << 36)
#define ND_CPU_A64_SVE (UINT64_C(1) << 37)

/* x86-64: the features each psABI level needs. A level includes the one below it. */
#define ND_CPU_LEVEL_V2                                                                            \
    (ND_CPU_SSE3 | ND_CPU_SSSE3 | ND_CPU_SSE41 | ND_CPU_SSE42 | ND_CPU_POPCNT | ND_CPU_CX16 |      \
     ND_CPU_LAHF)
#define ND_CPU_LEVEL_V3                                                                            \
    (ND_CPU_LEVEL_V2 | ND_CPU_AVX | ND_CPU_AVX2 | ND_CPU_BMI1 | ND_CPU_BMI2 | ND_CPU_F16C |        \
     ND_CPU_FMA | ND_CPU_LZCNT | ND_CPU_MOVBE | ND_CPU_OS_YMM)
#define ND_CPU_LEVEL_V4                                                                            \
    (ND_CPU_LEVEL_V3 | ND_CPU_AVX512F | ND_CPU_AVX512BW | ND_CPU_AVX512CD | ND_CPU_AVX512DQ |       \
     ND_CPU_AVX512VL | ND_CPU_OS_ZMM)

/* Kernel table (the P1 spike table: one slot per tier; the kernel phase replaces it). */

/*
 * restrict for kernel parameters. cl spells it __restrict (clang-cl accepts that too). The
 * qualifier is part of the function type on cl, so the kernel definitions, their prototypes and
 * the function pointer types below all spell it the same way.
 */
#ifndef ND_RESTRICT
#if ND_CC_MSVC || ND_CC_CLANG_CL
#define ND_RESTRICT __restrict
#else
#define ND_RESTRICT restrict
#endif
#endif

/*
 * out[i] = a[i] + b[i] for 0 <= i < n. The arrays must not overlap, except that a and b may be
 * the same array (both are only read), so the compiler may vectorise without an overlap test.
 * Any alignment is accepted; n <= 0 does nothing.
 */
typedef void (*nd_add_f64_fn)(int64_t n, const double *ND_RESTRICT a, const double *ND_RESTRICT b,
                              double *ND_RESTRICT out);

typedef struct nd_kernel_table {
    nd_isa_tier tier; /* the tier these slots belong to; 0 (invalid) in a zeroed table */
    nd_add_f64_fn add_f64;
} nd_kernel_table;

/* Functions. */

/*
 * Read the processor: CPUID and XGETBV on x86-64, the hardware capabilities on AArch64. Pure
 * (no state is kept), cheap, and safe to call from any thread.
 */
ND_NODISCARD nd_cpu_features nd_cpu_detect(void);

/*
 * The best tier of the running architecture that `f` supports. On x86-64 a tier needs every
 * feature of its level and all lower levels (ND_CPU_LEVEL_*); the baseline needs nothing. On
 * AArch64 the answer is always ND_ISA_AARCH64, because Advanced SIMD is architectural.
 */
nd_isa_tier nd_isa_best(nd_cpu_features f);

/*
 * Parse an override string (docs/spec/build.md#isa-override). `s` is NOT NUL-terminated: exactly
 * `len` bytes are read (a NULL `s` is accepted when `len` is 0). Leading and trailing ASCII
 * whitespace is ignored, letters compare without regard to case, and a NUL byte inside the text
 * makes it invalid. Accepted: "" and "auto" (sets *is_auto), "baseline" (the baseline of the
 * running architecture), "x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4" and "aarch64"; a name
 * of the other architecture is rejected.
 *
 * On success *is_auto and *out are both written: for "auto", *is_auto is true and *out is the
 * baseline tier; otherwise *is_auto is false and *out is the tier. On failure neither is written.
 */
ND_NODISCARD bool nd_isa_parse(const char *s, size_t len, nd_isa_tier *out, bool *is_auto);

/* "x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4", "aarch64", or "invalid" for anything else. */
const char *nd_isa_name(nd_isa_tier t);

/*
 * The tier to use. With is_auto the answer is `best`. Otherwise it is `requested`, capped at
 * `best` (a tier of another architecture, or a value that is no tier at all, is capped too).
 * *capped (may be NULL) tells whether the request was lowered; it is false for auto.
 */
nd_isa_tier nd_isa_resolve(bool is_auto, nd_isa_tier requested, nd_isa_tier best, bool *capped);

/* Whether kernels for the tier were built into this binary (never reads the CPU). */
bool nd_isa_compiled(nd_isa_tier t);

/*
 * Fill `t` with the kernels of `tier`; never reads the CPU, so it also fills tiers the CPU cannot
 * run (the caller must not call those kernels). Returns false when the tier is not compiled in;
 * the table is then zeroed. The caller falls back to the next lower tier and warns once.
 */
ND_NODISCARD bool nd_kernel_table_fill(nd_kernel_table *t, nd_isa_tier tier);

#endif /* ND_DISPATCH_H */
