/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: Intel SDM Vol. 2A (CPUID leaf 1 ECX, leaf 7 subleaf 0 EBX, leaf 0x80000001 ECX,
 *             XGETBV); System V x86-64 psABI (micro-architecture levels); Arm Architecture
 *             Reference Manual (Advanced SIMD); ISO/IEC 9899:2011 (N1570) 5.1.2.3
 */

/*
 * CPU detection, tier selection and kernel table filling (see dispatch.h).
 *
 * This file defines no object: names, tables and limits are code and string literals, so the
 * core library stays free of writable data. It avoids the printf family (see nd_platform.c).
 */

#include "nd_fp.h"
#include "dispatch.h"
#include "nd_platform.h"
#include "../kernels/nd_kern.h"

#if !ND_ARCH_X86_64 && !ND_ARCH_AARCH64
#error "dispatch.c: only x86-64 and AArch64 have kernel tiers"
#endif

/* Detection. */

#if ND_ARCH_X86_64

/* `flag` when bit number `bit` of `reg` is set, otherwise 0. */
static uint64_t nd_cpu_bit(uint32_t reg, unsigned bit, uint64_t flag) {
    return ((reg >> bit) & 1u) != 0 ? flag : 0;
}

static nd_cpu_features nd_cpu_detect_x86(void) {
    nd_cpu_features f;
    uint32_t regs[4] = {0, 0, 0, 0};
    uint32_t max_basic = 0;
    uint32_t max_extended = 0;
    uint64_t bits = 0;

    nd_cpuid(0, 0, regs);
    max_basic = regs[0];
    nd_cpuid(UINT32_C(0x80000000), 0, regs);
    max_extended = regs[0];

    /* Leaf 1, ECX. Every x86-64 processor has leaf 1. */
    if (max_basic >= 1) {
        uint32_t ecx = 0;

        nd_cpuid(1, 0, regs);
        ecx = regs[2];
        bits |= nd_cpu_bit(ecx, 0, ND_CPU_SSE3);
        bits |= nd_cpu_bit(ecx, 9, ND_CPU_SSSE3);
        bits |= nd_cpu_bit(ecx, 12, ND_CPU_FMA);
        bits |= nd_cpu_bit(ecx, 13, ND_CPU_CX16);
        bits |= nd_cpu_bit(ecx, 19, ND_CPU_SSE41);
        bits |= nd_cpu_bit(ecx, 20, ND_CPU_SSE42);
        bits |= nd_cpu_bit(ecx, 22, ND_CPU_MOVBE);
        bits |= nd_cpu_bit(ecx, 23, ND_CPU_POPCNT);
        bits |= nd_cpu_bit(ecx, 27, ND_CPU_OSXSAVE);
        bits |= nd_cpu_bit(ecx, 28, ND_CPU_AVX);
        bits |= nd_cpu_bit(ecx, 29, ND_CPU_F16C);
    }

    /* Leaf 7 subleaf 0, EBX. */
    if (max_basic >= 7) {
        uint32_t ebx = 0;

        nd_cpuid(7, 0, regs);
        ebx = regs[1];
        bits |= nd_cpu_bit(ebx, 3, ND_CPU_BMI1);
        bits |= nd_cpu_bit(ebx, 5, ND_CPU_AVX2);
        bits |= nd_cpu_bit(ebx, 8, ND_CPU_BMI2);
        bits |= nd_cpu_bit(ebx, 16, ND_CPU_AVX512F);
        bits |= nd_cpu_bit(ebx, 17, ND_CPU_AVX512DQ);
        bits |= nd_cpu_bit(ebx, 28, ND_CPU_AVX512CD);
        bits |= nd_cpu_bit(ebx, 30, ND_CPU_AVX512BW);
        bits |= nd_cpu_bit(ebx, 31, ND_CPU_AVX512VL);
    }

    /* Leaf 0x80000001, ECX. */
    if (max_extended >= UINT32_C(0x80000001)) {
        uint32_t ecx = 0;

        nd_cpuid(UINT32_C(0x80000001), 0, regs);
        ecx = regs[2];
        bits |= nd_cpu_bit(ecx, 0, ND_CPU_LAHF);
        bits |= nd_cpu_bit(ecx, 5, ND_CPU_LZCNT);
    }

    /*
     * State the operating system saves and restores. XGETBV faults without OSXSAVE, and
     * nd_xgetbv returns 0 then, so no state bit is ever set for a system that has not enabled
     * XSAVE.
     */
    if ((bits & ND_CPU_OSXSAVE) != 0) {
        uint64_t xcr0 = nd_xgetbv(0);

        if ((xcr0 & UINT64_C(0x06)) == UINT64_C(0x06)) {
            bits |= ND_CPU_OS_YMM;
        }
        if ((xcr0 & UINT64_C(0xE6)) == UINT64_C(0xE6)) {
            bits |= ND_CPU_OS_ZMM;
        }
    }

    f.bits = bits;
    return f;
}

#endif /* ND_ARCH_X86_64 */

#if ND_ARCH_AARCH64

static nd_cpu_features nd_cpu_detect_aarch64(void) {
    nd_cpu_features f;
    uint64_t hw = nd_aarch64_hwcaps();
    uint64_t bits = ND_CPU_NEON; /* architectural: set whatever the system reports */

    if ((hw & ND_A64_HW_FP16) != 0) {
        bits |= ND_CPU_A64_FP16;
    }
    if ((hw & ND_A64_HW_DOTPROD) != 0) {
        bits |= ND_CPU_A64_DOTPROD;
    }
    if ((hw & ND_A64_HW_I8MM) != 0) {
        bits |= ND_CPU_A64_I8MM;
    }
    if ((hw & ND_A64_HW_BF16) != 0) {
        bits |= ND_CPU_A64_BF16;
    }
    if ((hw & ND_A64_HW_SVE) != 0) {
        bits |= ND_CPU_A64_SVE;
    }
    f.bits = bits;
    return f;
}

#endif /* ND_ARCH_AARCH64 */

ND_NODISCARD nd_cpu_features nd_cpu_detect(void) {
#if ND_ARCH_X86_64
    return nd_cpu_detect_x86();
#else
    return nd_cpu_detect_aarch64();
#endif
}

nd_isa_tier nd_isa_best(nd_cpu_features f) {
#if ND_ARCH_X86_64
    if ((f.bits & ND_CPU_LEVEL_V4) == ND_CPU_LEVEL_V4) {
        return ND_ISA_X86_64_V4;
    }
    if ((f.bits & ND_CPU_LEVEL_V3) == ND_CPU_LEVEL_V3) {
        return ND_ISA_X86_64_V3;
    }
    if ((f.bits & ND_CPU_LEVEL_V2) == ND_CPU_LEVEL_V2) {
        return ND_ISA_X86_64_V2;
    }
    return ND_ISA_X86_64;
#else
    /* Advanced SIMD is part of the base architecture: no feature bit can make it unavailable. */
    (void)f;
    return ND_ISA_AARCH64;
#endif
}

/* Tier names and the override parser. */

#if ND_ARCH_X86_64
#define ND_ISA_BASELINE ND_ISA_X86_64
#else
#define ND_ISA_BASELINE ND_ISA_AARCH64
#endif

const char *nd_isa_name(nd_isa_tier t) {
    switch (t) {
    case ND_ISA_X86_64:
        return "x86-64";
    case ND_ISA_X86_64_V2:
        return "x86-64-v2";
    case ND_ISA_X86_64_V3:
        return "x86-64-v3";
    case ND_ISA_X86_64_V4:
        return "x86-64-v4";
    case ND_ISA_AARCH64:
        return "aarch64";
    default:
        return "invalid";
    }
}

/* ASCII only: the C locale functions would depend on the process locale. */
static bool nd_ascii_is_space(char c) {
    return c == ' ' || (c >= '\t' && c <= '\r'); /* space, HT, LF, VT, FF, CR */
}

static char nd_ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

/*
 * Whether the `len` bytes at `s` spell `name` (lower case, NUL-terminated) when letters are
 * compared without regard to case. Reads at most `len` bytes of `s`; a NUL byte in `s` never
 * matches, because no name contains one.
 */
static bool nd_name_equals(const char *s, size_t len, const char *name) {
    size_t i = 0;

    for (i = 0; i < len; i++) {
        if (name[i] == '\0' || nd_ascii_lower(s[i]) != name[i]) {
            return false;
        }
    }
    return name[len] == '\0';
}

ND_NODISCARD bool nd_isa_parse(const char *s, size_t len, nd_isa_tier *out, bool *is_auto) {
    size_t begin = 0;
    size_t end = len;
    const char *text = NULL;
    size_t n = 0;

    ND_ASSERT(out != NULL);
    ND_ASSERT(is_auto != NULL);

    if (s == NULL && len != 0) {
        return false;
    }
    while (begin < end && nd_ascii_is_space(s[begin])) {
        begin++;
    }
    while (end > begin && nd_ascii_is_space(s[end - 1])) {
        end--;
    }

    if (begin == end) {
        *is_auto = true;
        *out = ND_ISA_BASELINE;
        return true;
    }
    text = s + begin;
    n = end - begin;

    if (nd_name_equals(text, n, "auto")) {
        *is_auto = true;
        *out = ND_ISA_BASELINE;
        return true;
    }
    if (nd_name_equals(text, n, "baseline")) {
        *is_auto = false;
        *out = ND_ISA_BASELINE;
        return true;
    }
#if ND_ARCH_X86_64
    if (nd_name_equals(text, n, "x86-64")) {
        *is_auto = false;
        *out = ND_ISA_X86_64;
        return true;
    }
    if (nd_name_equals(text, n, "x86-64-v2")) {
        *is_auto = false;
        *out = ND_ISA_X86_64_V2;
        return true;
    }
    if (nd_name_equals(text, n, "x86-64-v3")) {
        *is_auto = false;
        *out = ND_ISA_X86_64_V3;
        return true;
    }
    if (nd_name_equals(text, n, "x86-64-v4")) {
        *is_auto = false;
        *out = ND_ISA_X86_64_V4;
        return true;
    }
#else
    if (nd_name_equals(text, n, "aarch64")) {
        *is_auto = false;
        *out = ND_ISA_AARCH64;
        return true;
    }
#endif
    /* Anything else, including the name of the other architecture. */
    return false;
}

/* Resolution and the kernel table. */

/* 1 for an x86-64 tier, 2 for the AArch64 tier, 0 for a value that is no tier. */
static int nd_isa_family(nd_isa_tier t) {
    switch (t) {
    case ND_ISA_X86_64:
    case ND_ISA_X86_64_V2:
    case ND_ISA_X86_64_V3:
    case ND_ISA_X86_64_V4:
        return 1;
    case ND_ISA_AARCH64:
        return 2;
    default:
        return 0;
    }
}

nd_isa_tier nd_isa_resolve(bool is_auto, nd_isa_tier requested, nd_isa_tier best, bool *capped) {
    nd_isa_tier result = best;
    bool lowered = false;

    if (!is_auto) {
        int family = nd_isa_family(requested);

        /* Tiers of one architecture are ordered by value; a foreign or invalid one is lowered. */
        if (family != 0 && family == nd_isa_family(best) && (int)requested <= (int)best) {
            result = requested;
        } else {
            lowered = true;
        }
    }
    if (capped != NULL) {
        *capped = lowered;
    }
    return result;
}

bool nd_isa_compiled(nd_isa_tier t) {
    switch (t) {
#if ND_ARCH_X86_64
    case ND_ISA_X86_64:
        return true; /* the baseline of the architecture is always built */
    /* NOLINTNEXTLINE(bugprone-branch-clone): the cases test different build macros, which can all be 1. */
    case ND_ISA_X86_64_V2:
        return ND_HAVE_ISA_X86_64_V2 != 0;
    case ND_ISA_X86_64_V3:
        return ND_HAVE_ISA_X86_64_V3 != 0;
    case ND_ISA_X86_64_V4:
        return ND_HAVE_ISA_X86_64_V4 != 0;
#endif
#if ND_ARCH_AARCH64
    case ND_ISA_AARCH64:
        return true;
#endif
    default:
        return false;
    }
}

ND_NODISCARD bool nd_kernel_table_fill(nd_kernel_table *t, nd_isa_tier tier) {
    ND_ASSERT(t != NULL);
    memset(t, 0, sizeof *t);

    switch (tier) {
#if ND_ARCH_X86_64
    case ND_ISA_X86_64:
        t->add_f64 = nd_spike_add_f64_x86_64;
        break;
#if ND_HAVE_ISA_X86_64_V2
    case ND_ISA_X86_64_V2:
        t->add_f64 = nd_spike_add_f64_x86_64_v2;
        break;
#endif
#if ND_HAVE_ISA_X86_64_V3
    case ND_ISA_X86_64_V3:
        t->add_f64 = nd_spike_add_f64_x86_64_v3;
        break;
#endif
#if ND_HAVE_ISA_X86_64_V4
    case ND_ISA_X86_64_V4:
        t->add_f64 = nd_spike_add_f64_x86_64_v4;
        break;
#endif
#endif /* ND_ARCH_X86_64 */
#if ND_ARCH_AARCH64
    case ND_ISA_AARCH64:
        t->add_f64 = nd_spike_add_f64_aarch64;
        break;
#endif
    default:
        return false;
    }
    t->tier = tier;
    return true;
}
