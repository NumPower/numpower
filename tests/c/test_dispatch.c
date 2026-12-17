/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: utest.h unit-test framework (tests/c/third_party/utest); System V x86-64 psABI
 *             (micro-architecture levels); Intel SDM Vol. 2A (CPUID); GCC and Clang documentation
 *             of __builtin_cpu_supports; IEEE 754-2019 (addition, NaN propagation)
 */

/*
 * Checks of the dispatch layer (src/core/dispatch.c) and of the per-tier kernel translation units:
 *
 *   - the override parser: valid and invalid names, whitespace, case, embedded NUL bytes and
 *     buffers that are not NUL-terminated (each case runs on an exact-size heap copy, so a read
 *     past the length is an AddressSanitizer report);
 *   - tier resolution and capping, and the feature levels behind nd_isa_best, on synthetic
 *     feature sets;
 *   - detection on the machine running the test: v4 implies v3 implies v2, and agreement with the
 *     compiler's __builtin_cpu_supports where the compiler has it;
 *   - the kernel table;
 *   - every compiled tier that this CPU supports computes add_f64 bit for bit like the baseline
 *     tier (n = 0..67, input offsets 0..3, values with zeros, subnormals, infinities and NaNs).
 *     Tiers that are not compiled in, or that the CPU lacks, print a SKIP line and are skipped.
 *
 * NaN results are compared as a class only: x86 SIMD addition passes on the NaN payload of the
 * first operand, and a compiler may swap the operands of a commutative addition. The test counts
 * the NaN results whose payloads differ and prints the number.
 */

/* A test source may use the C allocator, so the raw-allocation ban is off here. */
#define ND_ALLOW_RAW_ALLOC 1

#include "../../src/core/nd_fp.h"
#include "../../src/core/dispatch.h"

#include <stdio.h>

#include "third_party/utest/utest.h"

/* The tier a "baseline" request means on this architecture. */
#if ND_ARCH_X86_64
#define ND_TEST_BASELINE ND_ISA_X86_64
#else
#define ND_TEST_BASELINE ND_ISA_AARCH64
#endif

/* ------------------------------------------------------------------------------------------ */
/* The override parser.                                                                       */
/* ------------------------------------------------------------------------------------------ */

#define ND_PARSE_BAD 0
#define ND_PARSE_AUTO 1
#define ND_PARSE_TIER 2

typedef struct nd_parse_case {
    const char *text; /* the bytes to parse; may contain NUL bytes */
    size_t len;       /* how many of them the parser is given */
    int expect;       /* ND_PARSE_BAD, ND_PARSE_AUTO or ND_PARSE_TIER */
    nd_isa_tier tier; /* the expected tier for ND_PARSE_TIER */
} nd_parse_case;

/* A string literal with its full length (a NUL inside it counts). */
#define ND_LIT(s) s, (sizeof(s) - 1)

#define ND_PARSE_SENTINEL ((nd_isa_tier)77)

/*
 * Run one case on an exact-size heap copy of its bytes, once with each initial value of the
 * is_auto flag. A failed parse must leave both outputs alone. Returns false on the first error.
 */
static bool nd_test_parse_case(const nd_parse_case *c) {
    char *copy = (char *)malloc(c->len != 0 ? c->len : 1);
    int round;
    bool ok = true;

    if (copy == NULL) {
        return false;
    }
    if (c->len != 0) {
        memcpy(copy, c->text, c->len);
    }

    for (round = 0; round < 2 && ok; round++) {
        bool initial = (round == 1);
        bool is_auto = initial;
        nd_isa_tier tier = ND_PARSE_SENTINEL;
        bool parsed = nd_isa_parse(copy, c->len, &tier, &is_auto);

        if (c->expect == ND_PARSE_BAD) {
            ok = !parsed && tier == ND_PARSE_SENTINEL && is_auto == initial;
        } else if (c->expect == ND_PARSE_AUTO) {
            ok = parsed && is_auto && tier == ND_TEST_BASELINE;
        } else {
            ok = parsed && !is_auto && tier == c->tier;
        }
    }
    if (!ok) {
        printf("parser case failed: text=\"%.*s\" len=%u expect=%d\n", (int)c->len, c->text,
               (unsigned)c->len, c->expect);
    }
    free(copy);
    return ok;
}

static bool nd_test_parse_all(const nd_parse_case *cases, size_t count) {
    size_t i;
    bool ok = true;

    for (i = 0; i < count; i++) {
        if (!nd_test_parse_case(&cases[i])) {
            ok = false;
        }
    }
    return ok;
}

UTEST(dispatch, parse_auto_and_baseline) {
    static const nd_parse_case cases[] = {
        {ND_LIT(""), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("auto"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("AUTO"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("Auto"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("aUtO"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("baseline"), ND_PARSE_TIER, ND_TEST_BASELINE},
        {ND_LIT("BASELINE"), ND_PARSE_TIER, ND_TEST_BASELINE},
        {ND_LIT("BaseLine"), ND_PARSE_TIER, ND_TEST_BASELINE},
    };

    ASSERT_TRUE(nd_test_parse_all(cases, sizeof cases / sizeof cases[0]));
}

UTEST(dispatch, parse_tier_names_of_this_architecture) {
#if ND_ARCH_X86_64
    static const nd_parse_case cases[] = {
        {ND_LIT("x86-64"), ND_PARSE_TIER, ND_ISA_X86_64},
        {ND_LIT("x86-64-v2"), ND_PARSE_TIER, ND_ISA_X86_64_V2},
        {ND_LIT("x86-64-v3"), ND_PARSE_TIER, ND_ISA_X86_64_V3},
        {ND_LIT("x86-64-v4"), ND_PARSE_TIER, ND_ISA_X86_64_V4},
        {ND_LIT("X86-64"), ND_PARSE_TIER, ND_ISA_X86_64},
        {ND_LIT("X86-64-V2"), ND_PARSE_TIER, ND_ISA_X86_64_V2},
        {ND_LIT("X86-64-V3"), ND_PARSE_TIER, ND_ISA_X86_64_V3},
        {ND_LIT("x86-64-V4"), ND_PARSE_TIER, ND_ISA_X86_64_V4},
        /* The name of the other architecture is invalid, whatever the case. */
        {ND_LIT("aarch64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("AArch64"), ND_PARSE_BAD, ND_TEST_BASELINE},
    };
#else
    static const nd_parse_case cases[] = {
        {ND_LIT("aarch64"), ND_PARSE_TIER, ND_ISA_AARCH64},
        {ND_LIT("AARCH64"), ND_PARSE_TIER, ND_ISA_AARCH64},
        {ND_LIT("AArch64"), ND_PARSE_TIER, ND_ISA_AARCH64},
        {ND_LIT("x86-64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v2"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v3"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v4"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("X86-64-V3"), ND_PARSE_BAD, ND_TEST_BASELINE},
    };
#endif

    ASSERT_TRUE(nd_test_parse_all(cases, sizeof cases / sizeof cases[0]));
}

UTEST(dispatch, parse_trims_ascii_whitespace) {
    static const nd_parse_case cases[] = {
        {ND_LIT(" auto"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("auto "), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("  \tauto\r\n"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("\v\fauto\f\v"), ND_PARSE_AUTO, ND_TEST_BASELINE},
        /* Only whitespace is the empty string: auto. */
        {ND_LIT(" "), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT(" \t\r\n\v\f "), ND_PARSE_AUTO, ND_TEST_BASELINE},
        {ND_LIT("\tBaseline\n"), ND_PARSE_TIER, ND_TEST_BASELINE},
#if ND_ARCH_X86_64
        {ND_LIT(" x86-64-v3 "), ND_PARSE_TIER, ND_ISA_X86_64_V3},
        {ND_LIT("\t\tX86-64-V4\r\n"), ND_PARSE_TIER, ND_ISA_X86_64_V4},
        {ND_LIT("\nx86-64\n"), ND_PARSE_TIER, ND_ISA_X86_64},
#else
        {ND_LIT(" aarch64 "), ND_PARSE_TIER, ND_ISA_AARCH64},
#endif
        /* Whitespace inside the name is not trimmed. */
        {ND_LIT("au to"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("base line"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("auto auto"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64 -v3"), ND_PARSE_BAD, ND_TEST_BASELINE},
        /* Characters that are not ASCII whitespace are not trimmed. */
        {ND_LIT("\x85" "auto"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("auto\xa0"), ND_PARSE_BAD, ND_TEST_BASELINE},
    };

    ASSERT_TRUE(nd_test_parse_all(cases, sizeof cases / sizeof cases[0]));
}

UTEST(dispatch, parse_rejects_invalid_names) {
    static const nd_parse_case cases[] = {
        {ND_LIT("x86_64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v1"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v5"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v23"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v3x"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64v3"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("amd64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("v3"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("avx2"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("avx512"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("native"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("default"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("arm64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("neon"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("aarch"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("aarch64v8"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("autox"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("xauto"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("aut"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("baselin"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("baseline2"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("1"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("-"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("\"auto\""), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("auto,x86-64"), ND_PARSE_BAD, ND_TEST_BASELINE},
        /* Bytes above 0x7F never fold onto a letter. */
        {ND_LIT("\xff"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("\xc3\x84uto"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("\xe1\xb4\x80uto"), ND_PARSE_BAD, ND_TEST_BASELINE},
    };

    ASSERT_TRUE(nd_test_parse_all(cases, sizeof cases / sizeof cases[0]));
}

UTEST(dispatch, parse_embedded_nul_is_invalid) {
    static const nd_parse_case cases[] = {
        {ND_LIT("\0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("\0\0\0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("auto\0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("\0auto"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("au\0to"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT(" auto\0 "), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("baseline\0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64-v3\0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("x86-64\0-v3"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("aarch64\0"), ND_PARSE_BAD, ND_TEST_BASELINE},
        {ND_LIT("auto\0garbage"), ND_PARSE_BAD, ND_TEST_BASELINE},
        /* The same bytes with a length that stops before the NUL are valid. */
        {"auto\0garbage", 4, ND_PARSE_AUTO, ND_TEST_BASELINE},
        {"baseline\0x", 8, ND_PARSE_TIER, ND_TEST_BASELINE},
        {" auto \0", 6, ND_PARSE_AUTO, ND_TEST_BASELINE},
    };

    ASSERT_TRUE(nd_test_parse_all(cases, sizeof cases / sizeof cases[0]));
}

UTEST(dispatch, parse_reads_only_len_bytes) {
    /* The string behind `len` would change the answer if the parser looked at it. */
    static const nd_parse_case cases[] = {
        {"autoXYZ", 4, ND_PARSE_AUTO, ND_TEST_BASELINE},
        {"auto  junk", 6, ND_PARSE_AUTO, ND_TEST_BASELINE},
        {"auto", 3, ND_PARSE_BAD, ND_TEST_BASELINE},
        {"auto", 0, ND_PARSE_AUTO, ND_TEST_BASELINE},
        {"autox", 4, ND_PARSE_AUTO, ND_TEST_BASELINE},
        {"baselinex", 8, ND_PARSE_TIER, ND_TEST_BASELINE},
        {"baseline", 7, ND_PARSE_BAD, ND_TEST_BASELINE},
        {"xauto", 4, ND_PARSE_BAD, ND_TEST_BASELINE},
        {"  autoXYZ", 6, ND_PARSE_AUTO, ND_TEST_BASELINE},
        {"  auto", 3, ND_PARSE_BAD, ND_TEST_BASELINE},
        {" auto", 2, ND_PARSE_BAD, ND_TEST_BASELINE},
#if ND_ARCH_X86_64
        {"x86-64-v3-extra", 9, ND_PARSE_TIER, ND_ISA_X86_64_V3},
        {"x86-64-v4", 8, ND_PARSE_BAD, ND_TEST_BASELINE},
        {"x86-64-v4", 6, ND_PARSE_TIER, ND_ISA_X86_64},
        {"x86-64-v2", 5, ND_PARSE_BAD, ND_TEST_BASELINE},
#else
        {"aarch64x", 7, ND_PARSE_TIER, ND_ISA_AARCH64},
        {"aarch64", 6, ND_PARSE_BAD, ND_TEST_BASELINE},
#endif
    };

    ASSERT_TRUE(nd_test_parse_all(cases, sizeof cases / sizeof cases[0]));
}

UTEST(dispatch, parse_null_pointer_and_long_input) {
    nd_isa_tier tier = ND_PARSE_SENTINEL;
    bool is_auto = false;
    char *big;
    const size_t pad = 4096;
    size_t total = pad + 4 + pad;

    /* A NULL pointer is an empty string when the length is 0, and invalid otherwise. */
    ASSERT_TRUE(nd_isa_parse(NULL, 0, &tier, &is_auto));
    ASSERT_TRUE(is_auto);
    ASSERT_TRUE(tier == ND_TEST_BASELINE);

    tier = ND_PARSE_SENTINEL;
    is_auto = false;
    ASSERT_FALSE(nd_isa_parse(NULL, 1, &tier, &is_auto));
    ASSERT_FALSE(is_auto);
    ASSERT_TRUE(tier == ND_PARSE_SENTINEL);

    /* Long runs of whitespace around a name, and a long text that matches nothing. */
    big = (char *)malloc(total);
    ASSERT_TRUE(big != NULL);
    memset(big, ' ', total);
    memcpy(big + pad, "auto", 4);
    is_auto = false;
    ASSERT_TRUE(nd_isa_parse(big, total, &tier, &is_auto));
    ASSERT_TRUE(is_auto);

    memset(big, 'a', total);
    tier = ND_PARSE_SENTINEL;
    is_auto = false;
    ASSERT_FALSE(nd_isa_parse(big, total, &tier, &is_auto));
    ASSERT_FALSE(is_auto);
    ASSERT_TRUE(tier == ND_PARSE_SENTINEL);

    memset(big, ' ', total);
    is_auto = false;
    ASSERT_TRUE(nd_isa_parse(big, total, &tier, &is_auto));
    ASSERT_TRUE(is_auto);
    free(big);
}

/* ------------------------------------------------------------------------------------------ */
/* Names, compiled tiers, resolution.                                                         */
/* ------------------------------------------------------------------------------------------ */

UTEST(dispatch, tier_names_round_trip) {
#if ND_ARCH_X86_64
    static const nd_isa_tier tiers[] = {ND_ISA_X86_64, ND_ISA_X86_64_V2, ND_ISA_X86_64_V3,
                                        ND_ISA_X86_64_V4};
#else
    static const nd_isa_tier tiers[] = {ND_ISA_AARCH64};
#endif
    size_t i;
    size_t j;

    ASSERT_TRUE(strcmp(nd_isa_name(ND_ISA_X86_64), "x86-64") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name(ND_ISA_X86_64_V2), "x86-64-v2") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name(ND_ISA_X86_64_V3), "x86-64-v3") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name(ND_ISA_X86_64_V4), "x86-64-v4") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name(ND_ISA_AARCH64), "aarch64") == 0);

    /* Neither zero (a zeroed variable) nor a gap value is a tier. */
    ASSERT_TRUE(strcmp(nd_isa_name((nd_isa_tier)0), "invalid") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name((nd_isa_tier)5), "invalid") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name((nd_isa_tier)15), "invalid") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name((nd_isa_tier)17), "invalid") == 0);
    ASSERT_TRUE(strcmp(nd_isa_name((nd_isa_tier)-1), "invalid") == 0);

    for (i = 0; i < sizeof tiers / sizeof tiers[0]; i++) {
        const char *name = nd_isa_name(tiers[i]);
        nd_isa_tier parsed = ND_PARSE_SENTINEL;
        bool is_auto = true;

        ASSERT_TRUE(nd_isa_parse(name, strlen(name), &parsed, &is_auto));
        ASSERT_FALSE(is_auto);
        ASSERT_TRUE(parsed == tiers[i]);
        for (j = 0; j < i; j++) {
            ASSERT_TRUE(strcmp(name, nd_isa_name(tiers[j])) != 0);
        }
    }
}

UTEST(dispatch, compiled_tiers_match_the_build) {
    /* The baseline of the architecture is always compiled; the other architecture never is. */
    ASSERT_TRUE(nd_isa_compiled(ND_TEST_BASELINE));
#if ND_ARCH_X86_64
    ASSERT_TRUE(nd_isa_compiled(ND_ISA_X86_64));
    ASSERT_TRUE(nd_isa_compiled(ND_ISA_X86_64_V2) == (ND_HAVE_ISA_X86_64_V2 != 0));
    ASSERT_TRUE(nd_isa_compiled(ND_ISA_X86_64_V3) == (ND_HAVE_ISA_X86_64_V3 != 0));
    ASSERT_TRUE(nd_isa_compiled(ND_ISA_X86_64_V4) == (ND_HAVE_ISA_X86_64_V4 != 0));
    ASSERT_FALSE(nd_isa_compiled(ND_ISA_AARCH64));
#else
    ASSERT_TRUE(nd_isa_compiled(ND_ISA_AARCH64));
    ASSERT_TRUE(ND_HAVE_ISA_AARCH64 != 0);
    ASSERT_FALSE(nd_isa_compiled(ND_ISA_X86_64));
    ASSERT_FALSE(nd_isa_compiled(ND_ISA_X86_64_V2));
    ASSERT_FALSE(nd_isa_compiled(ND_ISA_X86_64_V3));
    ASSERT_FALSE(nd_isa_compiled(ND_ISA_X86_64_V4));
#endif
    ASSERT_FALSE(nd_isa_compiled((nd_isa_tier)0));
    ASSERT_FALSE(nd_isa_compiled((nd_isa_tier)5));
    ASSERT_FALSE(nd_isa_compiled((nd_isa_tier)99));

    printf("compiled tiers:");
#if ND_ARCH_X86_64
    printf(" x86-64");
    if (nd_isa_compiled(ND_ISA_X86_64_V2)) {
        printf(" x86-64-v2");
    }
    if (nd_isa_compiled(ND_ISA_X86_64_V3)) {
        printf(" x86-64-v3");
    }
    if (nd_isa_compiled(ND_ISA_X86_64_V4)) {
        printf(" x86-64-v4");
    }
#else
    printf(" aarch64");
#endif
    printf("\n");
    (void)fflush(stdout);
}

UTEST(dispatch, resolve_caps_the_request_at_the_best_tier) {
#if ND_ARCH_X86_64
    static const nd_isa_tier tiers[] = {ND_ISA_X86_64, ND_ISA_X86_64_V2, ND_ISA_X86_64_V3,
                                        ND_ISA_X86_64_V4};
#else
    static const nd_isa_tier tiers[] = {ND_ISA_AARCH64};
#endif
    const size_t count = sizeof tiers / sizeof tiers[0];
    size_t best;
    size_t req;
    bool capped;

    for (best = 0; best < count; best++) {
        /* auto: the best tier, never "capped", whatever the request holds. */
        for (req = 0; req < count; req++) {
            capped = true;
            ASSERT_TRUE(nd_isa_resolve(true, tiers[req], tiers[best], &capped) == tiers[best]);
            ASSERT_FALSE(capped);
        }

        for (req = 0; req < count; req++) {
            nd_isa_tier got;

            capped = (req > best);
            got = nd_isa_resolve(false, tiers[req], tiers[best], &capped);
            if (req <= best) {
                ASSERT_TRUE(got == tiers[req]);
                ASSERT_FALSE(capped);
            } else {
                ASSERT_TRUE(got == tiers[best]);
                ASSERT_TRUE(capped);
            }
        }

        /* The result is the same when the caller does not ask for the capped flag. */
        ASSERT_TRUE(nd_isa_resolve(false, tiers[count - 1], tiers[best], NULL) == tiers[best]);
        ASSERT_TRUE(nd_isa_resolve(true, tiers[0], tiers[best], NULL) == tiers[best]);

        /* A value that is no tier is lowered to the best one. */
        capped = false;
        ASSERT_TRUE(nd_isa_resolve(false, (nd_isa_tier)0, tiers[best], &capped) == tiers[best]);
        ASSERT_TRUE(capped);
        capped = false;
        ASSERT_TRUE(nd_isa_resolve(false, (nd_isa_tier)99, tiers[best], &capped) == tiers[best]);
        ASSERT_TRUE(capped);
    }

    /* A tier of the other architecture is lowered too. */
#if ND_ARCH_X86_64
    capped = false;
    ASSERT_TRUE(nd_isa_resolve(false, ND_ISA_AARCH64, ND_ISA_X86_64_V3, &capped) ==
                ND_ISA_X86_64_V3);
    ASSERT_TRUE(capped);
#else
    capped = false;
    ASSERT_TRUE(nd_isa_resolve(false, ND_ISA_X86_64_V3, ND_ISA_AARCH64, &capped) ==
                ND_ISA_AARCH64);
    ASSERT_TRUE(capped);
#endif
}

#if ND_ARCH_X86_64

/* The tier that the feature bits of one psABI level, minus one bit, must give. */
static nd_isa_tier nd_test_tier_without_bit(uint64_t bit) {
    if ((ND_CPU_LEVEL_V2 & bit) != 0) {
        return ND_ISA_X86_64;
    }
    if ((ND_CPU_LEVEL_V3 & bit) != 0) {
        return ND_ISA_X86_64_V2;
    }
    return ND_ISA_X86_64_V3;
}

UTEST(dispatch, best_tier_follows_the_feature_levels) {
    nd_cpu_features f;
    unsigned shift;

    f.bits = 0;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64);

    f.bits = ND_CPU_LEVEL_V2;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V2);
    f.bits = ND_CPU_LEVEL_V3;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V3);
    f.bits = ND_CPU_LEVEL_V4;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V4);

    /* Bits that no level needs change nothing, nor do the AArch64 ones. */
    f.bits = ~UINT64_C(0);
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V4);
    f.bits = ND_CPU_LEVEL_V3 | ND_CPU_OSXSAVE | ND_CPU_NEON | ND_CPU_A64_SVE;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V3);

    /* Every single missing bit lowers the answer to the highest level that is still complete. */
    for (shift = 0; shift < 64; shift++) {
        uint64_t bit = UINT64_C(1) << shift;

        if ((ND_CPU_LEVEL_V2 & bit) != 0) {
            f.bits = ND_CPU_LEVEL_V2 & ~bit;
            ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64);
        }
        if ((ND_CPU_LEVEL_V3 & bit) != 0) {
            f.bits = ND_CPU_LEVEL_V3 & ~bit;
            ASSERT_TRUE(nd_isa_best(f) == nd_test_tier_without_bit(bit));
        }
        if ((ND_CPU_LEVEL_V4 & bit) != 0) {
            f.bits = ND_CPU_LEVEL_V4 & ~bit;
            ASSERT_TRUE(nd_isa_best(f) == nd_test_tier_without_bit(bit));
        }
    }

    /* AVX-512 without the OS state for it, and without AVX2: never v4. */
    f.bits = ND_CPU_LEVEL_V4 & ~ND_CPU_OS_ZMM;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V3);
    f.bits = ND_CPU_LEVEL_V4 & ~ND_CPU_OS_YMM;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V2);
    f.bits = ND_CPU_LEVEL_V4 & ~ND_CPU_AVX2;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_X86_64_V2);
}

#else /* AArch64 */

UTEST(dispatch, best_tier_is_always_aarch64) {
    nd_cpu_features f;

    /* Advanced SIMD is architectural: no feature set takes the tier away. */
    f.bits = 0;
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_AARCH64);
    f.bits = ~UINT64_C(0);
    ASSERT_TRUE(nd_isa_best(f) == ND_ISA_AARCH64);
}

#endif /* ND_ARCH_X86_64 */

/* ------------------------------------------------------------------------------------------ */
/* Detection on this machine.                                                                 */
/* ------------------------------------------------------------------------------------------ */

UTEST(dispatch, detect_is_stable_and_consistent) {
    nd_cpu_features f = nd_cpu_detect();
    nd_cpu_features again = nd_cpu_detect();
    nd_isa_tier best = nd_isa_best(f);

    ASSERT_TRUE(f.bits == again.bits);
    ASSERT_TRUE(nd_isa_compiled(ND_TEST_BASELINE));

#if ND_ARCH_X86_64
    {
        bool v2 = (f.bits & ND_CPU_LEVEL_V2) == ND_CPU_LEVEL_V2;
        bool v3 = (f.bits & ND_CPU_LEVEL_V3) == ND_CPU_LEVEL_V3;
        bool v4 = (f.bits & ND_CPU_LEVEL_V4) == ND_CPU_LEVEL_V4;

        /* Each level contains the one below it. */
        ASSERT_TRUE(!v4 || v3);
        ASSERT_TRUE(!v3 || v2);

        /* The operating-system state implies the bits it is read from. */
        ASSERT_TRUE((f.bits & ND_CPU_OS_ZMM) == 0 || (f.bits & ND_CPU_OS_YMM) != 0);
        ASSERT_TRUE((f.bits & ND_CPU_OS_YMM) == 0 || (f.bits & ND_CPU_OSXSAVE) != 0);

        /* Every x86-64 processor has SSE2, and 64-bit mode implies no AArch64 bits. */
        ASSERT_TRUE((f.bits & (ND_CPU_NEON | ND_CPU_A64_SVE)) == 0);

        ASSERT_TRUE(best == (v4 ? ND_ISA_X86_64_V4
                                : v3 ? ND_ISA_X86_64_V3 : v2 ? ND_ISA_X86_64_V2 : ND_ISA_X86_64));

        printf("detected: best tier %s, features 0x%016llx (v2 %s, v3 %s, v4 %s)\n",
               nd_isa_name(best), (unsigned long long)f.bits, v2 ? "yes" : "no", v3 ? "yes" : "no",
               v4 ? "yes" : "no");
    }
#else
    ASSERT_TRUE(best == ND_ISA_AARCH64);
    ASSERT_TRUE((f.bits & ND_CPU_NEON) != 0);
    printf("detected: best tier %s, features 0x%016llx\n", nd_isa_name(best),
           (unsigned long long)f.bits);
#endif
    (void)fflush(stdout);
}

/*
 * The compiler's own CPU query: GCC 12 and newer, Clang 16 and newer. Not clang-cl (it has no
 * runtime support library for it) and not Apple clang (its version numbers differ).
 */
#if ND_ARCH_X86_64 && ((ND_CC_GCC && __GNUC__ >= 12) ||                                            \
                       (ND_CC_CLANG && !ND_CC_CLANG_CL && !ND_CC_APPLE_CLANG && __clang_major__ >= 16))
#define ND_TEST_HAVE_BUILTIN_CPU 1
#else
#define ND_TEST_HAVE_BUILTIN_CPU 0
#endif

UTEST(dispatch, detect_agrees_with_builtin_cpu_supports) {
#if ND_TEST_HAVE_BUILTIN_CPU
    nd_cpu_features f = nd_cpu_detect();
    bool mine2 = (f.bits & ND_CPU_LEVEL_V2) == ND_CPU_LEVEL_V2;
    bool mine3 = (f.bits & ND_CPU_LEVEL_V3) == ND_CPU_LEVEL_V3;
    bool mine4 = (f.bits & ND_CPU_LEVEL_V4) == ND_CPU_LEVEL_V4;
    bool ref2;
    bool ref3;
    bool ref4;

    __builtin_cpu_init();
    ref2 = __builtin_cpu_supports("x86-64-v2") != 0;
    ref3 = __builtin_cpu_supports("x86-64-v3") != 0;
    ref4 = __builtin_cpu_supports("x86-64-v4") != 0;
    printf("builtin cross-check: v2 %d/%d, v3 %d/%d, v4 %d/%d (detection/builtin)\n", (int)mine2,
           (int)ref2, (int)mine3, (int)ref3, (int)mine4, (int)ref4);
    (void)fflush(stdout);
    ASSERT_TRUE(mine2 == ref2);
    ASSERT_TRUE(mine3 == ref3);
    ASSERT_TRUE(mine4 == ref4);
#else
    printf("SKIP builtin cross-check: this compiler has no __builtin_cpu_supports(\"x86-64-v3\")\n");
    (void)fflush(stdout);
    UTEST_SKIP("no __builtin_cpu_supports for the x86-64 levels with this compiler");
#endif
}

/* ------------------------------------------------------------------------------------------ */
/* The kernel table.                                                                          */
/* ------------------------------------------------------------------------------------------ */

UTEST(dispatch, kernel_table_fill) {
    static const nd_isa_tier probes[] = {ND_ISA_X86_64,    ND_ISA_X86_64_V2, ND_ISA_X86_64_V3,
                                         ND_ISA_X86_64_V4, ND_ISA_AARCH64,   (nd_isa_tier)0,
                                         (nd_isa_tier)5,   (nd_isa_tier)15,  (nd_isa_tier)99};
    size_t i;

    for (i = 0; i < sizeof probes / sizeof probes[0]; i++) {
        nd_kernel_table t;
        bool filled;

        /* Poison the table: a failed fill has to leave a zeroed (invalid) one behind. */
        memset(&t, 0xAB, sizeof t);
        filled = nd_kernel_table_fill(&t, probes[i]);

        /* The fill agrees with the build, and it never looks at the CPU. */
        ASSERT_TRUE(filled == nd_isa_compiled(probes[i]));
        if (filled) {
            ASSERT_TRUE(t.tier == probes[i]);
            ASSERT_TRUE(t.add_f64 != NULL);
        } else {
            ASSERT_TRUE((int)t.tier == 0);
            ASSERT_TRUE(t.add_f64 == NULL);
        }
    }

    /* The caller's fallback: from the top tier downwards, one fills (the baseline always does). */
    {
#if ND_ARCH_X86_64
        static const nd_isa_tier order[] = {ND_ISA_X86_64_V4, ND_ISA_X86_64_V3, ND_ISA_X86_64_V2,
                                            ND_ISA_X86_64};
#else
        static const nd_isa_tier order[] = {ND_ISA_AARCH64};
#endif
        nd_kernel_table t;
        bool done = false;

        memset(&t, 0, sizeof t);
        for (i = 0; i < sizeof order / sizeof order[0] && !done; i++) {
            done = nd_kernel_table_fill(&t, order[i]);
        }
        ASSERT_TRUE(done);
        ASSERT_TRUE(t.add_f64 != NULL);
    }
}

/* ------------------------------------------------------------------------------------------ */
/* add_f64 on every tier.                                                                     */
/* ------------------------------------------------------------------------------------------ */

#define ND_TEST_MAX_N 67
#define ND_TEST_MAX_OFFSET 3
#define ND_TEST_TAIL 4 /* canary elements behind the output */

static uint64_t nd_test_bits(double d) {
    uint64_t u;

    memcpy(&u, &d, sizeof u);
    return u;
}

static double nd_test_from_bits(uint64_t u) {
    double d;

    memcpy(&d, &u, sizeof d);
    return d;
}

static bool nd_test_bits_are_nan(uint64_t u) {
    return (u & UINT64_C(0x7FF0000000000000)) == UINT64_C(0x7FF0000000000000) &&
           (u & UINT64_C(0x000FFFFFFFFFFFFF)) != 0;
}

/* SplitMix64: a small deterministic generator, so every run sees the same values. */
static uint64_t nd_test_rng(uint64_t *state) {
    uint64_t z;

    *state += UINT64_C(0x9E3779B97F4A7C15);
    z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/* Half the values are special: zeros, subnormals, the extremes, infinities and NaNs of every kind. */
static double nd_test_value(uint64_t *rng) {
    static const uint64_t specials[] = {
        UINT64_C(0x0000000000000000), /* +0 */
        UINT64_C(0x8000000000000000), /* -0 */
        UINT64_C(0x0000000000000001), /* smallest subnormal */
        UINT64_C(0x8000000000000001),
        UINT64_C(0x000FFFFFFFFFFFFF), /* largest subnormal */
        UINT64_C(0x800FFFFFFFFFFFFF),
        UINT64_C(0x0010000000000000), /* smallest normal */
        UINT64_C(0x7FEFFFFFFFFFFFFF), /* largest finite */
        UINT64_C(0xFFEFFFFFFFFFFFFF),
        UINT64_C(0x7FF0000000000000), /* +inf */
        UINT64_C(0xFFF0000000000000), /* -inf */
        UINT64_C(0x7FF8000000000000), /* quiet NaNs, with and without payload and sign */
        UINT64_C(0xFFF8000000000000),
        UINT64_C(0x7FF8000000000001),
        UINT64_C(0x7FF800000000ABCD),
        UINT64_C(0xFFF8000000001234),
        UINT64_C(0x7FF0000000000001), /* signalling NaNs */
        UINT64_C(0x7FF4000000000000),
        UINT64_C(0xFFF0000000000001),
        UINT64_C(0x3FF0000000000000), /* 1 */
        UINT64_C(0xBFF0000000000000), /* -1 */
        UINT64_C(0x3FE0000000000000), /* 0.5 */
        UINT64_C(0x3CA0000000000000), /* 2^-53: a rounding tie against 1 */
        UINT64_C(0x4340000000000000), /* 2^53 */
    };
    uint64_t r = nd_test_rng(rng);
    uint64_t r2 = nd_test_rng(rng);
    unsigned kind = (unsigned)(r & 7u);

    if (kind <= 2) {
        return nd_test_from_bits(specials[(r2 >> 8) % (sizeof specials / sizeof specials[0])]);
    }
    if (kind == 3) {
        return nd_test_from_bits(r2); /* any bit pattern */
    }
    /* A finite value with a moderate exponent: sums round, cancel and sometimes overflow. */
    return nd_test_from_bits((((r >> 8) & 1u) << 63) |
                             ((UINT64_C(983) + ((r >> 16) % 81u)) << 52) |
                             (r2 & UINT64_C(0x000FFFFFFFFFFFFF)));
}

static double *nd_test_alloc_doubles(size_t count) {
    return (double *)malloc((count != 0 ? count : 1) * sizeof(double));
}

static void nd_test_scalar_add(int64_t n, const double *ND_RESTRICT a, const double *ND_RESTRICT b,
                               double *ND_RESTRICT out) {
    int64_t i;

    for (i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

typedef struct nd_test_run {
    uint64_t calls;
    uint64_t elements;
    uint64_t nan_results;
    uint64_t nan_payload_differences;
} nd_test_run;

/* One case: inputs at the given element offsets, results compared to the reference function. */
static bool nd_test_one_case(nd_add_f64_fn reference, nd_add_f64_fn candidate, size_t n,
                             size_t a_off, size_t b_off, bool alias, uint64_t *rng,
                             nd_test_run *run) {
    const size_t out_off = (n + a_off + b_off) % (ND_TEST_MAX_OFFSET + 1);
    const size_t out_count = out_off + n + ND_TEST_TAIL;
    /* The inputs end exactly at the end of their allocation, so a read past n is caught. */
    double *a_buf = nd_test_alloc_doubles(a_off + n);
    double *b_buf = alias ? NULL : nd_test_alloc_doubles(b_off + n);
    double *ref_buf = nd_test_alloc_doubles(out_count);
    double *out_buf = nd_test_alloc_doubles(out_count);
    const uint64_t canary = UINT64_C(0x5A5A5A5A5A5A5A5A);
    bool ok = false;
    size_t i;

    if (a_buf == NULL || (!alias && b_buf == NULL) || ref_buf == NULL || out_buf == NULL) {
        printf("out of memory in the kernel test\n");
        goto done;
    }

    {
        const double *a = a_buf + a_off;
        double *b = alias ? a_buf + a_off : b_buf + b_off;
        double *ref = ref_buf + out_off;
        double *out = out_buf + out_off;

        for (i = 0; i < a_off + n; i++) {
            a_buf[i] = nd_test_value(rng);
        }
        if (!alias) {
            for (i = 0; i < b_off + n; i++) {
                b_buf[i] = nd_test_value(rng);
            }
            /* Exact cancellation (x + -x) now and then. */
            for (i = 0; i < n; i++) {
                if ((nd_test_rng(rng) & 7u) == 0) {
                    b[i] = -a[i];
                }
            }
        }
        for (i = 0; i < out_count; i++) {
            ref_buf[i] = nd_test_from_bits(canary);
            out_buf[i] = nd_test_from_bits(canary);
        }

        reference((int64_t)n, a, b, ref);
        candidate((int64_t)n, a, b, out);

        /* Nothing outside [out_off, out_off + n) may have been written. */
        for (i = 0; i < out_count; i++) {
            if (i >= out_off && i < out_off + n) {
                continue;
            }
            if (nd_test_bits(ref_buf[i]) != canary || nd_test_bits(out_buf[i]) != canary) {
                printf("kernel wrote outside its output: n=%u a_off=%u b_off=%u out_off=%u index=%u\n",
                       (unsigned)n, (unsigned)a_off, (unsigned)b_off, (unsigned)out_off,
                       (unsigned)i);
                goto done;
            }
        }

        for (i = 0; i < n; i++) {
            uint64_t want = nd_test_bits(ref[i]);
            uint64_t got = nd_test_bits(out[i]);

            if (nd_test_bits_are_nan(want) && nd_test_bits_are_nan(got)) {
                run->nan_results++;
                if (want != got) {
                    run->nan_payload_differences++;
                }
            } else if (want != got) {
                printf("result differs: n=%u a_off=%u b_off=%u alias=%d i=%u a=%016llx b=%016llx "
                       "want=%016llx got=%016llx\n",
                       (unsigned)n, (unsigned)a_off, (unsigned)b_off, (int)alias, (unsigned)i,
                       (unsigned long long)nd_test_bits(a[i]),
                       (unsigned long long)nd_test_bits(b[i]), (unsigned long long)want,
                       (unsigned long long)got);
                goto done;
            }
        }
        run->calls++;
        run->elements += n;
    }
    ok = true;

done:
    free(a_buf);
    free(b_buf);
    free(ref_buf);
    free(out_buf);
    return ok;
}

/* n = 0..67 with all input offsets 0..3 (and a == b), against a reference implementation. */
static bool nd_test_compare(nd_add_f64_fn reference, nd_add_f64_fn candidate, nd_test_run *run) {
    uint64_t rng = UINT64_C(0x4E554D504F574552); /* fixed seed */
    size_t n;
    size_t a_off;
    size_t b_off;

    memset(run, 0, sizeof *run);
    for (n = 0; n <= ND_TEST_MAX_N; n++) {
        for (a_off = 0; a_off <= ND_TEST_MAX_OFFSET; a_off++) {
            for (b_off = 0; b_off <= ND_TEST_MAX_OFFSET; b_off++) {
                if (!nd_test_one_case(reference, candidate, n, a_off, b_off, false, &rng, run)) {
                    return false;
                }
            }
            if (!nd_test_one_case(reference, candidate, n, a_off, a_off, true, &rng, run)) {
                return false;
            }
        }
    }
    return true;
}

/* Whether this CPU and operating system can run the tier. */
static bool nd_test_cpu_allows(nd_isa_tier tier) {
    bool capped = false;
    nd_isa_tier got = nd_isa_resolve(false, tier, nd_isa_best(nd_cpu_detect()), &capped);

    return !capped && got == tier;
}

/* The tier against the baseline tier. Returns false with a message on any difference. */
static bool nd_test_tier_against_baseline(nd_isa_tier tier, nd_test_run *run) {
    nd_kernel_table baseline;
    nd_kernel_table table;

    if (!nd_kernel_table_fill(&baseline, ND_TEST_BASELINE) ||
        !nd_kernel_table_fill(&table, tier)) {
        printf("cannot fill the kernel table of %s\n", nd_isa_name(tier));
        return false;
    }
    return nd_test_compare(baseline.add_f64, table.add_f64, run);
}

/*
 * One test per tier. A tier that is not compiled in, or that this CPU cannot run, is skipped with
 * a line starting with SKIP; a tier that is checked prints a line starting with PASS.
 */
#define ND_TEST_TIER(NAME, TIER)                                                                   \
    UTEST(dispatch, NAME) {                                                                        \
        nd_test_run run;                                                                           \
                                                                                                   \
        if (!nd_isa_compiled(TIER)) {                                                              \
            printf("SKIP %s: not compiled into this build\n", nd_isa_name(TIER));                  \
            (void)fflush(stdout);                                                                  \
            UTEST_SKIP("tier not compiled in");                                                    \
        }                                                                                          \
        if (!nd_test_cpu_allows(TIER)) {                                                           \
            printf("SKIP %s: this CPU or operating system cannot run it\n", nd_isa_name(TIER));    \
            (void)fflush(stdout);                                                                  \
            UTEST_SKIP("tier not supported by this CPU");                                          \
        }                                                                                          \
        ASSERT_TRUE(nd_test_tier_against_baseline((TIER), &run));                                  \
        printf("PASS %s: add_f64 bit-identical to %s (n = 0..%d, input offsets 0..%d, %llu calls, " \
               "%llu elements; NaN results %llu, with a different payload %llu)\n",                \
               nd_isa_name(TIER), nd_isa_name(ND_TEST_BASELINE), ND_TEST_MAX_N,                    \
               ND_TEST_MAX_OFFSET, (unsigned long long)run.calls,                                  \
               (unsigned long long)run.elements, (unsigned long long)run.nan_results,              \
               (unsigned long long)run.nan_payload_differences);                                   \
        (void)fflush(stdout);                                                                      \
    }

ND_TEST_TIER(kernel_x86_64_v2_matches_baseline, ND_ISA_X86_64_V2)
ND_TEST_TIER(kernel_x86_64_v3_matches_baseline, ND_ISA_X86_64_V3)
ND_TEST_TIER(kernel_x86_64_v4_matches_baseline, ND_ISA_X86_64_V4)
ND_TEST_TIER(kernel_aarch64_matches_baseline, ND_ISA_AARCH64)

/* The baseline tier is a plain addition: it must agree with the one the compiler makes here. */
UTEST(dispatch, kernel_baseline_matches_plain_addition) {
    nd_kernel_table baseline;
    nd_test_run run;

    ASSERT_TRUE(nd_kernel_table_fill(&baseline, ND_TEST_BASELINE));
    ASSERT_TRUE(nd_test_compare(nd_test_scalar_add, baseline.add_f64, &run));
    printf("PASS %s: add_f64 equals a plain C addition (%llu calls, %llu elements; NaN results "
           "%llu, with a different payload %llu)\n",
           nd_isa_name(ND_TEST_BASELINE), (unsigned long long)run.calls,
           (unsigned long long)run.elements, (unsigned long long)run.nan_results,
           (unsigned long long)run.nan_payload_differences);
    (void)fflush(stdout);
}

/* A zero or negative length writes nothing. */
UTEST(dispatch, kernel_zero_length_touches_nothing) {
    static const nd_isa_tier tiers[] = {ND_ISA_X86_64, ND_ISA_X86_64_V2, ND_ISA_X86_64_V3,
                                        ND_ISA_X86_64_V4, ND_ISA_AARCH64};
    size_t i;

    for (i = 0; i < sizeof tiers / sizeof tiers[0]; i++) {
        nd_kernel_table t;
        double a = 2.5;
        double b = 4.0;
        double out = 1.5;

        if (!nd_isa_compiled(tiers[i]) || !nd_test_cpu_allows(tiers[i])) {
            continue;
        }
        ASSERT_TRUE(nd_kernel_table_fill(&t, tiers[i]));
        t.add_f64(0, &a, &b, &out);
        t.add_f64(-5, &a, &b, &out);
        ASSERT_TRUE(nd_test_bits(out) == nd_test_bits(1.5));
        t.add_f64(1, &a, &b, &out);
        ASSERT_TRUE(nd_test_bits(out) == nd_test_bits(6.5));
    }
}
