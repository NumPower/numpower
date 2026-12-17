/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fuzzing
 * References: LLVM libFuzzer documentation (LLVMFuzzerTestOneInput); System V x86-64 psABI
 *             (micro-architecture levels); ISO/IEC 9899:2011 (N1570) 7.22.4.1 (abort)
 */

/*
 * Fuzz target for the ISA override parser (docs/spec/build.md#fuzzing).
 *
 * nd_isa_parse reads untrusted text that is NOT NUL-terminated (an environment variable or an INI
 * value), so the input is taken apart like this:
 *
 *   byte 0   selects a synthetic CPU feature set (see nd_fuzz_features); it also doubles as a
 *            requested tier value, which is usually no tier at all, to exercise the capping;
 *   rest     goes to nd_isa_parse as (const char *, length), with nothing after it: the replay
 *            driver and libFuzzer both hand over exact-size buffers, so a read past the length is
 *            an AddressSanitizer report.
 *
 * Every violated expectation calls abort():
 *   - a failed parse writes neither output;
 *   - a successful parse gives the baseline tier for "auto", and a valid tier of the running
 *     architecture otherwise;
 *   - nd_isa_parse(nd_isa_name(t), ...) gives t back, never "auto";
 *   - nd_isa_resolve never exceeds the best tier of the synthetic feature set, and it lowers
 *     (and says so) exactly when the request is not a tier of this architecture or is above it.
 */

/* Standard headers first: nd_common.h makes the allocator names unusable. */
#include <stdio.h>

#include "../../src/core/dispatch.h"
#include "fdp.h"

/* What a tier of the architecture being compiled looks like. */
#if ND_ARCH_X86_64
#define ND_FUZZ_BASELINE ND_ISA_X86_64
#else
#define ND_FUZZ_BASELINE ND_ISA_AARCH64
#endif

/* A value that is no tier, written into the outputs before a parse to see whether it is touched. */
#define ND_FUZZ_SENTINEL ((nd_isa_tier)0x5a)

static ND_NORETURN void nd_fuzz_fail(const char *expr, int line) {
    (void)fprintf(stderr, "fuzz_isa_parse: violated at line %d: %s\n", line, expr);
    abort();
}

#define ND_FUZZ_CHECK(cond) ((cond) ? (void)0 : nd_fuzz_fail(#cond, __LINE__))

/* The prototype comes from the fuzzing engine's header; there is none to include here. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

/* A value of nd_isa_tier that has a name. */
static bool nd_fuzz_is_tier(nd_isa_tier t) {
    return strcmp(nd_isa_name(t), "invalid") != 0;
}

/* A tier of the architecture being compiled (the parser rejects the names of the other one). */
static bool nd_fuzz_is_native_tier(nd_isa_tier t) {
#if ND_ARCH_X86_64
    return t >= ND_ISA_X86_64 && t <= ND_ISA_X86_64_V4;
#else
    return t == ND_ISA_AARCH64;
#endif
}

/*
 * The synthetic feature set. Bits 0 to 2 add the features of one x86-64 level each (the V3 and V4
 * groups are the part their level adds to the one below, so a higher level can be present without
 * the lower one, which has to give the baseline). Bits 4 to 6 each remove one feature, which makes
 * a level incomplete. Bit 3 adds AArch64 features, bit 7 adds operating-system state bits.
 */
static nd_cpu_features nd_fuzz_features(uint8_t sel) {
    nd_cpu_features f;

    f.bits = 0;
    if ((sel & 0x01u) != 0) {
        f.bits |= ND_CPU_LEVEL_V2;
    }
    if ((sel & 0x02u) != 0) {
        f.bits |= ND_CPU_LEVEL_V3 & ~ND_CPU_LEVEL_V2;
    }
    if ((sel & 0x04u) != 0) {
        f.bits |= ND_CPU_LEVEL_V4 & ~ND_CPU_LEVEL_V3;
    }
    if ((sel & 0x08u) != 0) {
        f.bits |= ND_CPU_NEON | ND_CPU_A64_FP16 | ND_CPU_A64_DOTPROD;
    }
    if ((sel & 0x10u) != 0) {
        f.bits &= ~ND_CPU_OS_YMM;
    }
    if ((sel & 0x20u) != 0) {
        f.bits &= ~ND_CPU_AVX512F;
    }
    if ((sel & 0x40u) != 0) {
        f.bits &= ~ND_CPU_POPCNT;
    }
    if ((sel & 0x80u) != 0) {
        f.bits |= ND_CPU_OSXSAVE | ND_CPU_OS_ZMM;
    }
    return f;
}

/* nd_isa_resolve, checked against its contract in dispatch.h. */
static void nd_fuzz_check_resolve(bool is_auto, nd_isa_tier requested, nd_isa_tier best) {
    bool capped = !is_auto; /* overwritten by the call */
    nd_isa_tier got = nd_isa_resolve(is_auto, requested, best, &capped);
    nd_isa_tier again = nd_isa_resolve(is_auto, requested, best, NULL); /* NULL is allowed */

    ND_FUZZ_CHECK(again == got);
    ND_FUZZ_CHECK(nd_fuzz_is_tier(got));
    ND_FUZZ_CHECK((int)got <= (int)best);
    if (is_auto) {
        ND_FUZZ_CHECK(got == best);
        ND_FUZZ_CHECK(!capped);
    } else if (nd_fuzz_is_native_tier(requested) && (int)requested <= (int)best) {
        ND_FUZZ_CHECK(got == requested);
        ND_FUZZ_CHECK(!capped);
    } else {
        ND_FUZZ_CHECK(got == best);
        ND_FUZZ_CHECK(capped);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    nd_fdp in = {data, size};
    const uint8_t sel = nd_fdp_u8(&in);
    size_t len = 0;
    const char *text = (const char *)nd_fdp_bytes(&in, nd_fdp_remaining(&in), &len);
    const nd_isa_tier best = nd_isa_best(nd_fuzz_features(sel));
    const bool auto_before = (len & 1u) != 0;
    nd_isa_tier tier = ND_FUZZ_SENTINEL;
    bool is_auto = auto_before;

    ND_FUZZ_CHECK(nd_fuzz_is_native_tier(best));
    /* The first byte as a requested tier: mostly not a tier at all, so it must be lowered. */
    nd_fuzz_check_resolve(false, (nd_isa_tier)sel, best);

    if (!nd_isa_parse(text, len, &tier, &is_auto)) {
        /* "On failure neither is written." */
        ND_FUZZ_CHECK(tier == ND_FUZZ_SENTINEL);
        ND_FUZZ_CHECK(is_auto == auto_before);
        return 0;
    }

    if (is_auto) {
        ND_FUZZ_CHECK(tier == ND_FUZZ_BASELINE);
    }
    ND_FUZZ_CHECK(nd_fuzz_is_native_tier(tier));

    /* The name of the tier parses back to the tier, and never to "auto". */
    {
        const char *name = nd_isa_name(tier);
        nd_isa_tier tier2 = ND_FUZZ_SENTINEL;
        bool auto2 = true;

        ND_FUZZ_CHECK(nd_isa_parse(name, strlen(name), &tier2, &auto2));
        ND_FUZZ_CHECK(!auto2);
        ND_FUZZ_CHECK(tier2 == tier);
    }

    /* Empty text is "auto", also when the pointer is NULL. */
    if (len == 0) {
        nd_isa_tier tier3 = ND_FUZZ_SENTINEL;
        bool auto3 = false;

        ND_FUZZ_CHECK(is_auto);
        ND_FUZZ_CHECK(nd_isa_parse(NULL, 0, &tier3, &auto3));
        ND_FUZZ_CHECK(auto3);
        ND_FUZZ_CHECK(tier3 == ND_FUZZ_BASELINE);
    }

    nd_fuzz_check_resolve(is_auto, tier, best);
    return 0;
}
