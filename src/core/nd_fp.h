/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fp-policy
 * References: ISO/IEC 9899:2011 (N1570) 5.2.4.2.2 (FLT_EVAL_METHOD), 7.12.2 (FP_CONTRACT);
 *             GCC and Clang documentation (-ffast-math, -ffp-contract); MSVC documentation
 *             (/fp options, fp_contract pragma, predefined macros)
 */

/*
 * Compile-time floating-point determinism checks. Every core and kernel translation unit
 * includes this header first.
 *
 *   - no fast-math in any spelling;
 *   - no contraction of a*b+c into a fused operation unless the source asks for it;
 *   - expressions are evaluated in the type of their operands (FLT_EVAL_METHOD is 0).
 *
 * Unfused code needs no command-line flag on clang and cl, because this header switches
 * contraction off for the rest of the translation unit. GCC has no such pragma (it warns about
 * the standard one), so GCC builds rely on -ffp-contract=off from the build system.
 */

#ifndef ND_FP_H
#define ND_FP_H

#include "nd_common.h"

#if defined(__FAST_MATH__)
#error "NumPower must not be built with fast-math (-ffast-math, -Ofast)"
#endif

/*
 * cl: /fp:fast defines both macros, /fp:contract defines the second. Clang in MSVC mode (clang-cl,
 * clang targeting the MSVC ABI) predefines _M_FP_CONTRACT in its default configuration, so the
 * test is limited to cl. There /fp:fast is caught by __FAST_MATH__ above and contraction is
 * switched off by the pragma below.
 */
#if ND_CC_MSVC && (defined(_M_FP_FAST) || defined(_M_FP_CONTRACT))
#error "NumPower must not be built with /fp:fast or /fp:contract"
#endif

/* MSVC defines it too: 0 under /fp:precise and /fp:contract, -1 under /fp:fast. */
ND_STATIC_ASSERT(FLT_EVAL_METHOD == 0, "expressions must not be evaluated in a wider type");

#if ND_CC_CLANG
#pragma STDC FP_CONTRACT OFF
#elif ND_CC_MSVC
#pragma fp_contract(off)
#endif

#endif /* ND_FP_H */
