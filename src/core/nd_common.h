/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#warnings
 * References: ISO/IEC 9899:2011 (N1570) preprocessing directives, _Static_assert, _Noreturn;
 *             GCC manual (function attributes, pragma poison); Clang attribute reference;
 *             MSVC documentation (predefined macros, pragma deprecated)
 */

/*
 * Portability layer shared by every core and kernel translation unit.
 *
 * Rules encoded here:
 *   - every feature macro is always defined as 0 or 1 and is tested with "#if X", never "#ifdef X";
 *   - allocator pairs are annotated so analysers can see them (see nd_annot.h);
 *   - raw allocation (malloc and friends) is banned in core files;
 *   - floating-point determinism is checked at compile time (see nd_fp.h).
 *
 * nd_annot.h and nd_sanitize.h are parts of this header. They must not be included directly.
 *
 * Raw-allocation ban: a file that really needs the C allocator defines ND_ALLOW_RAW_ALLOC as 1
 * before including this header. That is allowed only in the platform layer, in test sources and
 * in fuzz harness sources. After this header, GCC and Clang reject the poisoned names in any new
 * source text, and MSVC reports warning C4995 (the build turns it into an error). So third-party
 * headers that mention those names in their own code (for example the PHP headers) must be
 * included BEFORE this header.
 */

#ifndef ND_COMMON_H
#define ND_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>

/* Compiler, architecture and operating system detection. All of them are 0 or 1. */

/* Any clang, including clang-cl, clang targeting the MSVC ABI and Apple clang. */
#if defined(__clang__)
#define ND_CC_CLANG 1
#else
#define ND_CC_CLANG 0
#endif

/* The cl compiler only. */
#if defined(_MSC_VER) && !defined(__clang__)
#define ND_CC_MSVC 1
#else
#define ND_CC_MSVC 0
#endif

/* Clang in MSVC-compatible mode: clang-cl, and clang itself when it targets the MSVC ABI. */
#if defined(__clang__) && defined(_MSC_VER)
#define ND_CC_CLANG_CL 1
#else
#define ND_CC_CLANG_CL 0
#endif

#if defined(__clang__) && defined(__apple_build_version__)
#define ND_CC_APPLE_CLANG 1
#else
#define ND_CC_APPLE_CLANG 0
#endif

/* GCC proper: compilers that define __GNUC__ without being clang. */
#if defined(__GNUC__) && !defined(__clang__)
#define ND_CC_GCC 1
#else
#define ND_CC_GCC 0
#endif

#if (defined(__x86_64__) || defined(__amd64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define ND_ARCH_X86_64 1
#else
#define ND_ARCH_X86_64 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#define ND_ARCH_AARCH64 1
#else
#define ND_ARCH_AARCH64 0
#endif

#if defined(_WIN32)
#define ND_OS_WINDOWS 1
#else
#define ND_OS_WINDOWS 0
#endif

#if defined(__linux__)
#define ND_OS_LINUX 1
#else
#define ND_OS_LINUX 0
#endif

#if defined(__APPLE__) && defined(__MACH__)
#define ND_OS_MACOS 1
#else
#define ND_OS_MACOS 0
#endif

/* Wrappers for the compiler probes. They expand to 0 when the compiler lacks the probe. */
/* The probes themselves are reserved identifiers and are never defined here. */

#if defined(__has_attribute)
#define ND_HAS_ATTRIBUTE(x) __has_attribute(x)
#else
#define ND_HAS_ATTRIBUTE(x) 0
#endif

#if defined(__has_builtin)
#define ND_HAS_BUILTIN(x) __has_builtin(x)
#else
#define ND_HAS_BUILTIN(x) 0
#endif

#if defined(__has_feature)
#define ND_HAS_FEATURE(x) __has_feature(x)
#else
#define ND_HAS_FEATURE(x) 0
#endif

/* Build switches. The build system may define them; an undefined one means 0, and any value */
/* other than 0 or 1 is rejected. */

#ifndef ND_DEBUG
#define ND_DEBUG 0
#endif
#if ND_DEBUG != 0 && ND_DEBUG != 1
#error "ND_DEBUG must be 0 or 1"
#endif

#ifndef ND_ANALYSIS
#define ND_ANALYSIS 0
#endif
#if ND_ANALYSIS != 0 && ND_ANALYSIS != 1
#error "ND_ANALYSIS must be 0 or 1"
#endif

#ifndef ND_HARDENED
#define ND_HARDENED 0
#endif
#if ND_HARDENED != 0 && ND_HARDENED != 1
#error "ND_HARDENED must be 0 or 1"
#endif

#ifndef ND_FAULT_INJECTION
#define ND_FAULT_INJECTION 0
#endif
#if ND_FAULT_INJECTION != 0 && ND_FAULT_INJECTION != 1
#error "ND_FAULT_INJECTION must be 0 or 1"
#endif

#ifndef ND_VALGRIND
#define ND_VALGRIND 0
#endif
#if ND_VALGRIND != 0 && ND_VALGRIND != 1
#error "ND_VALGRIND must be 0 or 1"
#endif

/* Instruction-set tiers of the translation unit being compiled (set per kernel by the build). */
#ifndef ND_HAVE_ISA_X86_64_V2
#define ND_HAVE_ISA_X86_64_V2 0
#endif
#if ND_HAVE_ISA_X86_64_V2 != 0 && ND_HAVE_ISA_X86_64_V2 != 1
#error "ND_HAVE_ISA_X86_64_V2 must be 0 or 1"
#endif

#ifndef ND_HAVE_ISA_X86_64_V3
#define ND_HAVE_ISA_X86_64_V3 0
#endif
#if ND_HAVE_ISA_X86_64_V3 != 0 && ND_HAVE_ISA_X86_64_V3 != 1
#error "ND_HAVE_ISA_X86_64_V3 must be 0 or 1"
#endif

#ifndef ND_HAVE_ISA_X86_64_V4
#define ND_HAVE_ISA_X86_64_V4 0
#endif
#if ND_HAVE_ISA_X86_64_V4 != 0 && ND_HAVE_ISA_X86_64_V4 != 1
#error "ND_HAVE_ISA_X86_64_V4 must be 0 or 1"
#endif

#ifndef ND_HAVE_ISA_AARCH64
#define ND_HAVE_ISA_AARCH64 0
#endif
#if ND_HAVE_ISA_AARCH64 != 0 && ND_HAVE_ISA_AARCH64 != 1
#error "ND_HAVE_ISA_AARCH64 must be 0 or 1"
#endif

/* Results of the configure-time probe for the two-argument malloc attribute. */
#ifndef ND_HAVE_ATTR_MALLOC_DEALLOC
#define ND_HAVE_ATTR_MALLOC_DEALLOC 0
#endif
#if ND_HAVE_ATTR_MALLOC_DEALLOC != 0 && ND_HAVE_ATTR_MALLOC_DEALLOC != 1
#error "ND_HAVE_ATTR_MALLOC_DEALLOC must be 0 or 1"
#endif

/* Result of the configure-time probe for guarded_by on a C struct member (see nd_annot.h). */
#ifndef ND_HAVE_TSA_C_MEMBERS
#define ND_HAVE_TSA_C_MEMBERS 0
#endif
#if ND_HAVE_TSA_C_MEMBERS != 0 && ND_HAVE_TSA_C_MEMBERS != 1
#error "ND_HAVE_TSA_C_MEMBERS must be 0 or 1"
#endif

#ifndef ND_APPLE_CLANG_HAS_MALLOC_DEALLOC
#define ND_APPLE_CLANG_HAS_MALLOC_DEALLOC 0
#endif
#if ND_APPLE_CLANG_HAS_MALLOC_DEALLOC != 0 && ND_APPLE_CLANG_HAS_MALLOC_DEALLOC != 1
#error "ND_APPLE_CLANG_HAS_MALLOC_DEALLOC must be 0 or 1"
#endif

/* Set to 1 before including this header to keep the C allocator names usable. */
#ifndef ND_ALLOW_RAW_ALLOC
#define ND_ALLOW_RAW_ALLOC 0
#endif
#if ND_ALLOW_RAW_ALLOC != 0 && ND_ALLOW_RAW_ALLOC != 1
#error "ND_ALLOW_RAW_ALLOC must be 0 or 1"
#endif

/* Language helpers. */

#define ND_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)

#define ND_NORETURN _Noreturn

/* Both are defined by the runtime core, not here. */
ND_NORETURN void nd_assert_fail(const char *file, int line, const char *expr);
ND_NORETURN void nd_panic(const char *msg);

/*
 * ND_ASSERT is an expression of type void.
 *   - analysis builds: a plain abort, which every analyser understands;
 *   - debug builds:    nd_assert_fail with location and expression text;
 *   - other builds:    nothing, and the condition is NOT evaluated.
 */
#if ND_ANALYSIS
#define ND_ASSERT(c) ((c) ? (void)0 : abort())
#elif ND_DEBUG
#define ND_ASSERT(c) ((c) ? (void)0 : nd_assert_fail(__FILE__, __LINE__, #c))
#else
#define ND_ASSERT(c) ((void)0)
#endif

#if ND_CC_GCC || ND_HAS_BUILTIN(__builtin_expect)
#define ND_LIKELY(x) __builtin_expect(!!(x), 1)
#define ND_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define ND_LIKELY(x) (x)
#define ND_UNLIKELY(x) (x)
#endif

/* Parts of this header. Both refuse to be included on their own. */

#define ND_COMMON_DETECTED 1

#include "nd_annot.h"
#include "nd_sanitize.h"

/* Raw-allocation ban. It comes after every include above and after the macros that mention */
/* the poisoned names (those expand fine, because they were defined before the pragma). */

#if !ND_ALLOW_RAW_ALLOC

#if ND_CC_MSVC

/* Warning C4995. The build turns it into an error with /we4995. */
#pragma deprecated(malloc, calloc, realloc, free, _aligned_malloc, _alloca)

#else

/*
 * Some compiler and C library headers use the poisoned names in inline code. Kernel sources
 * include the intrinsics headers after this one, so read those headers now: they are guarded, and
 * a later include does nothing. (cl needs none of this, because it does not report uses of a
 * deprecated name inside system headers.)
 *   - GCC and clang on x86 pull in mm_malloc.h from every intrinsics header;
 *   - on Windows, malloc.h is pulled in by intrin.h, wchar.h and mm_malloc.h.
 * Other headers that mention these names (windows.h, crtdbg.h, the PHP headers) must come
 * before this header, or the including file must set ND_ALLOW_RAW_ALLOC.
 */
#if ND_OS_WINDOWS
#include <malloc.h>
#endif
#if ND_ARCH_X86_64 && defined(__has_include)
#if __has_include(<mm_malloc.h>)
#include <mm_malloc.h>
#endif
#endif

/*
 * Poisoning a name that is currently a macro is only a warning, but the build uses -Werror, so
 * drop the library's function-like macro versions first (the C standard allows that).
 */
#undef malloc
#undef calloc
#undef realloc
#undef free
#undef aligned_alloc
#undef posix_memalign
#undef alloca
#pragma GCC poison malloc calloc realloc free aligned_alloc posix_memalign alloca
#if ND_OS_WINDOWS
#undef _aligned_malloc
#undef _alloca
#pragma GCC poison _aligned_malloc _alloca
#endif

#endif /* compiler */

#endif /* !ND_ALLOW_RAW_ALLOC */

#endif /* ND_COMMON_H */
