/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: Clang and GCC sanitizer documentation (feature probes, no_sanitize attribute,
 *             sanitizer interface headers); MSVC AddressSanitizer documentation;
 *             Valgrind manual (memcheck client requests)
 */

/*
 * Sanitizer and Valgrind helpers. This is a part of nd_common.h and cannot be included on its own.
 *
 * ND_UNDER_ASAN, ND_UNDER_MSAN and ND_UNDER_TSAN are always 0 or 1. The poison and unpoison
 * macros are expressions of type void. When no tool is active they do nothing and their
 * arguments are not evaluated.
 */

#if !defined(ND_COMMON_DETECTED)
#error "include nd_common.h instead"
#else

#ifndef ND_SANITIZE_H
#define ND_SANITIZE_H

/* Which sanitizer is compiled in. MSVC /fsanitize=address defines __SANITIZE_ADDRESS__. */

#if ND_HAS_FEATURE(address_sanitizer) || defined(__SANITIZE_ADDRESS__)
#define ND_UNDER_ASAN 1
#else
#define ND_UNDER_ASAN 0
#endif

#if ND_HAS_FEATURE(memory_sanitizer)
#define ND_UNDER_MSAN 1
#else
#define ND_UNDER_MSAN 0
#endif

#if ND_HAS_FEATURE(thread_sanitizer) || defined(__SANITIZE_THREAD__)
#define ND_UNDER_TSAN 1
#else
#define ND_UNDER_TSAN 0
#endif

/* Manual poisoning of memory regions. */

#if ND_UNDER_ASAN
#include <sanitizer/asan_interface.h>
#define ND_ASAN_POISON(p, n) __asan_poison_memory_region((p), (n))
#define ND_ASAN_UNPOISON(p, n) __asan_unpoison_memory_region((p), (n))
#else
#define ND_ASAN_POISON(p, n) ((void)0)
#define ND_ASAN_UNPOISON(p, n) ((void)0)
#endif

#if ND_UNDER_MSAN
#include <sanitizer/msan_interface.h>
#define ND_MSAN_UNPOISON(p, n) __msan_unpoison((p), (n))
#else
#define ND_MSAN_UNPOISON(p, n) ((void)0)
#endif

/* Valgrind client requests. The header is only needed when ND_VALGRIND is 1. */

#if ND_VALGRIND
#include <valgrind/memcheck.h>
#define ND_VALGRIND_RUNNING() (RUNNING_ON_VALGRIND != 0)
#define ND_VALGRIND_MAKE_NOACCESS(p, n) ((void)VALGRIND_MAKE_MEM_NOACCESS((p), (n)))
#define ND_VALGRIND_MAKE_UNDEFINED(p, n) ((void)VALGRIND_MAKE_MEM_UNDEFINED((p), (n)))
#define ND_VALGRIND_MAKE_DEFINED(p, n) ((void)VALGRIND_MAKE_MEM_DEFINED((p), (n)))
#define ND_VALGRIND_ALLOC_LIKE(p, n, redzone, zeroed) \
    VALGRIND_MALLOCLIKE_BLOCK((p), (n), (redzone), (zeroed))
#define ND_VALGRIND_FREE_LIKE(p, redzone) VALGRIND_FREELIKE_BLOCK((p), (redzone))
#else
#define ND_VALGRIND_RUNNING() 0
#define ND_VALGRIND_MAKE_NOACCESS(p, n) ((void)0)
#define ND_VALGRIND_MAKE_UNDEFINED(p, n) ((void)0)
#define ND_VALGRIND_MAKE_DEFINED(p, n) ((void)0)
#define ND_VALGRIND_ALLOC_LIKE(p, n, redzone, zeroed) ((void)0)
#define ND_VALGRIND_FREE_LIKE(p, redzone) ((void)0)
#endif

/* Switch one sanitizer off for one function, e.g. ND_NO_SANITIZE("undefined"). */

#if ND_HAS_ATTRIBUTE(__no_sanitize__)
#define ND_NO_SANITIZE(name) __attribute__((__no_sanitize__(name)))
#else
#define ND_NO_SANITIZE(name)
#endif

#endif /* ND_SANITIZE_H */

#endif /* ND_COMMON_DETECTED */
