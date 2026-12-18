/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: GCC manual (malloc attribute with deallocator, alloc_size, returns_nonnull);
 *             Clang attribute reference (ownership_returns, ownership_takes, thread safety,
 *             counted_by, uninitialized); MSVC SAL and driver-specs documentation
 */

/*
 * Annotations that make allocator pairs and ownership visible to static analysers.
 * This is a part of nd_common.h and cannot be included on its own.
 *
 * Usage rules:
 *   - put the macros before the declaration:  ND_NODISCARD ND_ALLOCATES(f, 2) void *g(...);
 *   - the deallocator named in ND_ALLOCATES must be declared before the allocator (GCC rule);
 *   - repeat the macros on the definition when the function is also declared elsewhere: cl
 *     reports warning C28251 when a definition's annotations differ from its declaration's;
 *   - never put a non-null attribute on a definition;
 *   - never use plain malloc on struct constructors or inline functions;
 *   - ND_RAW_ALLOC is for byte allocators only.
 *
 * The attribute names are spelled with underscores (__malloc__, __alloc_size__) because the
 * C allocator names are poisoned later in nd_common.h. The one place where the bare word malloc
 * must appear is the ownership kind, and that is only ever inside the macro defined below,
 * which is defined before the poison.
 */

#if !defined(ND_COMMON_DETECTED)
#error "include nd_common.h instead"
#else

#ifndef ND_ANNOT_H
#define ND_ANNOT_H

/*
 * Ownership kind used by the clang static analyser.
 * Clang 18 reports leaks and double frees only for the kind malloc. Clang 20 and later report
 * them for a custom kind too, which keeps these allocators apart from the C library's.
 * Apple clang follows its own version numbers, so it always uses malloc.
 */

#if ND_CC_CLANG
#if !ND_CC_APPLE_CLANG && __clang_major__ >= 20
#define ND_OWNERSHIP_KIND nd_mem
#else
#define ND_OWNERSHIP_KIND malloc
#endif
#endif

/* MSVC: SAL annotations. */

#if ND_CC_MSVC
#include <sal.h>
#if defined(_PREFAST_)
#include <specstrings.h>
#if !defined(__drv_allocatesMem)
#include <driverspecs.h>
#endif
/* Without this, warning C6014 checks only kernel-mode code. Emitted once, thanks to the guard. */
_Analysis_mode_(_Analysis_local_leak_checks_)
#define ND_SAL_ALLOCATES_MEM __drv_allocatesMem(Mem)
#else
#define ND_SAL_ALLOCATES_MEM
#endif
#endif

/*
 * Allocator and deallocator pairs.
 *   ND_ALLOCATES(dealloc, n)  the function returns fresh memory that dealloc releases through
 *                             its parameter number n (counted from 1).
 *   ND_DEALLOCATES(n)         the function releases the pointer passed as parameter number n.
 *   ND_FREED                  goes on the pointer parameter that a deallocator releases.
 */

#if ND_CC_MSVC

#define ND_ALLOCATES(dealloc, n) _Ret_maybenull_ ND_SAL_ALLOCATES_MEM
#define ND_DEALLOCATES(n)
/* Defined by the Windows SDK header specstrings.h, which sal.h alone does not pull in. */
#if defined(_Frees_ptr_opt_)
#define ND_FREED _Frees_ptr_opt_
#else
#define ND_FREED
#endif

#elif ND_CC_CLANG

#if ND_CC_APPLE_CLANG
#define ND_ANNOT_CLANG_DEALLOC ND_APPLE_CLANG_HAS_MALLOC_DEALLOC
#else
#define ND_ANNOT_CLANG_DEALLOC ND_HAVE_ATTR_MALLOC_DEALLOC
#endif

#if ND_HAS_ATTRIBUTE(ownership_returns) && ND_HAS_ATTRIBUTE(ownership_takes)
#if ND_ANNOT_CLANG_DEALLOC
#define ND_ALLOCATES(dealloc, n) \
    __attribute__((ownership_returns(ND_OWNERSHIP_KIND), __malloc__(dealloc, n)))
#else
#define ND_ALLOCATES(dealloc, n) __attribute__((ownership_returns(ND_OWNERSHIP_KIND)))
#endif
#define ND_DEALLOCATES(n) __attribute__((ownership_takes(ND_OWNERSHIP_KIND, n)))
#else
#define ND_ALLOCATES(dealloc, n)
#define ND_DEALLOCATES(n)
#endif
#define ND_FREED

#else /* GCC */

#if __GNUC__ >= 11 && ND_HAS_ATTRIBUTE(__malloc__)
#define ND_ALLOCATES(dealloc, n) __attribute__((__malloc__(dealloc, n)))
#else
#define ND_ALLOCATES(dealloc, n)
#endif
#define ND_DEALLOCATES(n)
#define ND_FREED

#endif

/*
 * Return-value annotations.
 *   ND_RETAIN         the returned pointer is never null (it points at memory the callee keeps)
 *   ND_RAW_ALLOC(...) byte allocators only: the result does not alias anything, and the given
 *                     parameter numbers (as for alloc_size) tell its size
 *   ND_NODISCARD      the caller must use the result
 *   ND_IGNORE(x)      discard a result on purpose, even from a ND_NODISCARD function
 */

#if ND_CC_MSVC
#define ND_RETAIN _Ret_notnull_
#define ND_RAW_ALLOC(...) __declspec(restrict)
#define ND_NODISCARD _Check_return_
#else
#if ND_HAS_ATTRIBUTE(__returns_nonnull__)
#define ND_RETAIN __attribute__((__returns_nonnull__))
#else
#define ND_RETAIN
#endif
#if ND_HAS_ATTRIBUTE(__malloc__) && ND_HAS_ATTRIBUTE(__alloc_size__)
#define ND_RAW_ALLOC(...) __attribute__((__malloc__, __alloc_size__(__VA_ARGS__)))
#else
#define ND_RAW_ALLOC(...)
#endif
#if ND_HAS_ATTRIBUTE(__warn_unused_result__)
#define ND_NODISCARD __attribute__((__warn_unused_result__))
#else
#define ND_NODISCARD
#endif
#endif

#define ND_IGNORE(x) ((void)!(x))

/*
 * Thread-safety analysis (clang only).
 *   ND_GUARDED_BY(x) acts only when ND_HAVE_TSA_C_MEMBERS is 1. Older Clang (Clang 21.1.6 measured)
 *                    reads the name x of a C struct member as a free-standing capability instead of
 *                    the member of the object it is reached through, and rejects correct code under
 *                    -Wthread-safety -Werror; Apple clang 17 fails the same way (test_platform.c in
 *                    CI; probe value pending CI). The build probes this
 *                    (docs/spec/build.md#build-options).
 */

#if ND_CC_CLANG && ND_HAS_ATTRIBUTE(capability)
#define ND_CAPABILITY(x) __attribute__((capability(x)))
#if ND_HAVE_TSA_C_MEMBERS
#define ND_GUARDED_BY(x) __attribute__((guarded_by(x)))
#else
#define ND_GUARDED_BY(x)
#endif
#define ND_ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define ND_RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#else
#define ND_CAPABILITY(x)
#define ND_GUARDED_BY(x)
#define ND_ACQUIRE(...)
#define ND_RELEASE(...)
#endif

/* Parameter direction (MSVC SAL only). */

#if ND_CC_MSVC
#define ND_IN _In_
#define ND_OUT _Out_
#define ND_INOUT _Inout_
#else
#define ND_IN
#define ND_OUT
#define ND_INOUT
#endif

/*
 * Bounds and initialisation attributes, where the compiler has them.
 *   ND_COUNTED_BY(f)  on a flexible array member: the element count is in the field f
 *   ND_NOINIT         on a local variable: keep it uninitialised even under auto-init flags
 */

#if ND_HAS_ATTRIBUTE(__counted_by__)
#define ND_COUNTED_BY(f) __attribute__((__counted_by__(f)))
#else
#define ND_COUNTED_BY(f)
#endif

#if ND_HAS_ATTRIBUTE(__uninitialized__)
#define ND_NOINIT __attribute__((__uninitialized__))
#else
#define ND_NOINIT
#endif

#endif /* ND_ANNOT_H */

#endif /* ND_COMMON_DETECTED */
