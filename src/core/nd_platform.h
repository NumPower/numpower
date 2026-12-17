/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: ISO/IEC 9899:2011 (N1570) 7.1, 6.2.4; POSIX.1-2008 (pthread_create, pthread_join,
 *             pthread_mutex_*, pthread_once, posix_memalign); Windows API documentation
 *             (CreateThread, SRWLOCK, InitOnceExecuteOnce, _aligned_malloc,
 *             IsProcessorFeaturePresent); Linux getauxval(3); Apple sysctlbyname(3) and the
 *             documentation of the hw.optional.* keys
 */

/*
 * Platform layer: the only place where the core touches the operating system.
 *   - threads, mutexes and one-time initialisation;
 *   - aligned allocation (the one allocator allowed to use the C library directly);
 *   - the AArch64 hardware capability record;
 *   - the debug thread token;
 *   - the failure handlers behind ND_ASSERT and nd_panic (declared in nd_common.h).
 *
 * Atomics, CPUID and the floating-point control register are header-only and live in nd_port.h.
 * No function here allocates, except through the operating system's own thread and lock
 * primitives. No function aborts, except nd_assert_fail, nd_panic and a mutex that the C library
 * reports as unusable (which can only be a programming error).
 *
 * Operating-system types are kept out of this header on Windows (no <windows.h>): the types
 * below hold the same bytes under their own names, and nd_platform.c checks the sizes.
 */

#ifndef ND_PLATFORM_H
#define ND_PLATFORM_H

#include "nd_port.h"

#if ND_OS_WINDOWS
/* Nothing to include. */
#elif ND_OS_LINUX || ND_OS_MACOS
#include <pthread.h>
#else
#error "nd_platform.h: unsupported operating system"
#endif

/* Threads. */
/* The nd_thread object belongs to the caller and must stay in place until nd_thread_join */
/* returns: the new thread reads fn and arg from it. */

typedef void (*nd_thread_fn)(void *arg);

typedef struct nd_thread {
    nd_thread_fn fn;
    void *arg;
#if ND_OS_WINDOWS
    void *handle; /* HANDLE */
#else
    pthread_t handle;
#endif
} nd_thread;

/* Start fn(arg) on a new thread. Returns false when the thread could not be created. */
ND_NODISCARD bool nd_thread_create(nd_thread *t, nd_thread_fn fn, void *arg);

/* Wait for the thread and release its resources. Returns false when waiting failed. */
ND_NODISCARD bool nd_thread_join(nd_thread *t);

/* Mutex (not recursive). */

typedef struct ND_CAPABILITY("mutex") nd_mutex {
#if ND_OS_WINDOWS
    void *srw; /* SRWLOCK */
#else
    pthread_mutex_t m;
#endif
} nd_mutex;

/* Static initialiser: static nd_mutex lock = ND_MUTEX_INIT; (nd_mutex_destroy is then optional). */
#if ND_OS_WINDOWS
#define ND_MUTEX_INIT {0}
#else
#define ND_MUTEX_INIT {PTHREAD_MUTEX_INITIALIZER}
#endif

/* Returns false when the mutex could not be set up. */
ND_NODISCARD bool nd_mutex_init(nd_mutex *m);
void nd_mutex_destroy(nd_mutex *m);
void nd_mutex_lock(nd_mutex *m) ND_ACQUIRE(m);
void nd_mutex_unlock(nd_mutex *m) ND_RELEASE(m);

/* One-time initialisation. */

typedef void (*nd_once_fn)(void);

typedef struct nd_once {
#if ND_OS_WINDOWS
    void *state; /* INIT_ONCE */
#else
    pthread_once_t once;
#endif
} nd_once;

#if ND_OS_WINDOWS
#define ND_ONCE_INIT {0}
#else
#define ND_ONCE_INIT {PTHREAD_ONCE_INIT}
#endif

/*
 * Run fn exactly once for the nd_once object, however many threads call this; every caller
 * returns only after fn has finished. Returns false when the operating system failed to run it.
 */
ND_NODISCARD bool nd_once_run(nd_once *o, nd_once_fn fn);

/* Aligned allocation. */

/* Release a block from nd_platform_aligned_alloc. A null pointer is accepted and ignored. */
ND_DEALLOCATES(1) void nd_platform_aligned_free(ND_FREED void *p);

/*
 * Allocate `size` bytes whose address is a multiple of `align`. Returns NULL on failure and
 * never aborts. `align` must be a power of two and at least sizeof(void *), otherwise the call
 * fails. A size of 0 is treated as 1, so a successful call always returns a distinct pointer.
 * The memory is not initialised.
 */
ND_NODISCARD ND_ALLOCATES(nd_platform_aligned_free, 1) ND_RAW_ALLOC(1)
void *nd_platform_aligned_alloc(size_t size, size_t align);

/* AArch64 hardware capabilities. */

/*
 * Bits returned by nd_aarch64_hwcaps, in NumPower's own numbering. The operating systems report
 * these features in different ways; each is mapped onto the same bits, and a feature the system
 * cannot report is simply absent.
 */
#define ND_A64_HW_ASIMD UINT64_C(0x01)   /* Advanced SIMD (NEON) */
#define ND_A64_HW_FP16 UINT64_C(0x02)    /* half-precision arithmetic in Advanced SIMD */
#define ND_A64_HW_DOTPROD UINT64_C(0x04) /* SDOT and UDOT */
#define ND_A64_HW_I8MM UINT64_C(0x08)    /* 8-bit integer matrix multiply */
#define ND_A64_HW_BF16 UINT64_C(0x10)    /* bfloat16 */
#define ND_A64_HW_SVE UINT64_C(0x20)     /* scalable vector extension */

/*
 * Hardware capabilities of the running AArch64 processor, as ND_A64_HW_* bits (Linux:
 * getauxval; macOS: sysctlbyname "hw.optional.*"; Windows: IsProcessorFeaturePresent). The
 * result is for the record: Advanced SIMD is architectural on AArch64, so the baseline tier
 * never depends on it. Returns 0 when built for another architecture.
 */
uint64_t nd_aarch64_hwcaps(void);

/* Debug thread token (ND_DEBUG only). */

#if ND_DEBUG
/*
 * A number that differs between live threads and does not change within a thread: the address
 * of a thread-local byte. Debug builds use it to check that an object is used by one thread.
 */
uintptr_t nd_platform_thread_token(void);
#endif

#endif /* ND_PLATFORM_H */
