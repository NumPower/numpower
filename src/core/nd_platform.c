/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: POSIX.1-2008 (pthread_create, pthread_join, pthread_mutex_*, pthread_once,
 *             posix_memalign); Windows API documentation (CreateThread, WaitForSingleObject,
 *             SRWLOCK, InitOnceExecuteOnce, _aligned_malloc, IsProcessorFeaturePresent);
 *             Linux getauxval(3); Apple sysctlbyname(3)
 */

/*
 * Platform layer implementation (see nd_platform.h).
 *
 * This file is allowed to use the C allocator and the operating-system headers directly:
 * it defines ND_ALLOW_RAW_ALLOC before the first NumPower header.
 */

/* Feature-test macro for posix_memalign and the pthread names; it has to precede every system header. */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

/*
 * UCRT: no inline printf wrappers. clang-cl would emit them (and their static option word, a
 * writable object) into this translation unit even though nothing here calls them.
 */
#if defined(_WIN32) && !defined(_NO_CRT_STDIO_INLINE)
#define _NO_CRT_STDIO_INLINE 1
#endif

#define ND_ALLOW_RAW_ALLOC 1

#include "nd_fp.h"
#include "nd_platform.h"

#include <stdio.h>
#include <stdlib.h>

#if ND_OS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#elif ND_OS_LINUX
#include <sys/auxv.h>
#elif ND_OS_MACOS
#include <sys/sysctl.h>
#endif

/* Clang's thread-safety analysis cannot see that the wrapped lock call acquires the capability. */
#if ND_CC_CLANG && ND_HAS_ATTRIBUTE(no_thread_safety_analysis)
#define ND_PLATFORM_NO_TSA __attribute__((no_thread_safety_analysis))
#else
#define ND_PLATFORM_NO_TSA
#endif

/* Failure handlers. One line on stderr, then abort. */
/*  */
/* The line is assembled by hand and written with a single fputs. The printf family is not */
/* used: on Windows its inline wrappers keep a static option word in every translation unit */
/* that calls them, and the core library must define no writable object. */

typedef struct nd_failure_text {
    char buf[512];
    size_t len;
} nd_failure_text;

static void nd_failure_add(nd_failure_text *t, const char *s) {
    if (s == NULL) {
        s = "(null)";
    }
    while (*s != '\0' && t->len < sizeof t->buf - 1) {
        t->buf[t->len] = *s;
        t->len++;
        s++;
    }
    t->buf[t->len] = '\0';
}

static void nd_failure_add_decimal(nd_failure_text *t, int value) {
    char digits[24];
    size_t pos = sizeof digits - 1;
    unsigned long long magnitude =
        value < 0 ? (unsigned long long)(-(long long)value) : (unsigned long long)value;

    digits[pos] = '\0';
    do {
        pos--;
        digits[pos] = (char)('0' + (int)(magnitude % 10u));
        magnitude /= 10u;
    } while (magnitude != 0);
    if (value < 0) {
        pos--;
        digits[pos] = '-';
    }
    nd_failure_add(t, &digits[pos]);
}

ND_NORETURN void nd_assert_fail(const char *file, int line, const char *expr) {
    nd_failure_text t;

    t.len = 0;
    t.buf[0] = '\0';
    nd_failure_add(&t, "nd: assertion failed: ");
    nd_failure_add(&t, expr);
    nd_failure_add(&t, " (");
    nd_failure_add(&t, file);
    nd_failure_add(&t, ":");
    nd_failure_add_decimal(&t, line);
    nd_failure_add(&t, ")\n");
    (void)fputs(t.buf, stderr);
    abort();
}

ND_NORETURN void nd_panic(const char *msg) {
    nd_failure_text t;

    t.len = 0;
    t.buf[0] = '\0';
    nd_failure_add(&t, "nd: panic: ");
    nd_failure_add(&t, msg);
    nd_failure_add(&t, "\n");
    (void)fputs(t.buf, stderr);
    abort();
}

#if ND_OS_WINDOWS

/* The header holds the system types under their own names; they must have the same layout. */
ND_STATIC_ASSERT(sizeof(HANDLE) == sizeof(void *), "nd_thread.handle must hold a HANDLE");
ND_STATIC_ASSERT(sizeof(SRWLOCK) == sizeof(nd_mutex), "nd_mutex must have the size of SRWLOCK");
ND_STATIC_ASSERT(_Alignof(SRWLOCK) == _Alignof(nd_mutex), "nd_mutex must align like SRWLOCK");
ND_STATIC_ASSERT(sizeof(INIT_ONCE) == sizeof(nd_once), "nd_once must have the size of INIT_ONCE");
ND_STATIC_ASSERT(_Alignof(INIT_ONCE) == _Alignof(nd_once), "nd_once must align like INIT_ONCE");

#endif

/* Threads. */

#if ND_OS_WINDOWS

static DWORD WINAPI nd_thread_entry(LPVOID param) {
    nd_thread *t = (nd_thread *)param;

    t->fn(t->arg);
    return 0;
}

ND_NODISCARD bool nd_thread_create(nd_thread *t, nd_thread_fn fn, void *arg) {
    t->fn = fn;
    t->arg = arg;
    t->handle = CreateThread(NULL, 0, nd_thread_entry, t, 0, NULL);
    return t->handle != NULL;
}

ND_NODISCARD bool nd_thread_join(nd_thread *t) {
    bool done = WaitForSingleObject((HANDLE)t->handle, INFINITE) == WAIT_OBJECT_0;

    ND_IGNORE(CloseHandle((HANDLE)t->handle));
    t->handle = NULL;
    return done;
}

#else

static void *nd_thread_entry(void *param) {
    nd_thread *t = (nd_thread *)param;

    t->fn(t->arg);
    return NULL;
}

ND_NODISCARD bool nd_thread_create(nd_thread *t, nd_thread_fn fn, void *arg) {
    t->fn = fn;
    t->arg = arg;
    return pthread_create(&t->handle, NULL, nd_thread_entry, t) == 0;
}

ND_NODISCARD bool nd_thread_join(nd_thread *t) {
    return pthread_join(t->handle, NULL) == 0;
}

#endif

/* Mutex. */

#if ND_OS_WINDOWS

ND_NODISCARD bool nd_mutex_init(nd_mutex *m) {
    InitializeSRWLock((PSRWLOCK)m);
    return true;
}

void nd_mutex_destroy(nd_mutex *m) {
    /* A slim reader/writer lock owns no resources. */
    (void)m;
}

ND_PLATFORM_NO_TSA void nd_mutex_lock(nd_mutex *m) {
    AcquireSRWLockExclusive((PSRWLOCK)m);
}

ND_PLATFORM_NO_TSA void nd_mutex_unlock(nd_mutex *m) {
    ReleaseSRWLockExclusive((PSRWLOCK)m);
}

#else

ND_NODISCARD bool nd_mutex_init(nd_mutex *m) {
    return pthread_mutex_init(&m->m, NULL) == 0;
}

void nd_mutex_destroy(nd_mutex *m) {
    (void)pthread_mutex_destroy(&m->m);
}

ND_PLATFORM_NO_TSA void nd_mutex_lock(nd_mutex *m) {
    if (pthread_mutex_lock(&m->m) != 0) {
        nd_panic("nd_mutex_lock: pthread_mutex_lock failed");
    }
}

ND_PLATFORM_NO_TSA void nd_mutex_unlock(nd_mutex *m) {
    if (pthread_mutex_unlock(&m->m) != 0) {
        nd_panic("nd_mutex_unlock: pthread_mutex_unlock failed");
    }
}

#endif

/* One-time initialisation. */

#if ND_OS_WINDOWS

/* The callback gets its function through a pointer to this struct (a function pointer does not convert to void *). */
typedef struct nd_once_call {
    nd_once_fn fn;
} nd_once_call;

static BOOL CALLBACK nd_once_entry(PINIT_ONCE once, PVOID param, PVOID *context) {
    (void)once;
    (void)context;
    ((const nd_once_call *)param)->fn();
    return TRUE;
}

ND_NODISCARD bool nd_once_run(nd_once *o, nd_once_fn fn) {
    nd_once_call call;

    call.fn = fn;
    return InitOnceExecuteOnce((PINIT_ONCE)o, nd_once_entry, &call, NULL) != 0;
}

#else

ND_NODISCARD bool nd_once_run(nd_once *o, nd_once_fn fn) {
    return pthread_once(&o->once, fn) == 0;
}

#endif

/* Aligned allocation. */

static bool nd_is_power_of_two(size_t x) {
    return x != 0 && (x & (x - 1)) == 0;
}

#if ND_CC_MSVC
/* The SDK annotates _aligned_free as invalidating its argument but not as freeing it, so /analyze
   reports the parameter (marked as freed here) as leaked. */
#pragma warning(suppress : 6014)
#endif
ND_DEALLOCATES(1) void nd_platform_aligned_free(ND_FREED void *p) {
#if ND_OS_WINDOWS
    _aligned_free(p);
#else
    free(p);
#endif
}

ND_NODISCARD ND_ALLOCATES(nd_platform_aligned_free, 1) ND_RAW_ALLOC(1)
void *nd_platform_aligned_alloc(size_t size, size_t align) {
    if (align < sizeof(void *) || !nd_is_power_of_two(align)) {
        return NULL;
    }
    if (size == 0) {
        size = 1;
    }
#if ND_OS_WINDOWS
    return _aligned_malloc(size, align);
#else
    {
        void *p = NULL;

        if (posix_memalign(&p, align, size) != 0) {
            return NULL;
        }
        return p;
    }
#endif
}

/* AArch64 hardware capabilities. */

#if ND_ARCH_AARCH64 && ND_OS_MACOS

/* True when the sysctl key exists and is non-zero. */
static bool nd_sysctl_flag(const char *name) {
    int value = 0;
    size_t size = sizeof value;

    return sysctlbyname(name, &value, &size, NULL, 0) == 0 && value != 0;
}

#endif

uint64_t nd_aarch64_hwcaps(void) {
#if ND_ARCH_AARCH64
    uint64_t caps = 0;

#if ND_OS_LINUX
    unsigned long hwcap = getauxval(AT_HWCAP);
#if defined(AT_HWCAP2)
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
#else
    unsigned long hwcap2 = 0;
#endif

    (void)hwcap2;
#if defined(HWCAP_ASIMD)
    if ((hwcap & HWCAP_ASIMD) != 0) {
        caps |= ND_A64_HW_ASIMD;
    }
#endif
#if defined(HWCAP_ASIMDHP)
    if ((hwcap & HWCAP_ASIMDHP) != 0) {
        caps |= ND_A64_HW_FP16;
    }
#endif
#if defined(HWCAP_ASIMDDP)
    if ((hwcap & HWCAP_ASIMDDP) != 0) {
        caps |= ND_A64_HW_DOTPROD;
    }
#endif
#if defined(HWCAP_SVE)
    if ((hwcap & HWCAP_SVE) != 0) {
        caps |= ND_A64_HW_SVE;
    }
#endif
#if defined(HWCAP2_I8MM)
    if ((hwcap2 & HWCAP2_I8MM) != 0) {
        caps |= ND_A64_HW_I8MM;
    }
#endif
#if defined(HWCAP2_BF16)
    if ((hwcap2 & HWCAP2_BF16) != 0) {
        caps |= ND_A64_HW_BF16;
    }
#endif
    (void)hwcap;
#elif ND_OS_MACOS
    if (nd_sysctl_flag("hw.optional.neon")) {
        caps |= ND_A64_HW_ASIMD;
    }
    if (nd_sysctl_flag("hw.optional.arm.FEAT_FP16")) {
        caps |= ND_A64_HW_FP16;
    }
    if (nd_sysctl_flag("hw.optional.arm.FEAT_DotProd")) {
        caps |= ND_A64_HW_DOTPROD;
    }
    if (nd_sysctl_flag("hw.optional.arm.FEAT_I8MM")) {
        caps |= ND_A64_HW_I8MM;
    }
    if (nd_sysctl_flag("hw.optional.arm.FEAT_BF16")) {
        caps |= ND_A64_HW_BF16;
    }
#elif ND_OS_WINDOWS
#if defined(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE)
    if (IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) != 0) {
        caps |= ND_A64_HW_ASIMD;
    }
#endif
#if defined(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
    if (IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0) {
        caps |= ND_A64_HW_DOTPROD;
    }
#endif
#if defined(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE)
    if (IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0) {
        caps |= ND_A64_HW_SVE;
    }
#endif
#endif
    return caps;
#else
    return 0;
#endif
}

/* Debug thread token. The only writable object in the core library; it is thread-local. */

#if ND_DEBUG

/* NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): the one writable object of the core (docs/spec/build.md#static-analysis), thread-local. */
static ND_THREAD_LOCAL unsigned char nd_platform_thread_token_byte;

uintptr_t nd_platform_thread_token(void) {
    return (uintptr_t)&nd_platform_thread_token_byte;
}

#endif
