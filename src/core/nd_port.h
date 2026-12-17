/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fp-policy
 * References: ISO/IEC 9899:2011 (N1570) 7.17 (atomics), 6.7.2.4; GCC manual (__atomic builtins);
 *             MSVC documentation (_Interlocked intrinsics, __ldar/__stlr, _ReadWriteBarrier,
 *             __cpuidex, _xgetbv, _mm_getcsr); Intel SDM Vol. 2A (CPUID, XGETBV) and Vol. 1
 *             (MXCSR); Arm Architecture Reference Manual (FPCR)
 */

/*
 * Header-only portability primitives: atomics, CPU identification, the floating-point control
 * register and offsetof. Everything here is a static inline function or a macro, so including
 * this header defines no object and needs no library.
 *
 * <stdatomic.h> is not used: the MSVC C front end lacks it without experimental switches. The
 * atomic types are small structs around a volatile value, and the memory orders are fixed by the
 * function names:
 *   load_acquire      acquire load
 *   store_release     release store
 *   fetch_add         read-modify-write, acquire and release; returns the previous value
 *   compare_exchange  read-modify-write, acquire and release on success, acquire on failure;
 *                     returns true on success; on failure *expected receives the current value
 *
 * The CPU feature primitives only report raw data. Turning it into a tier choice happens in
 * the dispatch code, never here.
 *
 * This header includes nd_common.h first. Nothing in it uses the allocator names that
 * nd_common.h bans.
 */

#ifndef ND_PORT_H
#define ND_PORT_H

#include "nd_common.h"

/* Compiler and architecture specific headers. */

#if ND_CC_MSVC
#include <intrin.h>
#if ND_ARCH_X86_64
#include <immintrin.h>
#endif
#elif ND_ARCH_X86_64
#include <cpuid.h>
#include <xmmintrin.h>
#endif

/* Small helpers. */

#define ND_OFFSETOF(t, m) offsetof(t, m)

/* Thread-local storage class. cl spells it __declspec(thread); everything else has _Thread_local. */
#if ND_CC_MSVC
#define ND_THREAD_LOCAL __declspec(thread)
#else
#define ND_THREAD_LOCAL _Thread_local
#endif

/* Atomic types. The value is only ever touched through the functions below. */

typedef struct nd_atomic_u32 {
    volatile uint32_t v;
} nd_atomic_u32;

typedef struct nd_atomic_u64 {
    volatile uint64_t v;
} nd_atomic_u64;

typedef struct nd_atomic_ptr {
    void *volatile v;
} nd_atomic_ptr;

/* Static initialisers: static nd_atomic_u32 counter = ND_ATOMIC_INIT(0); */
#define ND_ATOMIC_INIT(x) {(x)}

#if ND_CC_GCC || ND_CC_CLANG

/* GCC, Clang and clang-cl: the __atomic builtins. */

static inline uint32_t nd_atomic_u32_load_acquire(const nd_atomic_u32 *a) {
    return __atomic_load_n(&a->v, __ATOMIC_ACQUIRE);
}

static inline void nd_atomic_u32_store_release(nd_atomic_u32 *a, uint32_t value) {
    __atomic_store_n(&a->v, value, __ATOMIC_RELEASE);
}

static inline uint32_t nd_atomic_u32_fetch_add(nd_atomic_u32 *a, uint32_t value) {
    return __atomic_fetch_add(&a->v, value, __ATOMIC_ACQ_REL);
}

/* NOLINTNEXTLINE(readability-non-const-parameter): the builtin writes the observed value to *expected. */
static inline bool nd_atomic_u32_compare_exchange(nd_atomic_u32 *a, uint32_t *expected,
                                                  uint32_t desired) {
    return __atomic_compare_exchange_n(&a->v, expected, desired, false, __ATOMIC_ACQ_REL,
                                       __ATOMIC_ACQUIRE);
}

static inline uint64_t nd_atomic_u64_load_acquire(const nd_atomic_u64 *a) {
    return __atomic_load_n(&a->v, __ATOMIC_ACQUIRE);
}

static inline void nd_atomic_u64_store_release(nd_atomic_u64 *a, uint64_t value) {
    __atomic_store_n(&a->v, value, __ATOMIC_RELEASE);
}

static inline uint64_t nd_atomic_u64_fetch_add(nd_atomic_u64 *a, uint64_t value) {
    return __atomic_fetch_add(&a->v, value, __ATOMIC_ACQ_REL);
}

/* NOLINTNEXTLINE(readability-non-const-parameter): the builtin writes the observed value to *expected. */
static inline bool nd_atomic_u64_compare_exchange(nd_atomic_u64 *a, uint64_t *expected,
                                                  uint64_t desired) {
    return __atomic_compare_exchange_n(&a->v, expected, desired, false, __ATOMIC_ACQ_REL,
                                       __ATOMIC_ACQUIRE);
}

static inline void *nd_atomic_ptr_load_acquire(const nd_atomic_ptr *a) {
    return __atomic_load_n(&a->v, __ATOMIC_ACQUIRE);
}

static inline void nd_atomic_ptr_store_release(nd_atomic_ptr *a, void *value) {
    __atomic_store_n(&a->v, value, __ATOMIC_RELEASE);
}

static inline bool nd_atomic_ptr_compare_exchange(nd_atomic_ptr *a, void **expected,
                                                  void *desired) {
    return __atomic_compare_exchange_n(&a->v, expected, desired, false, __ATOMIC_ACQ_REL,
                                       __ATOMIC_ACQUIRE);
}

#elif ND_CC_MSVC

/* cl: the Interlocked intrinsics. The interlocked operations are full barriers. Plain */
/* acquire loads and release stores are ordinary accesses plus a compiler barrier on x64 */
/* (the hardware already orders them), and the load-acquire and store-release instructions */
/* on ARM64. */

#if !ND_ARCH_X86_64 && !ND_ARCH_AARCH64
#error "nd_port.h: cl is supported on x64 and ARM64 only"
#endif

static inline uint32_t nd_atomic_u32_load_acquire(const nd_atomic_u32 *a) {
#if ND_ARCH_AARCH64
    return __ldar32((const volatile unsigned __int32 *)&a->v);
#else
    uint32_t value = a->v;

    _ReadWriteBarrier();
    return value;
#endif
}

static inline void nd_atomic_u32_store_release(nd_atomic_u32 *a, uint32_t value) {
#if ND_ARCH_AARCH64
    __stlr32((volatile unsigned __int32 *)&a->v, value);
#else
    _ReadWriteBarrier();
    a->v = value;
#endif
}

static inline uint32_t nd_atomic_u32_fetch_add(nd_atomic_u32 *a, uint32_t value) {
    return (uint32_t)_InterlockedExchangeAdd((volatile long *)&a->v, (long)value);
}

static inline bool nd_atomic_u32_compare_exchange(nd_atomic_u32 *a, uint32_t *expected,
                                                  uint32_t desired) {
    uint32_t seen = (uint32_t)_InterlockedCompareExchange((volatile long *)&a->v, (long)desired,
                                                          (long)*expected);
    bool done = seen == *expected;

    *expected = seen;
    return done;
}

static inline uint64_t nd_atomic_u64_load_acquire(const nd_atomic_u64 *a) {
#if ND_ARCH_AARCH64
    return __ldar64((const volatile unsigned __int64 *)&a->v);
#else
    uint64_t value = a->v;

    _ReadWriteBarrier();
    return value;
#endif
}

static inline void nd_atomic_u64_store_release(nd_atomic_u64 *a, uint64_t value) {
#if ND_ARCH_AARCH64
    __stlr64((volatile unsigned __int64 *)&a->v, value);
#else
    _ReadWriteBarrier();
    a->v = value;
#endif
}

static inline uint64_t nd_atomic_u64_fetch_add(nd_atomic_u64 *a, uint64_t value) {
    return (uint64_t)_InterlockedExchangeAdd64((volatile __int64 *)&a->v, (__int64)value);
}

static inline bool nd_atomic_u64_compare_exchange(nd_atomic_u64 *a, uint64_t *expected,
                                                  uint64_t desired) {
    uint64_t seen = (uint64_t)_InterlockedCompareExchange64((volatile __int64 *)&a->v,
                                                            (__int64)desired, (__int64)*expected);
    bool done = seen == *expected;

    *expected = seen;
    return done;
}

static inline void *nd_atomic_ptr_load_acquire(const nd_atomic_ptr *a) {
#if ND_ARCH_AARCH64
    return (void *)(uintptr_t)__ldar64((const volatile unsigned __int64 *)&a->v);
#else
    void *value = a->v;

    _ReadWriteBarrier();
    return value;
#endif
}

static inline void nd_atomic_ptr_store_release(nd_atomic_ptr *a, void *value) {
#if ND_ARCH_AARCH64
    __stlr64((volatile unsigned __int64 *)&a->v, (unsigned __int64)(uintptr_t)value);
#else
    _ReadWriteBarrier();
    a->v = value;
#endif
}

static inline bool nd_atomic_ptr_compare_exchange(nd_atomic_ptr *a, void **expected,
                                                  void *desired) {
    void *seen = _InterlockedCompareExchangePointer(&a->v, desired, *expected);
    bool done = seen == *expected;

    *expected = seen;
    return done;
}

#else
#error "nd_port.h: unsupported compiler"
#endif

/* CPU identification (x86-64 only). Raw primitives: the caller interprets the registers. */

#if ND_ARCH_X86_64

/* SAL: the output is an array of four elements, not a single one (what ND_OUT would say). */
#if ND_CC_MSVC
#define ND_PORT_OUT_4 _Out_writes_(4)
#else
#define ND_PORT_OUT_4
#endif

/* CPUID: out[0..3] receive EAX, EBX, ECX and EDX for the given leaf and sub-leaf. */
static inline void nd_cpuid(uint32_t leaf, uint32_t subleaf, ND_PORT_OUT_4 uint32_t out[4]) {
#if ND_CC_MSVC
    int regs[4];

    __cpuidex(regs, (int)leaf, (int)subleaf);
    out[0] = (uint32_t)regs[0];
    out[1] = (uint32_t)regs[1];
    out[2] = (uint32_t)regs[2];
    out[3] = (uint32_t)regs[3];
#else
    unsigned int a = 0;
    unsigned int b = 0;
    unsigned int c = 0;
    unsigned int d = 0;

    __cpuid_count(leaf, subleaf, a, b, c, d);
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
#endif
}

/*
 * XGETBV: the value of extended control register `index` (use 0 for the state the OS has
 * enabled). The instruction faults when the OS has not enabled XSAVE, so this reads CPUID
 * leaf 1 first and returns 0 when OSXSAVE (ECX bit 27) is clear.
 */
static inline uint64_t nd_xgetbv(uint32_t index) {
    uint32_t regs[4];

    nd_cpuid(1, 0, regs);
    if ((regs[2] & (UINT32_C(1) << 27)) == 0) {
        return 0;
    }
#if ND_CC_MSVC
    return (uint64_t)_xgetbv(index);
#else
    {
        uint32_t lo = 0;
        uint32_t hi = 0;

        /* The builtin needs the xsave target feature, which the baseline tier lacks. */
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(index));
        return ((uint64_t)hi << 32) | lo;
    }
#endif
}

#endif /* ND_ARCH_X86_64 */

/* Floating-point control register: MXCSR on x86-64, FPCR on AArch64. */
/* The value is widened to 64 bits (MXCSR has 32). */

#if ND_ARCH_X86_64

#define ND_FPCSR_FTZ UINT64_C(0x8000) /* MXCSR bit 15: flush results to zero  */
#define ND_FPCSR_DAZ UINT64_C(0x0040) /* MXCSR bit 6: treat denormal inputs as zero */

static inline uint64_t nd_fpcsr_get(void) {
    return (uint64_t)_mm_getcsr();
}

static inline void nd_fpcsr_set(uint64_t value) {
    _mm_setcsr((unsigned int)value);
}

#elif ND_ARCH_AARCH64

/* FPCR.FZ flushes denormal inputs and results with one bit, so both names share it. */
#define ND_FPCSR_FTZ (UINT64_C(1) << 24)
#define ND_FPCSR_DAZ (UINT64_C(1) << 24)

static inline uint64_t nd_fpcsr_get(void) {
#if ND_CC_MSVC
    return (uint64_t)_ReadStatusReg(ARM64_FPCR);
#else
    uint64_t value;

    __asm__ volatile("mrs %0, fpcr" : "=r"(value));
    return value;
#endif
}

static inline void nd_fpcsr_set(uint64_t value) {
#if ND_CC_MSVC
    _WriteStatusReg(ARM64_FPCR, (__int64)value);
#else
    __asm__ volatile("msr fpcr, %0" : : "r"(value));
#endif
}

#else
#error "nd_port.h: no floating-point control register access for this architecture"
#endif

#endif /* ND_PORT_H */
