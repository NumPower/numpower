/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: utest.h unit-test framework (tests/c/third_party/utest); Intel SDM Vol. 2A (CPUID
 *             leaf 0 vendor string, XGETBV) and Vol. 1 (MXCSR)
 */

/*
 * Checks of the platform layer: atomics, threads, mutex, one-time initialisation, aligned
 * allocation, the floating-point control register, the debug thread token and the CPUID
 * primitives. The program entry point comes from nd_test_main.c.
 */

/* A test source may use the C allocator, so the raw-allocation ban is off here. */
#define ND_ALLOW_RAW_ALLOC 1

#include "../../src/core/nd_fp.h"
#include "../../src/core/nd_platform.h"

#include "third_party/utest/utest.h"

#define ND_TEST_THREADS 4u
#define ND_TEST_ITERATIONS 100000u

/*
 * Run fn(arg) on `count` threads (at most ND_TEST_THREADS) and wait for all of them.
 * Returns false if a thread could not be started or joined.
 */
static bool nd_test_run_threads(nd_thread_fn fn, void *arg, size_t count) {
    nd_thread threads[ND_TEST_THREADS];
    size_t started = 0;
    size_t i;
    bool ok = true;

    for (i = 0; i < count && i < ND_TEST_THREADS; i++) {
        if (!nd_thread_create(&threads[i], fn, arg)) {
            ok = false;
            break;
        }
        started++;
    }
    for (i = 0; i < started; i++) {
        if (!nd_thread_join(&threads[i])) {
            ok = false;
        }
    }
    return ok;
}

/* ------------------------------------------------------------------------------------------ */
/* Atomics.                                                                                   */
/* ------------------------------------------------------------------------------------------ */

UTEST(platform, atomic_u32_single_thread) {
    nd_atomic_u32 a = ND_ATOMIC_INIT(5);
    uint32_t expected;

    ASSERT_EQ(nd_atomic_u32_load_acquire(&a), UINT32_C(5));

    nd_atomic_u32_store_release(&a, 7);
    ASSERT_EQ(nd_atomic_u32_load_acquire(&a), UINT32_C(7));

    /* fetch_add returns the previous value. */
    ASSERT_EQ(nd_atomic_u32_fetch_add(&a, 3), UINT32_C(7));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&a), UINT32_C(10));

    /* A successful exchange stores the new value and leaves *expected alone. */
    expected = 10;
    ASSERT_TRUE(nd_atomic_u32_compare_exchange(&a, &expected, 20));
    ASSERT_EQ(expected, UINT32_C(10));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&a), UINT32_C(20));

    /* A failed one keeps the value and reports it through *expected. */
    expected = 1;
    ASSERT_FALSE(nd_atomic_u32_compare_exchange(&a, &expected, 30));
    ASSERT_EQ(expected, UINT32_C(20));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&a), UINT32_C(20));

    /* Unsigned wrap-around. */
    nd_atomic_u32_store_release(&a, UINT32_MAX);
    ASSERT_EQ(nd_atomic_u32_fetch_add(&a, 2), UINT32_MAX);
    ASSERT_EQ(nd_atomic_u32_load_acquire(&a), UINT32_C(1));
}

UTEST(platform, atomic_u64_single_thread) {
    nd_atomic_u64 a = ND_ATOMIC_INIT(5);
    uint64_t expected;

    ASSERT_EQ(nd_atomic_u64_load_acquire(&a), UINT64_C(5));

    /* A value that does not fit in 32 bits. */
    nd_atomic_u64_store_release(&a, UINT64_C(0x123456789A));
    ASSERT_EQ(nd_atomic_u64_load_acquire(&a), UINT64_C(0x123456789A));

    ASSERT_EQ(nd_atomic_u64_fetch_add(&a, UINT64_C(0x100000000)), UINT64_C(0x123456789A));
    ASSERT_EQ(nd_atomic_u64_load_acquire(&a), UINT64_C(0x133456789A));

    expected = UINT64_C(0x133456789A);
    ASSERT_TRUE(nd_atomic_u64_compare_exchange(&a, &expected, UINT64_C(77)));
    ASSERT_EQ(expected, UINT64_C(0x133456789A));
    ASSERT_EQ(nd_atomic_u64_load_acquire(&a), UINT64_C(77));

    expected = 1;
    ASSERT_FALSE(nd_atomic_u64_compare_exchange(&a, &expected, UINT64_C(88)));
    ASSERT_EQ(expected, UINT64_C(77));
    ASSERT_EQ(nd_atomic_u64_load_acquire(&a), UINT64_C(77));

    nd_atomic_u64_store_release(&a, UINT64_MAX);
    ASSERT_EQ(nd_atomic_u64_fetch_add(&a, 2), UINT64_MAX);
    ASSERT_EQ(nd_atomic_u64_load_acquire(&a), UINT64_C(1));
}

UTEST(platform, atomic_ptr_single_thread) {
    int first = 1;
    int second = 2;
    nd_atomic_ptr a = ND_ATOMIC_INIT(NULL);
    void *expected;

    ASSERT_TRUE(nd_atomic_ptr_load_acquire(&a) == NULL);

    nd_atomic_ptr_store_release(&a, &first);
    ASSERT_TRUE(nd_atomic_ptr_load_acquire(&a) == &first);

    expected = &first;
    ASSERT_TRUE(nd_atomic_ptr_compare_exchange(&a, &expected, &second));
    ASSERT_TRUE(expected == &first);
    ASSERT_TRUE(nd_atomic_ptr_load_acquire(&a) == &second);

    expected = &first;
    ASSERT_FALSE(nd_atomic_ptr_compare_exchange(&a, &expected, NULL));
    ASSERT_TRUE(expected == &second);
    ASSERT_TRUE(nd_atomic_ptr_load_acquire(&a) == &second);
}

typedef struct nd_test_counters {
    nd_atomic_u32 narrow;
    nd_atomic_u64 wide;
} nd_test_counters;

static void nd_test_count_worker(void *arg) {
    nd_test_counters *c = (nd_test_counters *)arg;
    uint32_t i;

    for (i = 0; i < ND_TEST_ITERATIONS; i++) {
        (void)nd_atomic_u32_fetch_add(&c->narrow, 1);
        (void)nd_atomic_u64_fetch_add(&c->wide, 2);
    }
}

UTEST(platform, atomic_fetch_add_four_threads) {
    nd_test_counters c = {ND_ATOMIC_INIT(0), ND_ATOMIC_INIT(0)};

    ASSERT_TRUE(nd_test_run_threads(nd_test_count_worker, &c, ND_TEST_THREADS));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&c.narrow), ND_TEST_THREADS * ND_TEST_ITERATIONS);
    ASSERT_EQ(nd_atomic_u64_load_acquire(&c.wide),
              UINT64_C(2) * ND_TEST_THREADS * ND_TEST_ITERATIONS);
}

/* ------------------------------------------------------------------------------------------ */
/* Mutex.                                                                                     */
/* ------------------------------------------------------------------------------------------ */

typedef struct nd_test_locked {
    nd_mutex lock;
    uint64_t counter ND_GUARDED_BY(lock);
} nd_test_locked;

static void nd_test_locked_worker(void *arg) {
    nd_test_locked *c = (nd_test_locked *)arg;
    uint32_t i;

    for (i = 0; i < ND_TEST_ITERATIONS; i++) {
        nd_mutex_lock(&c->lock);
        c->counter++;
        nd_mutex_unlock(&c->lock);
    }
}

UTEST(platform, mutex_protects_a_counter) {
    nd_test_locked c = {ND_MUTEX_INIT, 0};
    uint64_t total;

    ASSERT_TRUE(nd_test_run_threads(nd_test_locked_worker, &c, ND_TEST_THREADS));
    nd_mutex_lock(&c.lock);
    total = c.counter;
    nd_mutex_unlock(&c.lock);
    nd_mutex_destroy(&c.lock);
    ASSERT_EQ(total, (uint64_t)ND_TEST_THREADS * ND_TEST_ITERATIONS);
}

UTEST(platform, mutex_init_lock_unlock_destroy) {
    nd_mutex m;

    ASSERT_TRUE(nd_mutex_init(&m));
    nd_mutex_lock(&m);
    nd_mutex_unlock(&m);
    /* A second round: unlocking must leave it usable. */
    nd_mutex_lock(&m);
    nd_mutex_unlock(&m);
    nd_mutex_destroy(&m);
}

/* ------------------------------------------------------------------------------------------ */
/* One-time initialisation.                                                                   */
/* ------------------------------------------------------------------------------------------ */

static nd_once nd_test_once = ND_ONCE_INIT;
static nd_atomic_u32 nd_test_once_runs = ND_ATOMIC_INIT(0);
static nd_atomic_u32 nd_test_once_problems = ND_ATOMIC_INIT(0);

static void nd_test_once_body(void) {
    volatile uint32_t spin;

    /* Keep the body busy for a while so that the other threads really wait for it. */
    for (spin = 0; spin < 200000u; spin++) {
    }
    (void)nd_atomic_u32_fetch_add(&nd_test_once_runs, 1);
}

static void nd_test_once_worker(void *arg) {
    (void)arg;
    if (!nd_once_run(&nd_test_once, nd_test_once_body)) {
        (void)nd_atomic_u32_fetch_add(&nd_test_once_problems, 1);
    }
    /* Every caller comes back only after the body has finished. */
    if (nd_atomic_u32_load_acquire(&nd_test_once_runs) != 1) {
        (void)nd_atomic_u32_fetch_add(&nd_test_once_problems, 1);
    }
}

UTEST(platform, once_runs_exactly_once_under_four_threads) {
    ASSERT_TRUE(nd_test_run_threads(nd_test_once_worker, NULL, ND_TEST_THREADS));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&nd_test_once_runs), UINT32_C(1));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&nd_test_once_problems), UINT32_C(0));

    /* Later calls do nothing. */
    ASSERT_TRUE(nd_once_run(&nd_test_once, nd_test_once_body));
    ASSERT_EQ(nd_atomic_u32_load_acquire(&nd_test_once_runs), UINT32_C(1));
}

/* ------------------------------------------------------------------------------------------ */
/* Aligned allocation.                                                                        */
/* ------------------------------------------------------------------------------------------ */

UTEST(platform, aligned_alloc_alignments) {
    static const size_t aligns[] = {16, 64, 4096};
    static const size_t sizes[] = {1, 63, 64, 100, 4096, 10007};
    size_t a;
    size_t s;

    for (a = 0; a < sizeof aligns / sizeof aligns[0]; a++) {
        for (s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
            unsigned char *p = (unsigned char *)nd_platform_aligned_alloc(sizes[s], aligns[a]);
            size_t i;
            size_t wrong = 0;

            ASSERT_TRUE(p != NULL);
            EXPECT_EQ((uintptr_t)p % aligns[a], (uintptr_t)0);

            /* Write every byte, then read them all back. */
            for (i = 0; i < sizes[s]; i++) {
                p[i] = (unsigned char)(i * 7u + 1u);
            }
            for (i = 0; i < sizes[s]; i++) {
                if (p[i] != (unsigned char)(i * 7u + 1u)) {
                    wrong++;
                }
            }
            EXPECT_EQ(wrong, (size_t)0);
            nd_platform_aligned_free(p);
        }
    }
}

/* True when the allocator refuses the request (a block that it did hand out is released). */
static bool nd_test_alloc_is_refused(size_t size, size_t align) {
    void *p = nd_platform_aligned_alloc(size, align);

    if (p != NULL) {
        nd_platform_aligned_free(p);
        return false;
    }
    return true;
}

UTEST(platform, aligned_alloc_edge_cases) {
    void *p;

    /* Freeing a null pointer is allowed. */
    nd_platform_aligned_free(NULL);

    /* Size 0 is treated as 1: a distinct, usable pointer comes back. */
    p = nd_platform_aligned_alloc(0, 64);
    ASSERT_TRUE(p != NULL);
    EXPECT_EQ((uintptr_t)p % 64u, (uintptr_t)0);
    nd_platform_aligned_free(p);

    /* Alignments that are not a power of two, or below the pointer size, are rejected. */
    ASSERT_TRUE(nd_test_alloc_is_refused(16, 0));
    ASSERT_TRUE(nd_test_alloc_is_refused(16, 1));
    ASSERT_TRUE(nd_test_alloc_is_refused(16, sizeof(void *) / 2));
    ASSERT_TRUE(nd_test_alloc_is_refused(16, 24));
    ASSERT_TRUE(nd_test_alloc_is_refused(16, 4096 + 64));
}

/* ------------------------------------------------------------------------------------------ */
/* Floating-point control register.                                                           */
/* ------------------------------------------------------------------------------------------ */

UTEST(platform, fpcsr_round_trip) {
    uint64_t original = nd_fpcsr_get();
    uint64_t during;
    uint64_t after;

    nd_fpcsr_set(original | ND_FPCSR_FTZ | ND_FPCSR_DAZ);
    during = nd_fpcsr_get();
    nd_fpcsr_set(original);
    after = nd_fpcsr_get();

    /* Valgrind keeps only the rounding mode of the register, so the bits cannot be read back. */
    if (ND_VALGRIND_RUNNING()) {
        UTEST_SKIP("the control register is emulated under Valgrind");
    }
    ASSERT_TRUE((during & ND_FPCSR_FTZ) != 0);
    ASSERT_TRUE((during & ND_FPCSR_DAZ) != 0);
    /* The restore brings the two bits back (the exception flags below them may have moved). */
    ASSERT_EQ(after & (ND_FPCSR_FTZ | ND_FPCSR_DAZ), original & (ND_FPCSR_FTZ | ND_FPCSR_DAZ));
}

/* ------------------------------------------------------------------------------------------ */
/* Debug thread token.                                                                        */
/* ------------------------------------------------------------------------------------------ */

#if ND_DEBUG

typedef struct nd_test_token {
    uintptr_t first;
    uintptr_t second;
} nd_test_token;

static void nd_test_token_worker(void *arg) {
    nd_test_token *t = (nd_test_token *)arg;

    t->first = nd_platform_thread_token();
    t->second = nd_platform_thread_token();
}

UTEST(platform, thread_token_differs_between_threads_and_is_stable) {
    nd_test_token worker = {0, 0};
    uintptr_t mine = nd_platform_thread_token();

    ASSERT_TRUE(mine != 0);
    ASSERT_EQ(nd_platform_thread_token(), mine);

    /* The worker runs while this thread is alive, so the two cannot share storage. */
    ASSERT_TRUE(nd_test_run_threads(nd_test_token_worker, &worker, 1));
    ASSERT_TRUE(worker.first != 0);
    ASSERT_EQ(worker.first, worker.second);
    ASSERT_TRUE(worker.first != mine);
    ASSERT_EQ(nd_platform_thread_token(), mine);
}

#endif

/* ------------------------------------------------------------------------------------------ */
/* CPUID primitives (x86-64).                                                                 */
/* ------------------------------------------------------------------------------------------ */

#if ND_ARCH_X86_64

UTEST(platform, cpuid_vendor_string_is_printable) {
    uint32_t regs[4] = {0, 0, 0, 0};
    unsigned char vendor[12];
    size_t i;

    nd_cpuid(0, 0, regs);
    /* The vendor string is EBX, EDX, ECX in that order, four bytes each, least significant first. */
    for (i = 0; i < 4; i++) {
        vendor[i] = (unsigned char)((regs[1] >> (8 * i)) & 0xFFu);
        vendor[4 + i] = (unsigned char)((regs[3] >> (8 * i)) & 0xFFu);
        vendor[8 + i] = (unsigned char)((regs[2] >> (8 * i)) & 0xFFu);
    }
    for (i = 0; i < sizeof vendor; i++) {
        EXPECT_TRUE(vendor[i] >= 0x20 && vendor[i] <= 0x7E);
    }
    /* Leaf 1 (feature bits) exists on every x86-64 processor. */
    EXPECT_TRUE(regs[0] >= 1);
}

UTEST(platform, xgetbv_reports_x87_state_when_xsave_is_enabled) {
    uint32_t regs[4] = {0, 0, 0, 0};
    uint64_t xcr0;

    nd_cpuid(1, 0, regs);
    xcr0 = nd_xgetbv(0);
    if ((regs[2] & (UINT32_C(1) << 27)) == 0) {
        /* No OSXSAVE: the primitive must not touch XGETBV and reports 0. */
        ASSERT_EQ(xcr0, UINT64_C(0));
    } else {
        /* XCR0 bit 0 (x87 state) is always set once the OS uses XSAVE. */
        ASSERT_TRUE((xcr0 & 1u) != 0);
    }
}

#endif
