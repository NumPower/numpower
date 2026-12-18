/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#warnings
 * References: utest.h unit-test framework (tests/c/third_party/utest)
 */

/*
 * Checks of the portability headers: nd_common.h (with nd_annot.h and nd_sanitize.h) and nd_fp.h.
 * The program entry point comes from nd_test_main.c. In debug builds the program must be linked
 * with the runtime core, which defines nd_assert_fail and nd_panic.
 */

/* A test source may use the C allocator, so the raw-allocation ban is off here. */
#define ND_ALLOW_RAW_ALLOC 1

/* Each header twice: the second inclusion must change nothing. */
#include "../../src/core/nd_common.h"
#include "../../src/core/nd_common.h"
#include "../../src/core/nd_fp.h"
#include "../../src/core/nd_fp.h"

#include "third_party/utest/utest.h"

/* ------------------------------------------------------------------------------------------ */
/* Compile-time checks: every flag is 0 or 1.                                                 */
/* ------------------------------------------------------------------------------------------ */

#define ND_TEST_IS_FLAG(x) ND_STATIC_ASSERT((x) == 0 || (x) == 1, #x " must be 0 or 1")

ND_TEST_IS_FLAG(ND_CC_MSVC);
ND_TEST_IS_FLAG(ND_CC_CLANG);
ND_TEST_IS_FLAG(ND_CC_CLANG_CL);
ND_TEST_IS_FLAG(ND_CC_APPLE_CLANG);
ND_TEST_IS_FLAG(ND_CC_GCC);
ND_TEST_IS_FLAG(ND_ARCH_X86_64);
ND_TEST_IS_FLAG(ND_ARCH_AARCH64);
ND_TEST_IS_FLAG(ND_OS_WINDOWS);
ND_TEST_IS_FLAG(ND_OS_LINUX);
ND_TEST_IS_FLAG(ND_OS_MACOS);
ND_TEST_IS_FLAG(ND_DEBUG);
ND_TEST_IS_FLAG(ND_ANALYSIS);
ND_TEST_IS_FLAG(ND_HARDENED);
ND_TEST_IS_FLAG(ND_FAULT_INJECTION);
ND_TEST_IS_FLAG(ND_VALGRIND);
ND_TEST_IS_FLAG(ND_HAVE_ISA_X86_64_V2);
ND_TEST_IS_FLAG(ND_HAVE_ISA_X86_64_V3);
ND_TEST_IS_FLAG(ND_HAVE_ISA_X86_64_V4);
ND_TEST_IS_FLAG(ND_HAVE_ISA_AARCH64);
ND_TEST_IS_FLAG(ND_HAVE_ATTR_MALLOC_DEALLOC);
ND_TEST_IS_FLAG(ND_HAVE_TSA_C_MEMBERS);
ND_TEST_IS_FLAG(ND_APPLE_CLANG_HAS_MALLOC_DEALLOC);
ND_TEST_IS_FLAG(ND_ALLOW_RAW_ALLOC);
ND_TEST_IS_FLAG(ND_UNDER_ASAN);
ND_TEST_IS_FLAG(ND_UNDER_MSAN);
ND_TEST_IS_FLAG(ND_UNDER_TSAN);
ND_TEST_IS_FLAG(ND_COMMON_DETECTED);

/* Exactly one compiler family, one operating system, one architecture. */
ND_STATIC_ASSERT(ND_CC_MSVC + ND_CC_CLANG + ND_CC_GCC == 1, "exactly one compiler family");
ND_STATIC_ASSERT(!ND_CC_CLANG_CL || ND_CC_CLANG, "clang-cl is clang");
ND_STATIC_ASSERT(!ND_CC_APPLE_CLANG || ND_CC_CLANG, "Apple clang is clang");
ND_STATIC_ASSERT(ND_OS_WINDOWS + ND_OS_LINUX + ND_OS_MACOS == 1, "exactly one operating system");
ND_STATIC_ASSERT(ND_ARCH_X86_64 + ND_ARCH_AARCH64 == 1, "exactly one architecture");

/* The flags are usable in the preprocessor, and the probe wrappers are 0 for unknown names. */
#if ND_HAS_ATTRIBUTE(__nd_no_such_attribute__) || ND_HAS_BUILTIN(__nd_no_such_builtin) || \
    ND_HAS_FEATURE(nd_no_such_feature)
#error "the probe wrappers must expand to 0 for names the compiler does not know"
#endif

#if ND_HAS_ATTRIBUTE(__unused__)
enum { nd_test_has_unused_attr = 1 };
#else
enum { nd_test_has_unused_attr = 0 };
#endif

#if ND_HAS_BUILTIN(__builtin_expect)
enum { nd_test_has_expect = 1 };
#else
enum { nd_test_has_expect = 0 };
#endif

/* ------------------------------------------------------------------------------------------ */
/* Dummy allocator and deallocator pair that carries every annotation.                        */
/* ------------------------------------------------------------------------------------------ */

static unsigned char nd_test_slot[4];
static int nd_test_live;

/*
 * The dummy pair is wrapped around the C allocator, so it must stay out of line and unclonable:
 * once GCC inlines the allocator, or calls a constant-propagated clone of it that has lost the
 * deallocator pairing, it sees malloc paired with the dummy deallocator and reports a mismatch.
 */
#if ND_CC_MSVC
#define ND_TEST_NOINLINE __declspec(noinline)
#elif ND_HAS_ATTRIBUTE(__noclone__)
#define ND_TEST_NOINLINE __attribute__((__noinline__, __noclone__))
#else
#define ND_TEST_NOINLINE __attribute__((__noinline__))
#endif

/*
 * The deallocator is defined (so declared) first: GCC requires that for the malloc attribute.
 * Annotations sit on the definitions themselves because cl rejects a definition whose
 * annotations differ from its declaration (warning C28251).
 */
static ND_TEST_NOINLINE ND_DEALLOCATES(1) void nd_test_release(ND_FREED void *p) {
    if (p != NULL) {
        nd_test_live--;
    }
    free(p);
}

static ND_TEST_NOINLINE ND_NODISCARD ND_ALLOCATES(nd_test_release, 1)
void *nd_test_acquire(size_t n) {
    void *p = malloc(n);

    if (p != NULL) {
        nd_test_live++;
    }
    return p;
}
/* A result that must be checked, and that a caller may drop on purpose with ND_IGNORE. */
static ND_NODISCARD int nd_test_checked(int v) {
    return v + 1;
}

/* A pointer that is never null. */
static ND_RETAIN const unsigned char *nd_test_first_slot(void) {
    return nd_test_slot;
}

/* A byte allocator on the C allocator (allowed in this file). */
static ND_RAW_ALLOC(1) void *nd_test_bytes(size_t n) {
    return malloc(n);
}

/* Parameter directions. */
static void nd_test_copy(ND_IN const int *src, ND_OUT int *dst, ND_INOUT int *acc) {
    *dst = *src;
    *acc += *src;
}

/* Thread-safety annotations. Declarations only: nothing here takes a lock. */
struct ND_CAPABILITY("mutex") nd_test_mutex {
    int locked;
};
extern struct nd_test_mutex nd_test_mutex_obj;
extern int nd_test_guarded_value ND_GUARDED_BY(nd_test_mutex_obj);
void nd_test_mutex_take(void) ND_ACQUIRE(nd_test_mutex_obj);
void nd_test_mutex_drop(void) ND_RELEASE(nd_test_mutex_obj);

/* Flexible array member with a count field. cl warns about every flexible array member. */
#if ND_CC_MSVC
#pragma warning(push)
#pragma warning(disable : 4200)
#endif
struct nd_test_vec {
    size_t n;
    int data[] ND_COUNTED_BY(n);
};
#if ND_CC_MSVC
#pragma warning(pop)
#endif
ND_STATIC_ASSERT(sizeof(struct nd_test_vec) >= sizeof(size_t), "count field is part of the struct");

/* A function that opts out of one sanitizer. */
static ND_NO_SANITIZE("undefined") int nd_test_wrapping_add(int a, int b) {
    return (int)((unsigned)a + (unsigned)b);
}

/* ------------------------------------------------------------------------------------------ */
/* Tests.                                                                                     */
/* ------------------------------------------------------------------------------------------ */

UTEST(headers, flags_are_zero_or_one) {
    ASSERT_TRUE(ND_CC_MSVC == 0 || ND_CC_MSVC == 1);
    ASSERT_TRUE(ND_CC_CLANG == 0 || ND_CC_CLANG == 1);
    ASSERT_TRUE(ND_CC_CLANG_CL == 0 || ND_CC_CLANG_CL == 1);
    ASSERT_TRUE(ND_CC_APPLE_CLANG == 0 || ND_CC_APPLE_CLANG == 1);
    ASSERT_TRUE(ND_CC_GCC == 0 || ND_CC_GCC == 1);
    ASSERT_TRUE(ND_ARCH_X86_64 == 0 || ND_ARCH_X86_64 == 1);
    ASSERT_TRUE(ND_ARCH_AARCH64 == 0 || ND_ARCH_AARCH64 == 1);
    ASSERT_TRUE(ND_OS_WINDOWS == 0 || ND_OS_WINDOWS == 1);
    ASSERT_TRUE(ND_OS_LINUX == 0 || ND_OS_LINUX == 1);
    ASSERT_TRUE(ND_OS_MACOS == 0 || ND_OS_MACOS == 1);
    ASSERT_TRUE(ND_DEBUG == 0 || ND_DEBUG == 1);
    ASSERT_TRUE(ND_ANALYSIS == 0 || ND_ANALYSIS == 1);
    ASSERT_TRUE(ND_HARDENED == 0 || ND_HARDENED == 1);
    ASSERT_TRUE(ND_FAULT_INJECTION == 0 || ND_FAULT_INJECTION == 1);
    ASSERT_TRUE(ND_VALGRIND == 0 || ND_VALGRIND == 1);
    ASSERT_TRUE(ND_HAVE_ISA_X86_64_V2 == 0 || ND_HAVE_ISA_X86_64_V2 == 1);
    ASSERT_TRUE(ND_HAVE_ISA_X86_64_V3 == 0 || ND_HAVE_ISA_X86_64_V3 == 1);
    ASSERT_TRUE(ND_HAVE_ISA_X86_64_V4 == 0 || ND_HAVE_ISA_X86_64_V4 == 1);
    ASSERT_TRUE(ND_HAVE_ISA_AARCH64 == 0 || ND_HAVE_ISA_AARCH64 == 1);
    ASSERT_TRUE(ND_HAVE_ATTR_MALLOC_DEALLOC == 0 || ND_HAVE_ATTR_MALLOC_DEALLOC == 1);
    ASSERT_TRUE(ND_HAVE_TSA_C_MEMBERS == 0 || ND_HAVE_TSA_C_MEMBERS == 1);
    ASSERT_TRUE(ND_APPLE_CLANG_HAS_MALLOC_DEALLOC == 0 || ND_APPLE_CLANG_HAS_MALLOC_DEALLOC == 1);
    ASSERT_TRUE(ND_UNDER_ASAN == 0 || ND_UNDER_ASAN == 1);
    ASSERT_TRUE(ND_UNDER_MSAN == 0 || ND_UNDER_MSAN == 1);
    ASSERT_TRUE(ND_UNDER_TSAN == 0 || ND_UNDER_TSAN == 1);
    ASSERT_EQ(ND_ALLOW_RAW_ALLOC, 1);
    ASSERT_EQ(ND_COMMON_DETECTED, 1);
}

UTEST(headers, probe_wrappers) {
    ASSERT_EQ(nd_test_has_unused_attr, ND_CC_GCC || ND_CC_CLANG);
    ASSERT_EQ(nd_test_has_expect, ND_CC_GCC || ND_CC_CLANG);
}

UTEST(headers, assert_follows_build_mode) {
    int evaluated = 0;
    /* The condition holds, so no build mode may stop here. */
    ND_ASSERT(++evaluated > 0);
#if ND_ANALYSIS || ND_DEBUG
    ASSERT_EQ(evaluated, 1);
#else
    /* Release builds do not evaluate the condition. */
    ASSERT_EQ(evaluated, 0);
#endif
    /* It is an expression of type void. */
    (void)(ND_ASSERT(evaluated >= 0));
}

UTEST(headers, likely_and_unlikely_keep_the_value) {
    volatile int v = 7;
    ASSERT_EQ(ND_LIKELY(v == 7), 1);
    ASSERT_EQ(ND_UNLIKELY(v == 7), 1);
    ASSERT_EQ(ND_LIKELY(v == 8), 0);
    ASSERT_EQ(ND_UNLIKELY(v == 8), 0);
}

UTEST(headers, annotated_allocator_pair) {
    void *p = nd_test_acquire(8);
    /* Non-fatal checks only between acquire and release, so no path skips the release. */
    EXPECT_TRUE(p != NULL);
    EXPECT_EQ(nd_test_live, 1);
    nd_test_release(p);
    ASSERT_EQ(nd_test_live, 0);
}

UTEST(headers, annotation_macros_in_use) {
    int a = 5;
    int b = 0;
    int acc = 1;
    unsigned char *bytes;
    ND_NOINIT int scratch;

    ND_IGNORE(nd_test_checked(1));
    ASSERT_EQ(nd_test_checked(1), 2);

    ASSERT_TRUE(nd_test_first_slot() == nd_test_slot);

    bytes = (unsigned char *)nd_test_bytes(8);
    ASSERT_TRUE(bytes != NULL);
    bytes[0] = 1;
    free(bytes);

    nd_test_copy(&a, &b, &acc);
    ASSERT_EQ(b, 5);
    ASSERT_EQ(acc, 6);

    scratch = 3;
    ASSERT_EQ(scratch, 3);

    ASSERT_EQ(nd_test_wrapping_add(1, 2), 3);
    ASSERT_EQ(sizeof(struct nd_test_mutex), sizeof(int));
}

UTEST(headers, sanitizer_helpers) {
    unsigned char buf[16] = {0};

    ND_ASAN_POISON(buf, sizeof buf);
    ND_ASAN_UNPOISON(buf, sizeof buf);
    ND_MSAN_UNPOISON(buf, sizeof buf);
    ND_VALGRIND_MAKE_NOACCESS(buf, sizeof buf);
    ND_VALGRIND_MAKE_DEFINED(buf, sizeof buf);
    ND_VALGRIND_MAKE_UNDEFINED(buf, sizeof buf);
    ND_VALGRIND_MAKE_DEFINED(buf, sizeof buf);
    buf[0] = 1;
    ASSERT_EQ(buf[0], 1);
    /* the alloc/free-like pair runs last: after FREE_LIKE, Valgrind treats buf as freed */
    ND_VALGRIND_ALLOC_LIKE(buf, sizeof buf, 0, 0);
    ND_VALGRIND_FREE_LIKE(buf, 0);
    ND_VALGRIND_MAKE_DEFINED(buf, sizeof buf);
#if !ND_VALGRIND
    ASSERT_EQ(ND_VALGRIND_RUNNING(), 0);
#endif
}

UTEST(headers, fp_policy) {
    /*
     * a*a is 1 + 2^-29 + 2^-60. Rounded to double it loses the last term, so adding
     * c = -(1 + 2^-29) gives exactly 0. A fused multiply-add keeps the term and would give
     * 2^-60.
     * The volatile operands stop the compiler from folding the expression.
     */
    volatile double a = 1.0 + 0x1p-30;
    volatile double c = -(1.0 + 0x1p-29);
    double r = a * a + c;
    uint64_t bits;

    memcpy(&bits, &r, sizeof bits);
    ASSERT_EQ(bits, UINT64_C(0));
    ASSERT_EQ(FLT_EVAL_METHOD, 0);
}
