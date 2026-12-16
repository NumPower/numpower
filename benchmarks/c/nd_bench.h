/* SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: benchmarks/README.md
 * References: Intel 64 and IA-32 Architectures Software Developer's Manual, Vol. 2 (CPUID, XGETBV);
 *             Arm Architecture Reference Manual (ID registers, exposed through Linux HWCAP and macOS sysctl)
 *
 * nd_bench: a small C11 micro-benchmark harness used to calibrate the P0 baseline machines.
 *
 *   - monotonic high-resolution timer (QueryPerformanceCounter, clock_gettime, mach_absolute_time)
 *   - per-sample repetition count chosen automatically, warm-up, min-of-N and median reporting
 *   - optional thread pinning to one (performance) core
 *   - GB/s and Gelem/s derived from the fastest sample
 *   - machine description (CPU brand, core counts, cache sizes, ISA flags)
 *   - a tiny streaming JSON writer for result files
 *
 * The harness never stores host names, user names or other personal data: the machine id is
 * "<os>-<arch>-<cpu model slug>".
 */
#ifndef ND_BENCH_H
#define ND_BENCH_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  define ND_BENCH_RESTRICT __restrict
#else
#  define ND_BENCH_RESTRICT restrict
#endif

/* ------------------------------------------------------------------------------------------ */
/* Timer                                                                                       */
/* ------------------------------------------------------------------------------------------ */

/* Monotonic time in nanoseconds since an arbitrary origin. */
uint64_t    nd_bench_now_ns(void);
/* Length of one tick of the underlying clock, in nanoseconds. */
double      nd_bench_timer_resolution_ns(void);
/* Name of the clock source, e.g. "QueryPerformanceCounter". */
const char *nd_bench_timer_name(void);

/* ------------------------------------------------------------------------------------------ */
/* Optimizer barrier and memory                                                                */
/* ------------------------------------------------------------------------------------------ */

/* Out-of-line call that the compiler must assume reads and writes *p, so a benchmark body's
 * stores cannot be removed or merged across iterations. */
void  nd_bench_clobber(const void *p);

/* Aligned allocation (align must be a power of two). Returns NULL on failure. */
void *nd_bench_alloc(size_t bytes, size_t align);
void  nd_bench_free(void *p);

/* ------------------------------------------------------------------------------------------ */
/* Thread pinning                                                                              */
/* ------------------------------------------------------------------------------------------ */

/* A logical CPU suited for single-threaded measurement: a core of the highest performance class
 * that does not share a physical core with logical CPU 0 (which usually takes more interrupts).
 * Returns -1 when the platform offers no pinning. */
int nd_bench_pick_cpu(void);

/* Pin the calling thread to one logical CPU. Returns 0 on success, -1 otherwise; a short
 * explanation is written to note in both cases. */
int nd_bench_pin_current_thread(int cpu, char *note, size_t note_len);

/* ------------------------------------------------------------------------------------------ */
/* Measurement                                                                                 */
/* ------------------------------------------------------------------------------------------ */

/* A benchmark body runs the measured operation `iters` times. */
typedef void (*nd_bench_body)(void *ctx, int64_t iters);

typedef struct nd_bench_cfg {
    int      samples;          /* timed samples (upper bound) */
    int      min_samples;      /* samples always taken, even past the time budget */
    int      warmup;           /* untimed single calls before calibration */
    uint64_t target_sample_ns; /* each sample repeats the body until it lasts at least this long */
    uint64_t budget_ns;        /* stop sampling once this much timed work has been done */
} nd_bench_cfg;

void nd_bench_cfg_default(nd_bench_cfg *cfg);

typedef struct nd_bench_stat {
    int64_t inner;     /* body iterations per sample */
    int     samples;   /* samples actually taken */
    double  min_ns;    /* fastest sample, per iteration */
    double  median_ns; /* median sample, per iteration */
    double  mean_ns;
    double  max_ns;
} nd_bench_stat;

/* Runs warm-up, picks the per-sample iteration count, takes the samples and fills *out.
 * Returns 0 on success, -1 if the sample buffer could not be allocated. */
int nd_bench_measure(nd_bench_body body, void *ctx, const nd_bench_cfg *cfg, nd_bench_stat *out);

/* Rates from a per-iteration time: 1 GB/s = 1e9 bytes per second, 1 Gelem/s = 1e9 elements. */
double nd_bench_gbps(double bytes, double ns);
double nd_bench_gelems(double elems, double ns);

/* ------------------------------------------------------------------------------------------ */
/* JSON writer (pretty-printed, keys and strings escaped; NaN and infinities become null)      */
/* ------------------------------------------------------------------------------------------ */

#define ND_JSON_MAX_DEPTH 32

typedef struct nd_json {
    FILE *f;
    int   depth;
    int   first[ND_JSON_MAX_DEPTH];
} nd_json;

void nd_json_init(nd_json *j, FILE *f);
/* key is NULL for array elements and for the top-level value. */
void nd_json_begin_object(nd_json *j, const char *key);
void nd_json_end_object(nd_json *j);
void nd_json_begin_array(nd_json *j, const char *key);
void nd_json_end_array(nd_json *j);
void nd_json_str(nd_json *j, const char *key, const char *val);
void nd_json_num(nd_json *j, const char *key, double val);
void nd_json_int(nd_json *j, const char *key, int64_t val);
void nd_json_bool(nd_json *j, const char *key, int val);
void nd_json_null(nd_json *j, const char *key);
/* Ends the document with a newline. */
void nd_json_finish(nd_json *j);

/* ------------------------------------------------------------------------------------------ */
/* Machine description                                                                         */
/* ------------------------------------------------------------------------------------------ */

typedef enum nd_isa_id {
    /* x86-64 (each flag means: the CPU reports it and the OS enables the register state) */
    ND_ISA_SSE42 = 0,
    ND_ISA_POPCNT,
    ND_ISA_AVX,
    ND_ISA_AVX2,
    ND_ISA_FMA,
    ND_ISA_F16C,
    ND_ISA_BMI2,
    ND_ISA_AVX_VNNI,
    ND_ISA_AVX512F,
    ND_ISA_AVX512BW,
    ND_ISA_AVX512DQ,
    ND_ISA_AVX512VL,
    ND_ISA_AVX512_VNNI,
    ND_ISA_AVX512_BF16,
    ND_ISA_AVX512_FP16,
    ND_ISA_AMX_TILE,
    ND_ISA_AMX_INT8,
    ND_ISA_AMX_BF16,
    /* ARM64 */
    ND_ISA_NEON,
    ND_ISA_FP16,      /* scalar and vector half-precision arithmetic */
    ND_ISA_DOTPROD,
    ND_ISA_I8MM,
    ND_ISA_BF16,
    ND_ISA_SVE,
    ND_ISA_SVE2,
    ND_ISA_SME,
    ND_ISA_COUNT
} nd_isa_id;

const char *nd_isa_name(int id);

typedef struct nd_bench_machine {
    char    os[16];            /* windows | linux | macos | other */
    char    arch[16];          /* x64 | arm64 | other */
    char    cpu_brand[128];
    char    cpu_slug[96];
    char    machine_id[128];   /* "<os>-<arch>-<cpu_slug>" */
    char    compiler[96];      /* e.g. "clang 18.1.8" */
    char    compiler_tag[32];  /* e.g. "clang18", used in result file names */
    int     logical_cpus;      /* 0 = unknown */
    int     physical_cores;
    int     perf_cores;        /* hybrid CPUs only; 0 = unknown or not hybrid */
    int     efficiency_cores;
    int     cache_ref_cpu;     /* logical CPU whose caches are described (the pinning choice) */
    int64_t l1d_bytes;         /* size of one cache instance serving cache_ref_cpu; 0 = unknown */
    int64_t l1i_bytes;
    int64_t l2_bytes;
    int64_t l3_bytes;
    int     l2_instances;      /* 0 = unknown */
    int     l3_instances;
    int     sve_vector_bytes;  /* 0 = no SVE or unknown */
    char    isa_source[48];    /* how the flags were obtained, e.g. "cpuid+xgetbv" */
    unsigned char isa[ND_ISA_COUNT];
} nd_bench_machine;

void nd_bench_machine_probe(nd_bench_machine *m);
void nd_bench_machine_json(nd_json *j, const char *key, const nd_bench_machine *m);

/* Lower-case slug of a CPU brand string: trademarks, "CPU", "Processor", "<n>th Gen" and any
 * "@ <clock>" suffix are dropped; other non-alphanumeric runs become '-'. */
void nd_bench_cpu_slug(const char *brand, char *out, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif /* ND_BENCH_H */
