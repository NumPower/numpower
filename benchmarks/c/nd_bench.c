/* SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: benchmarks/README.md
 * References: Microsoft Win32 API documentation (QueryPerformanceCounter, SetThreadAffinityMask,
 *             GetLogicalProcessorInformationEx); POSIX clock_gettime; Apple mach_absolute_time
 *
 * Timer, optimizer barrier, aligned memory, thread pinning, the measurement loop and the JSON
 * writer of the nd_bench harness. The machine probe lives in nd_bench_machine.c.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE 1 /* pthread_setaffinity_np, CPU_SET, clock_gettime, posix_memalign */
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE 1
#endif

#include "nd_bench.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0A00
#  endif
#  include <windows.h>
#  include <malloc.h>
#elif defined(__APPLE__)
#  include <mach/mach_time.h>
#  include <pthread.h>
#  include <pthread/qos.h>
#else
#  include <pthread.h>
#  include <sched.h>
#  include <time.h>
#  include <unistd.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#endif

/* ========================================================================================== */
/* Timer                                                                                       */
/* ========================================================================================== */

#if defined(_WIN32)

static uint64_t nd_qpc_freq(void)
{
    static uint64_t freq; /* written once, same value from every thread */
    if (freq == 0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = (uint64_t)f.QuadPart;
    }
    return freq;
}

uint64_t nd_bench_now_ns(void)
{
    LARGE_INTEGER c;
    uint64_t freq = nd_qpc_freq();
    uint64_t t;
    QueryPerformanceCounter(&c);
    t = (uint64_t)c.QuadPart;
    /* split to avoid overflowing t * 1e9 */
    return (t / freq) * UINT64_C(1000000000) + ((t % freq) * UINT64_C(1000000000)) / freq;
}

double nd_bench_timer_resolution_ns(void)
{
    return 1e9 / (double)nd_qpc_freq();
}

const char *nd_bench_timer_name(void)
{
    return "QueryPerformanceCounter";
}

#elif defined(__APPLE__)

static mach_timebase_info_data_t nd_timebase(void)
{
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0)
        mach_timebase_info(&tb);
    return tb;
}

uint64_t nd_bench_now_ns(void)
{
    mach_timebase_info_data_t tb = nd_timebase();
    uint64_t t = mach_absolute_time();
    return (t / tb.denom) * tb.numer + ((t % tb.denom) * tb.numer) / tb.denom;
}

double nd_bench_timer_resolution_ns(void)
{
    mach_timebase_info_data_t tb = nd_timebase();
    return (double)tb.numer / (double)tb.denom;
}

const char *nd_bench_timer_name(void)
{
    return "mach_absolute_time";
}

#else

#  if defined(CLOCK_MONOTONIC_RAW)
#    define ND_BENCH_CLOCK CLOCK_MONOTONIC_RAW
#    define ND_BENCH_CLOCK_NAME "clock_gettime(CLOCK_MONOTONIC_RAW)"
#  else
#    define ND_BENCH_CLOCK CLOCK_MONOTONIC
#    define ND_BENCH_CLOCK_NAME "clock_gettime(CLOCK_MONOTONIC)"
#  endif

uint64_t nd_bench_now_ns(void)
{
    struct timespec ts;
    clock_gettime(ND_BENCH_CLOCK, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

double nd_bench_timer_resolution_ns(void)
{
    struct timespec ts;
    if (clock_getres(ND_BENCH_CLOCK, &ts) != 0)
        return 0.0;
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

const char *nd_bench_timer_name(void)
{
    return ND_BENCH_CLOCK_NAME;
}

#endif

/* ========================================================================================== */
/* Optimizer barrier and memory                                                                */
/* ========================================================================================== */

static const void *volatile nd_bench_sink;

void nd_bench_clobber(const void *p)
{
    nd_bench_sink = p;
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(p) : "memory");
#elif defined(_MSC_VER)
    _ReadWriteBarrier();
#endif
}

void *nd_bench_alloc(size_t bytes, size_t align)
{
    if (bytes == 0)
        bytes = 1;
#if defined(_WIN32)
    return _aligned_malloc(bytes, align);
#else
    {
        void *p = NULL;
        if (align < sizeof(void *))
            align = sizeof(void *);
        if (posix_memalign(&p, align, bytes) != 0)
            return NULL;
        return p;
    }
#endif
}

void nd_bench_free(void *p)
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* ========================================================================================== */
/* Thread pinning                                                                              */
/* ========================================================================================== */

#if defined(_WIN32)

int nd_bench_pick_cpu(void)
{
    DWORD len = 0;
    unsigned char *buf;
    DWORD off;
    int best_class = -1;
    int pick = -1;
    int pass;

    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len == 0)
        return 0;
    buf = (unsigned char *)malloc(len);
    if (buf == NULL)
        return 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        free(buf);
        return 0;
    }
    /* pass 0 finds the highest efficiency class (higher = faster core), pass 1 picks a core of
     * that class in processor group 0 that does not contain logical CPU 0 */
    for (pass = 0; pass < 2 && pick < 0; ++pass) {
        for (off = 0; off < len;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
            if (info->Relationship == RelationProcessorCore) {
                const PROCESSOR_RELATIONSHIP *pr = &info->Processor;
                int cls = (int)pr->EfficiencyClass;
                if (pass == 0) {
                    if (cls > best_class)
                        best_class = cls;
                } else if (cls == best_class && pr->GroupCount >= 1 && pr->GroupMask[0].Group == 0) {
                    KAFFINITY mask = pr->GroupMask[0].Mask;
                    if ((mask & 1u) == 0 && mask != 0) {
                        int bit = 0;
                        while (((mask >> bit) & 1u) == 0)
                            ++bit;
                        pick = bit;
                        break;
                    }
                }
            }
            if (info->Size == 0)
                break;
            off += info->Size;
        }
    }
    free(buf);
    return pick >= 0 ? pick : 0;
}

int nd_bench_pin_current_thread(int cpu, char *note, size_t note_len)
{
    DWORD_PTR mask;
    if (cpu < 0 || cpu >= (int)(sizeof(DWORD_PTR) * 8)) {
        snprintf(note, note_len, "cpu %d outside processor group 0; not pinned", cpu);
        return -1;
    }
    mask = (DWORD_PTR)1 << cpu;
    if (SetThreadAffinityMask(GetCurrentThread(), mask) == 0) {
        snprintf(note, note_len, "SetThreadAffinityMask failed (error %lu)", (unsigned long)GetLastError());
        return -1;
    }
    snprintf(note, note_len, "SetThreadAffinityMask to logical cpu %d", cpu);
    return 0;
}

#elif defined(__APPLE__)

int nd_bench_pick_cpu(void)
{
    return -1;
}

int nd_bench_pin_current_thread(int cpu, char *note, size_t note_len)
{
    (void)cpu;
    /* macOS has no hard affinity; the highest QoS class keeps the thread on performance cores
     * on Apple silicon in practice */
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0)
        snprintf(note, note_len, "no affinity API on macOS; QoS user-interactive requested");
    else
        snprintf(note, note_len, "no affinity API on macOS; QoS request failed");
    return -1;
}

#elif defined(__linux__)

enum { ND_MAX_CPUS = 1024 };

static int nd_read_small_file(const char *path, char *buf, size_t len)
{
    FILE *f = fopen(path, "r");
    size_t n;
    if (f == NULL)
        return -1;
    n = fread(buf, 1, len - 1, f);
    fclose(f);
    buf[n] = '\0';
    return 0;
}

/* parses a kernel cpu list such as "0-3,8,10-11" into set[0..ND_MAX_CPUS) */
static int nd_parse_cpulist(const char *s, unsigned char *set)
{
    int any = 0;
    while (*s) {
        char *end;
        long a, b;
        while (*s == ',' || *s == ' ' || *s == '\n')
            ++s;
        if (*s < '0' || *s > '9')
            break;
        a = strtol(s, &end, 10);
        b = a;
        s = end;
        if (*s == '-') {
            b = strtol(s + 1, &end, 10);
            s = end;
        }
        for (; a <= b && a < ND_MAX_CPUS; ++a) {
            if (a >= 0) {
                set[a] = 1;
                any = 1;
            }
        }
    }
    return any;
}

int nd_bench_pick_cpu(void)
{
    static unsigned char online[ND_MAX_CPUS], cand[ND_MAX_CPUS], tmp[ND_MAX_CPUS];
    char buf[4096], path[128];
    long cap_max = -1;
    int i;

    memset(online, 0, sizeof online);
    if (nd_read_small_file("/sys/devices/system/cpu/online", buf, sizeof buf) != 0 ||
        !nd_parse_cpulist(buf, online))
        return 0;
    memcpy(cand, online, sizeof cand);

    /* Intel hybrid parts expose their performance cores as the "cpu_core" PMU */
    memset(tmp, 0, sizeof tmp);
    if (nd_read_small_file("/sys/devices/cpu_core/cpus", buf, sizeof buf) == 0 &&
        nd_parse_cpulist(buf, tmp)) {
        for (i = 0; i < ND_MAX_CPUS; ++i)
            cand[i] = (unsigned char)(cand[i] && tmp[i]);
    } else {
        /* heterogeneous ARM systems publish a relative capacity per CPU */
        for (i = 0; i < ND_MAX_CPUS; ++i) {
            if (!cand[i])
                continue;
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
            if (nd_read_small_file(path, buf, sizeof buf) == 0) {
                long cap = strtol(buf, NULL, 10);
                if (cap > cap_max)
                    cap_max = cap;
            }
        }
        if (cap_max > 0) {
            for (i = 0; i < ND_MAX_CPUS; ++i) {
                if (!cand[i])
                    continue;
                snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
                if (nd_read_small_file(path, buf, sizeof buf) == 0 && strtol(buf, NULL, 10) != cap_max)
                    cand[i] = 0;
            }
        }
    }

    /* avoid the physical core that hosts logical CPU 0 */
    memset(tmp, 0, sizeof tmp);
    if (nd_read_small_file("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", buf, sizeof buf) == 0)
        nd_parse_cpulist(buf, tmp);
    tmp[0] = 1;
    for (i = 0; i < ND_MAX_CPUS; ++i)
        if (cand[i] && !tmp[i])
            return i;
    for (i = 1; i < ND_MAX_CPUS; ++i)
        if (online[i])
            return i;
    return 0;
}

int nd_bench_pin_current_thread(int cpu, char *note, size_t note_len)
{
    cpu_set_t set;
    int rc;
    if (cpu < 0 || cpu >= CPU_SETSIZE) {
        snprintf(note, note_len, "cpu %d out of range; not pinned", cpu);
        return -1;
    }
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    rc = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    if (rc != 0) {
        snprintf(note, note_len, "pthread_setaffinity_np failed (error %d)", rc);
        return -1;
    }
    snprintf(note, note_len, "pthread_setaffinity_np to logical cpu %d", cpu);
    return 0;
}

#else

int nd_bench_pick_cpu(void)
{
    return -1;
}

int nd_bench_pin_current_thread(int cpu, char *note, size_t note_len)
{
    (void)cpu;
    snprintf(note, note_len, "thread pinning not implemented on this platform");
    return -1;
}

#endif

/* ========================================================================================== */
/* Measurement                                                                                 */
/* ========================================================================================== */

#define ND_BENCH_MAX_INNER INT64_C(1000000000)

void nd_bench_cfg_default(nd_bench_cfg *cfg)
{
    cfg->samples = 30;
    cfg->min_samples = 5;
    cfg->warmup = 2;
    cfg->target_sample_ns = UINT64_C(10000000); /* 10 ms */
    cfg->budget_ns = UINT64_C(1500000000);      /* 1.5 s */
}

static int nd_cmp_double(const void *pa, const void *pb)
{
    double a = *(const double *)pa, b = *(const double *)pb;
    return (a > b) - (a < b);
}

int nd_bench_measure(nd_bench_body body, void *ctx, const nd_bench_cfg *cfg, nd_bench_stat *out)
{
    nd_bench_cfg c;
    int64_t inner = 1;
    double *per_iter;
    double sum = 0.0;
    uint64_t spent = 0;
    int i, taken = 0;

    if (cfg != NULL)
        c = *cfg;
    else
        nd_bench_cfg_default(&c);
    if (c.samples < 1)
        c.samples = 1;
    if (c.min_samples > c.samples)
        c.min_samples = c.samples;

    for (i = 0; i < c.warmup; ++i)
        body(ctx, 1);

    /* grow the repetition count until one sample lasts at least target_sample_ns */
    for (;;) {
        uint64_t t0 = nd_bench_now_ns();
        uint64_t dt;
        double scale;
        body(ctx, inner);
        dt = nd_bench_now_ns() - t0;
        if (dt >= c.target_sample_ns || inner >= ND_BENCH_MAX_INNER)
            break;
        scale = dt == 0 ? 100.0 : 1.25 * (double)c.target_sample_ns / (double)dt;
        if (scale < 2.0)
            scale = 2.0;
        if (scale > 100.0)
            scale = 100.0;
        inner = (int64_t)((double)inner * scale);
        if (inner > ND_BENCH_MAX_INNER)
            inner = ND_BENCH_MAX_INNER;
    }

    per_iter = (double *)malloc((size_t)c.samples * sizeof(double));
    if (per_iter == NULL)
        return -1;
    for (i = 0; i < c.samples; ++i) {
        uint64_t t0, t1;
        if (i >= c.min_samples && spent >= c.budget_ns)
            break;
        t0 = nd_bench_now_ns();
        body(ctx, inner);
        t1 = nd_bench_now_ns();
        per_iter[i] = (double)(t1 - t0) / (double)inner;
        spent += t1 - t0;
        ++taken;
    }
    qsort(per_iter, (size_t)taken, sizeof(double), nd_cmp_double);
    for (i = 0; i < taken; ++i)
        sum += per_iter[i];

    out->inner = inner;
    out->samples = taken;
    out->min_ns = per_iter[0];
    out->max_ns = per_iter[taken - 1];
    out->mean_ns = sum / (double)taken;
    out->median_ns = (taken % 2) ? per_iter[taken / 2]
                                 : 0.5 * (per_iter[taken / 2 - 1] + per_iter[taken / 2]);
    free(per_iter);
    return 0;
}

double nd_bench_gbps(double bytes, double ns)
{
    return ns > 0.0 ? bytes / ns : 0.0; /* bytes per ns == GB/s */
}

double nd_bench_gelems(double elems, double ns)
{
    return ns > 0.0 ? elems / ns : 0.0;
}

/* ========================================================================================== */
/* JSON writer                                                                                 */
/* ========================================================================================== */

static void nd_json_escape(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; ++s) {
        unsigned char ch = (unsigned char)*s;
        switch (ch) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (ch < 0x20)
                fprintf(f, "\\u%04x", (unsigned)ch);
            else
                fputc((int)ch, f);
        }
    }
    fputc('"', f);
}

static void nd_json_newline(nd_json *j)
{
    int d;
    fputc('\n', j->f);
    for (d = 0; d < j->depth; ++d)
        fputs("  ", j->f);
}

static void nd_json_prefix(nd_json *j, const char *key)
{
    if (j->depth > 0) {
        if (!j->first[j->depth])
            fputc(',', j->f);
        j->first[j->depth] = 0;
        nd_json_newline(j);
    }
    if (key != NULL) {
        nd_json_escape(j->f, key);
        fputs(": ", j->f);
    }
}

void nd_json_init(nd_json *j, FILE *f)
{
    memset(j, 0, sizeof *j);
    j->f = f;
}

static void nd_json_open(nd_json *j, const char *key, int ch)
{
    nd_json_prefix(j, key);
    fputc(ch, j->f);
    if (j->depth + 1 < ND_JSON_MAX_DEPTH) {
        ++j->depth;
        j->first[j->depth] = 1;
    }
}

static void nd_json_close(nd_json *j, int ch)
{
    int empty = j->first[j->depth];
    if (j->depth > 0)
        --j->depth;
    if (!empty)
        nd_json_newline(j);
    fputc(ch, j->f);
}

void nd_json_begin_object(nd_json *j, const char *key) { nd_json_open(j, key, '{'); }
void nd_json_end_object(nd_json *j) { nd_json_close(j, '}'); }
void nd_json_begin_array(nd_json *j, const char *key) { nd_json_open(j, key, '['); }
void nd_json_end_array(nd_json *j) { nd_json_close(j, ']'); }

void nd_json_str(nd_json *j, const char *key, const char *val)
{
    nd_json_prefix(j, key);
    if (val == NULL)
        fputs("null", j->f);
    else
        nd_json_escape(j->f, val);
}

void nd_json_num(nd_json *j, const char *key, double val)
{
    nd_json_prefix(j, key);
    if (val != val || val > 1.7976931348623157e308 || val < -1.7976931348623157e308)
        fputs("null", j->f);
    else
        fprintf(j->f, "%.9g", val);
}

void nd_json_int(nd_json *j, const char *key, int64_t val)
{
    nd_json_prefix(j, key);
    fprintf(j->f, "%" PRId64, val);
}

void nd_json_bool(nd_json *j, const char *key, int val)
{
    nd_json_prefix(j, key);
    fputs(val ? "true" : "false", j->f);
}

void nd_json_null(nd_json *j, const char *key)
{
    nd_json_prefix(j, key);
    fputs("null", j->f);
}

void nd_json_finish(nd_json *j)
{
    fputc('\n', j->f);
    fflush(j->f);
}
