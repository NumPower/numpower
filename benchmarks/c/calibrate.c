/* SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: benchmarks/README.md
 * References: none
 *
 * nd_calibrate: machine calibration for the P0 baselines.
 *
 *   memcpy bandwidth            4 KiB .. 64 MiB (bytes counted as read + written)
 *   f32 add c = a + b            n = 1K, 64K, 1M, 16M; preallocated output and fresh output per call
 *   4096 x 4096 f32 copies       contiguous copy versus naive and 32x32-tiled transposed copies
 *
 * Every kernel is a plain C loop (nd_calib_kernels.c) compiled for the baseline target and, on
 * x86-64, also with AVX2 enabled. Results go to stdout and, on request, to a JSON file named
 * "<machine id>-c-calibration-<compiler tag>.json". The machine id never contains a host name.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nd_bench.h"
#include "nd_calib_kernels.h"

#ifndef ND_BENCH_BUILD_TYPE
#  define ND_BENCH_BUILD_TYPE "unknown"
#endif

#define ND_KIB (INT64_C(1) << 10)
#define ND_MIB (INT64_C(1) << 20)
#define ND_MAX_ELEMS (INT64_C(16) * ND_MIB) /* 16M f32 = 64 MiB = 4096 x 4096 */
#define ND_SIDE INT64_C(4096)
#define ND_MAX_RESULTS 128

/* ------------------------------------------------------------------------------------------ */
/* Benchmark bodies                                                                            */
/* ------------------------------------------------------------------------------------------ */

typedef struct {
    void       *dst;
    const void *src;
    size_t      bytes;
} nd_memcpy_ctx;

static void nd_body_memcpy(void *p, int64_t iters)
{
    nd_memcpy_ctx *x = (nd_memcpy_ctx *)p;
    int64_t i;
    for (i = 0; i < iters; ++i) {
        memcpy(x->dst, x->src, x->bytes);
        nd_bench_clobber(x->dst);
    }
}

typedef struct {
    float              *c;
    const float        *a;
    const float        *b;
    int64_t             n;
    nd_calib_add_f32_fn add;
    int                 failed;
} nd_add_ctx;

static void nd_body_add(void *p, int64_t iters)
{
    nd_add_ctx *x = (nd_add_ctx *)p;
    int64_t i;
    for (i = 0; i < iters; ++i) {
        x->add(x->c, x->a, x->b, x->n);
        nd_bench_clobber(x->c);
    }
}

/* allocates the output on every call, as an eager array library without a cache would */
static void nd_body_add_alloc(void *p, int64_t iters)
{
    nd_add_ctx *x = (nd_add_ctx *)p;
    int64_t i;
    for (i = 0; i < iters; ++i) {
        float *c = (float *)nd_bench_alloc((size_t)x->n * sizeof(float), 64);
        if (c == NULL) {
            x->failed = 1;
            return;
        }
        x->add(c, x->a, x->b, x->n);
        nd_bench_clobber(c);
        nd_bench_free(c);
    }
}

typedef struct {
    float               *dst;
    const float         *src;
    int64_t              n;
    nd_calib_copy_f32_fn copy;
} nd_copy_ctx;

static void nd_body_copy(void *p, int64_t iters)
{
    nd_copy_ctx *x = (nd_copy_ctx *)p;
    int64_t i;
    for (i = 0; i < iters; ++i) {
        x->copy(x->dst, x->src, x->n);
        nd_bench_clobber(x->dst);
    }
}

typedef struct {
    float                    *dst;
    const float              *src;
    int64_t                   rows, cols;
    nd_calib_transpose_f32_fn fn;
} nd_transpose_ctx;

static void nd_body_transpose(void *p, int64_t iters)
{
    nd_transpose_ctx *x = (nd_transpose_ctx *)p;
    int64_t i;
    for (i = 0; i < iters; ++i) {
        x->fn(x->dst, x->src, x->rows, x->cols);
        nd_bench_clobber(x->dst);
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Result table                                                                                */
/* ------------------------------------------------------------------------------------------ */

typedef struct {
    char          id[96];
    char          group[32];
    char          variant[16];
    char          desc[128];
    int64_t       n;
    double        bytes; /* per iteration */
    double        elems; /* per iteration */
    nd_bench_stat st;
} nd_result;

static nd_result g_results[ND_MAX_RESULTS];
static int g_nresults;

static void nd_fmt_time(double ns, char *buf, size_t len)
{
    if (ns < 1e3)
        snprintf(buf, len, "%.1f ns", ns);
    else if (ns < 1e6)
        snprintf(buf, len, "%.2f us", ns / 1e3);
    else
        snprintf(buf, len, "%.2f ms", ns / 1e6);
}

static void nd_bytes_label(int64_t v, char *buf, size_t len)
{
    if (v >= ND_MIB && v % ND_MIB == 0)
        snprintf(buf, len, "%dMiB", (int)(v / ND_MIB));
    else if (v >= ND_KIB && v % ND_KIB == 0)
        snprintf(buf, len, "%dKiB", (int)(v / ND_KIB));
    else
        snprintf(buf, len, "%dB", (int)v);
}

static void nd_size_label(int64_t v, char *buf, size_t len)
{
    if (v >= ND_MIB && v % ND_MIB == 0)
        snprintf(buf, len, "%dM", (int)(v / ND_MIB));
    else if (v >= ND_KIB && v % ND_KIB == 0)
        snprintf(buf, len, "%dK", (int)(v / ND_KIB));
    else
        snprintf(buf, len, "%d", (int)v);
}

typedef struct {
    nd_bench_cfg cfg;
    const char  *only;
} nd_run_opts;

static int nd_selected(const nd_run_opts *o, const char *id)
{
    return o->only == NULL || strstr(id, o->only) != NULL;
}

static void nd_run(const nd_run_opts *o, const char *id, const char *group, const char *variant,
                   const char *desc, int64_t n, double bytes, double elems, nd_bench_body body, void *ctx)
{
    nd_result *r;
    char tmin[32], tmed[32];
    if (!nd_selected(o, id) || g_nresults >= ND_MAX_RESULTS)
        return;
    r = &g_results[g_nresults];
    memset(r, 0, sizeof *r);
    snprintf(r->id, sizeof r->id, "%s", id);
    snprintf(r->group, sizeof r->group, "%s", group);
    snprintf(r->variant, sizeof r->variant, "%s", variant);
    snprintf(r->desc, sizeof r->desc, "%s", desc);
    r->n = n;
    r->bytes = bytes;
    r->elems = elems;
    if (nd_bench_measure(body, ctx, &o->cfg, &r->st) != 0) {
        fprintf(stderr, "measurement failed for %s\n", id);
        return;
    }
    ++g_nresults;
    nd_fmt_time(r->st.min_ns, tmin, sizeof tmin);
    nd_fmt_time(r->st.median_ns, tmed, sizeof tmed);
    printf("%-44s %12s %12s %9.2f %9.3f   (%lld x %d)\n", id, tmin, tmed,
           nd_bench_gbps(bytes, r->st.min_ns), nd_bench_gelems(elems, r->st.min_ns),
           (long long)r->st.inner, r->st.samples);
    fflush(stdout);
}

/* ------------------------------------------------------------------------------------------ */
/* Data                                                                                        */
/* ------------------------------------------------------------------------------------------ */

/* values in [1, 2) from a 64-bit LCG (Knuth's MMIX constants); exact in f32 */
static void nd_fill(float *p, int64_t n, uint64_t seed)
{
    uint64_t s = seed;
    int64_t i;
    for (i = 0; i < n; ++i) {
        s = s * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        p[i] = 1.0f + (float)(s >> 40) * (1.0f / 16777216.0f);
    }
}

/* ------------------------------------------------------------------------------------------ */
/* main                                                                                        */
/* ------------------------------------------------------------------------------------------ */

static void nd_usage(void)
{
    printf("usage: nd_calibrate [options]\n"
           "  --out FILE        write the JSON result to FILE\n"
           "  --out-dir DIR     write DIR/<machine id>-c-calibration-<compiler>.json\n"
           "  --pin auto|none|N pin the measuring thread (auto: a performance core other than cpu 0)\n"
           "  --quick           fewer samples and a shorter time budget per case\n"
           "  --samples N       maximum samples per case (default 30)\n"
           "  --budget-ms N     time budget per case in milliseconds (default 1500)\n"
           "  --only TEXT       run only cases whose id contains TEXT\n"
           "  --machine         print the machine description as JSON and exit\n");
}

static void nd_write_json(FILE *f, const nd_bench_machine *m, const nd_run_opts *o, const char *pin_req,
                          int pin_cpu, int pinned, const char *pin_note, const char *variants,
                          const char *started)
{
    nd_json j;
    int i;
    nd_json_init(&j, f);
    nd_json_begin_object(&j, NULL);
    nd_json_str(&j, "schema", "numpower-bench/1");
    nd_json_str(&j, "tool", "nd_calibrate");
    nd_json_str(&j, "kind", "c-calibration");
    nd_json_str(&j, "started_utc", started);
    nd_bench_machine_json(&j, "machine", m);
    nd_json_begin_object(&j, "build");
    nd_json_str(&j, "compiler", m->compiler);
    nd_json_str(&j, "compiler_tag", m->compiler_tag);
    nd_json_str(&j, "build_type", ND_BENCH_BUILD_TYPE);
    nd_json_str(&j, "kernel_variants", variants);
#if defined(_MSC_VER) && defined(__clang__)
    nd_json_str(&j, "fp_flags", "/fp:precise /clang:-ffp-contract=off (clang-cl); no -march=native");
#elif defined(_MSC_VER)
    nd_json_str(&j, "fp_flags", "/fp:precise (cl); no -march=native");
#else
    nd_json_str(&j, "fp_flags", "-ffp-contract=off; no -march=native");
#endif
    nd_json_end_object(&j);
    nd_json_begin_object(&j, "settings");
    nd_json_str(&j, "pin_requested", pin_req);
    nd_json_int(&j, "pin_cpu", pin_cpu);
    nd_json_bool(&j, "pinned", pinned);
    nd_json_str(&j, "pin_note", pin_note);
    nd_json_int(&j, "threads", 1);
    nd_json_int(&j, "samples_max", o->cfg.samples);
    nd_json_int(&j, "samples_min", o->cfg.min_samples);
    nd_json_int(&j, "warmup_calls", o->cfg.warmup);
    nd_json_int(&j, "target_sample_ns", (int64_t)o->cfg.target_sample_ns);
    nd_json_int(&j, "budget_ns", (int64_t)o->cfg.budget_ns);
    nd_json_end_object(&j);
    nd_json_begin_object(&j, "timer");
    nd_json_str(&j, "name", nd_bench_timer_name());
    nd_json_num(&j, "resolution_ns", nd_bench_timer_resolution_ns());
    nd_json_end_object(&j);
    nd_json_begin_array(&j, "notes");
    nd_json_str(&j, NULL, "Times are per call; min_ns is the fastest of N samples, each sample repeating the call 'inner' times.");
    nd_json_str(&j, NULL, "bytes counts bytes read plus bytes written by the algorithm (write-allocate traffic not included); gbps = bytes / min_ns.");
    nd_json_str(&j, NULL, "Kernels are plain C loops written for calibration, not NumPower kernels.");
    nd_json_end_array(&j);
    nd_json_begin_array(&j, "results");
    for (i = 0; i < g_nresults; ++i) {
        const nd_result *r = &g_results[i];
        nd_json_begin_object(&j, NULL);
        nd_json_str(&j, "id", r->id);
        nd_json_str(&j, "group", r->group);
        nd_json_str(&j, "variant", r->variant);
        nd_json_str(&j, "desc", r->desc);
        nd_json_str(&j, "dtype", "float32");
        nd_json_int(&j, "n", r->n);
        nd_json_num(&j, "bytes", r->bytes);
        nd_json_num(&j, "elems", r->elems);
        nd_json_int(&j, "inner", r->st.inner);
        nd_json_int(&j, "samples", r->st.samples);
        nd_json_num(&j, "min_ns", r->st.min_ns);
        nd_json_num(&j, "median_ns", r->st.median_ns);
        nd_json_num(&j, "mean_ns", r->st.mean_ns);
        nd_json_num(&j, "max_ns", r->st.max_ns);
        nd_json_num(&j, "gbps", nd_bench_gbps(r->bytes, r->st.min_ns));
        nd_json_num(&j, "gelems", nd_bench_gelems(r->elems, r->st.min_ns));
        nd_json_end_object(&j);
    }
    nd_json_end_array(&j);
    nd_json_end_object(&j);
    nd_json_finish(&j);
}

int main(int argc, char **argv)
{
    nd_bench_machine m;
    nd_run_opts o;
    const char *out_file = NULL, *out_dir = NULL, *pin_req = "auto";
    char out_path[1024], pin_note[160], started[32], variants[64];
    int pin_cpu = -1, pinned = 0, machine_only = 0, i, nk = 0;
    nd_calib_kernels kernels[2];
    const nd_calib_kernels *best;
    float *a, *b, *c;
    time_t now;
    struct tm *utc;

    memset(&o, 0, sizeof o);
    nd_bench_cfg_default(&o.cfg);
    for (i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *val = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(arg, "--out") == 0 && val) {
            out_file = val;
            ++i;
        } else if (strcmp(arg, "--out-dir") == 0 && val) {
            out_dir = val;
            ++i;
        } else if (strcmp(arg, "--pin") == 0 && val) {
            pin_req = val;
            ++i;
        } else if (strcmp(arg, "--quick") == 0) {
            o.cfg.samples = 10;
            o.cfg.min_samples = 3;
            o.cfg.target_sample_ns = UINT64_C(5000000);
            o.cfg.budget_ns = UINT64_C(300000000);
        } else if (strcmp(arg, "--samples") == 0 && val) {
            o.cfg.samples = atoi(val);
            ++i;
        } else if (strcmp(arg, "--budget-ms") == 0 && val) {
            o.cfg.budget_ns = (uint64_t)atoi(val) * UINT64_C(1000000);
            ++i;
        } else if (strcmp(arg, "--only") == 0 && val) {
            o.only = val;
            ++i;
        } else if (strcmp(arg, "--machine") == 0) {
            machine_only = 1;
        } else if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            nd_usage();
            return 0;
        } else {
            fprintf(stderr, "unknown or incomplete option: %s\n", arg);
            nd_usage();
            return 2;
        }
    }

    nd_bench_machine_probe(&m);
    if (machine_only) {
        nd_json j;
        nd_json_init(&j, stdout);
        nd_bench_machine_json(&j, NULL, &m);
        nd_json_finish(&j);
        return 0;
    }

    /* pin before allocating so first-touch pages land near the measuring core */
    snprintf(pin_note, sizeof pin_note, "not pinned");
    if (strcmp(pin_req, "none") != 0) {
        pin_cpu = strcmp(pin_req, "auto") == 0 ? nd_bench_pick_cpu() : atoi(pin_req);
        pinned = nd_bench_pin_current_thread(pin_cpu, pin_note, sizeof pin_note) == 0;
    }

    now = time(NULL);
    utc = gmtime(&now);
    if (utc != NULL)
        strftime(started, sizeof started, "%Y-%m-%dT%H:%M:%SZ", utc);
    else
        snprintf(started, sizeof started, "unknown");

    kernels[nk].variant = "base";
    kernels[nk].add_f32 = nd_calib_add_f32_base;
    kernels[nk].copy_f32 = nd_calib_copy_f32_base;
    kernels[nk].transpose_read_rows = nd_calib_transpose_read_rows_f32_base;
    kernels[nk].transpose_write_rows = nd_calib_transpose_write_rows_f32_base;
    kernels[nk].transpose_tiled32 = nd_calib_transpose_tiled32_f32_base;
    ++nk;
#if defined(ND_CALIB_HAVE_AVX2)
    if (m.isa[ND_ISA_AVX2]) {
        kernels[nk].variant = "avx2";
        kernels[nk].add_f32 = nd_calib_add_f32_avx2;
        kernels[nk].copy_f32 = nd_calib_copy_f32_avx2;
        kernels[nk].transpose_read_rows = nd_calib_transpose_read_rows_f32_avx2;
        kernels[nk].transpose_write_rows = nd_calib_transpose_write_rows_f32_avx2;
        kernels[nk].transpose_tiled32 = nd_calib_transpose_tiled32_f32_avx2;
        ++nk;
    }
#endif
    best = &kernels[nk - 1];
    snprintf(variants, sizeof variants, "%s%s%s", kernels[0].variant, nk > 1 ? "," : "",
             nk > 1 ? kernels[1].variant : "");

    printf("machine   %s\n", m.machine_id);
    printf("cpu       %s (%d logical, %d physical", m.cpu_brand, m.logical_cpus, m.physical_cores);
    if (m.perf_cores > 0)
        printf(", %d performance + %d efficiency", m.perf_cores, m.efficiency_cores);
    printf(")\n");
    printf("compiler  %s, build %s, kernel variants %s\n", m.compiler, ND_BENCH_BUILD_TYPE, variants);
    printf("timer     %s, resolution %.1f ns\n", nd_bench_timer_name(), nd_bench_timer_resolution_ns());
    printf("pinning   %s\n\n", pin_note);
    printf("%-44s %12s %12s %9s %9s\n", "case", "min", "median", "GB/s", "Gelem/s");

    a = (float *)nd_bench_alloc((size_t)ND_MAX_ELEMS * sizeof(float), 64);
    b = (float *)nd_bench_alloc((size_t)ND_MAX_ELEMS * sizeof(float), 64);
    c = (float *)nd_bench_alloc((size_t)ND_MAX_ELEMS * sizeof(float), 64);
    if (a == NULL || b == NULL || c == NULL) {
        fprintf(stderr, "out of memory allocating 3 x 64 MiB\n");
        return 1;
    }
    nd_fill(a, ND_MAX_ELEMS, 1);
    nd_fill(b, ND_MAX_ELEMS, 2);
    nd_fill(c, ND_MAX_ELEMS, 3);

    /* 1. memcpy bandwidth */
    {
        static const int64_t sizes[] = {4 * ND_KIB, 32 * ND_KIB, 256 * ND_KIB, ND_MIB, 4 * ND_MIB, 16 * ND_MIB, 64 * ND_MIB};
        size_t s;
        for (s = 0; s < sizeof sizes / sizeof sizes[0]; ++s) {
            nd_memcpy_ctx x;
            char id[96], lbl[16], desc[128];
            nd_bytes_label(sizes[s], lbl, sizeof lbl);
            snprintf(id, sizeof id, "memcpy.%s", lbl);
            snprintf(desc, sizeof desc, "C runtime memcpy, %s source and destination (preallocated)", lbl);
            x.dst = c;
            x.src = a;
            x.bytes = (size_t)sizes[s];
            nd_run(&o, id, "memcpy", "crt", desc, sizes[s], 2.0 * (double)sizes[s],
                   (double)sizes[s] / 4.0, nd_body_memcpy, &x);
        }
    }

    /* 2. streaming f32 add, preallocated output, every variant */
    {
        static const int64_t ns[] = {ND_KIB, 64 * ND_KIB, ND_MIB, 16 * ND_MIB};
        size_t s;
        int k;
        for (k = 0; k < nk; ++k) {
            for (s = 0; s < sizeof ns / sizeof ns[0]; ++s) {
                nd_add_ctx x;
                char id[96], lbl[16], desc[128];
                nd_size_label(ns[s], lbl, sizeof lbl);
                snprintf(id, sizeof id, "add_f32.%s.%s", kernels[k].variant, lbl);
                snprintf(desc, sizeof desc, "c = a + b, %s f32, preallocated c", lbl);
                memset(&x, 0, sizeof x);
                x.a = a;
                x.b = b;
                x.c = c;
                x.n = ns[s];
                x.add = kernels[k].add_f32;
                nd_run(&o, id, "add_f32", kernels[k].variant, desc, ns[s], 12.0 * (double)ns[s],
                       (double)ns[s], nd_body_add, &x);
            }
        }
        /* fresh 64-byte aligned output per call (allocator + page-fault cost), best variant */
        for (s = 0; s < sizeof ns / sizeof ns[0]; ++s) {
            nd_add_ctx x;
            char id[96], lbl[16], desc[128];
            nd_size_label(ns[s], lbl, sizeof lbl);
            snprintf(id, sizeof id, "add_f32_alloc.%s.%s", best->variant, lbl);
            snprintf(desc, sizeof desc, "c = a + b, %s f32, c allocated and freed every call", lbl);
            memset(&x, 0, sizeof x);
            x.a = a;
            x.b = b;
            x.n = ns[s];
            x.add = best->add_f32;
            nd_run(&o, id, "add_f32_alloc", best->variant, desc, ns[s], 12.0 * (double)ns[s],
                   (double)ns[s], nd_body_add_alloc, &x);
            if (x.failed)
                fprintf(stderr, "allocation failed during %s\n", id);
        }
    }

    /* 3. 4096 x 4096 f32: contiguous copy versus transposed copies */
    {
        const int64_t n = ND_SIDE * ND_SIDE;
        const double bytes = 8.0 * (double)n;
        nd_memcpy_ctx mx;
        int k;
        mx.dst = c;
        mx.src = a;
        mx.bytes = (size_t)n * sizeof(float);
        nd_run(&o, "copy2d_f32.memcpy.4096x4096", "transpose", "crt", "contiguous copy of a 4096x4096 f32 matrix (memcpy)",
               n, bytes, (double)n, nd_body_memcpy, &mx);
        for (k = 0; k < nk; ++k) {
            nd_copy_ctx cx;
            nd_transpose_ctx tx;
            char id[96];
            cx.dst = c;
            cx.src = a;
            cx.n = n;
            cx.copy = kernels[k].copy_f32;
            snprintf(id, sizeof id, "copy2d_f32.%s.4096x4096", kernels[k].variant);
            nd_run(&o, id, "transpose", kernels[k].variant, "contiguous copy of a 4096x4096 f32 matrix (C loop)",
                   n, bytes, (double)n, nd_body_copy, &cx);

            tx.dst = c;
            tx.src = a;
            tx.rows = ND_SIDE;
            tx.cols = ND_SIDE;
            tx.fn = kernels[k].transpose_read_rows;
            snprintf(id, sizeof id, "transpose_f32.read_rows.%s.4096x4096", kernels[k].variant);
            nd_run(&o, id, "transpose", kernels[k].variant,
                   "naive transposed copy: contiguous reads, 16 KiB-strided writes", n, bytes, (double)n,
                   nd_body_transpose, &tx);
            tx.fn = kernels[k].transpose_write_rows;
            snprintf(id, sizeof id, "transpose_f32.write_rows.%s.4096x4096", kernels[k].variant);
            nd_run(&o, id, "transpose", kernels[k].variant,
                   "naive transposed copy: 16 KiB-strided reads, contiguous writes", n, bytes, (double)n,
                   nd_body_transpose, &tx);
            tx.fn = kernels[k].transpose_tiled32;
            snprintf(id, sizeof id, "transpose_f32.tiled32.%s.4096x4096", kernels[k].variant);
            nd_run(&o, id, "transpose", kernels[k].variant,
                   "transposed copy in 32x32 blocks, scalar loops (reference point)", n, bytes, (double)n,
                   nd_body_transpose, &tx);
        }
    }

    nd_bench_free(a);
    nd_bench_free(b);
    nd_bench_free(c);

    if (out_dir != NULL) {
        snprintf(out_path, sizeof out_path, "%s/%s-c-calibration-%s.json", out_dir, m.machine_id, m.compiler_tag);
        out_file = out_path;
    }
    if (out_file != NULL) {
        FILE *f = fopen(out_file, "wb");
        if (f == NULL) {
            fprintf(stderr, "cannot write %s\n", out_file);
            return 1;
        }
        nd_write_json(f, &m, &o, pin_req, pin_cpu, pinned, pin_note, variants, started);
        fclose(f);
        printf("\nwrote %s\n", out_file);
    }
    return 0;
}
