/* SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: benchmarks/README.md
 * References: Intel 64 and IA-32 Architectures Software Developer's Manual, Vol. 2A (CPUID leaves
 *             1, 7.0, 7.1, 0x80000002-4; XGETBV / XCR0 state bits); Arm Architecture Reference
 *             Manual (feature names); Linux getauxval(3) and the arm64 ELF HWCAP documentation;
 *             Apple sysctl hw.optional.arm.* documentation; Microsoft GetLogicalProcessorInformationEx
 *
 * Machine description for benchmark result files: CPU brand, logical/physical/hybrid core counts,
 * cache sizes and ISA flags. Only hardware facts are recorded; host and user names never are.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE 1
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE 1
#endif

#include "nd_bench.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#  define ND_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#  define ND_ARM64 1
#endif

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0A00
#  endif
#  include <windows.h>
#elif defined(__APPLE__)
#  include <sys/types.h>
#  include <sys/sysctl.h>
#elif defined(__linux__)
#  include <unistd.h>
#  if defined(ND_ARM64)
#    include <sys/auxv.h>
#    include <sys/prctl.h>
#    if defined(__has_include)
#      if __has_include(<asm/hwcap.h>)
#        include <asm/hwcap.h>
#      endif
#    endif
#  endif
#endif

#if defined(ND_X86) && defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#  include <immintrin.h>
#endif

static const char *const nd_isa_names[ND_ISA_COUNT] = {
    "sse4.2", "popcnt", "avx", "avx2", "fma", "f16c", "bmi2", "avx_vnni",
    "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_vnni", "avx512_bf16", "avx512_fp16",
    "amx_tile", "amx_int8", "amx_bf16",
    "neon", "fp16", "dotprod", "i8mm", "bf16", "sve", "sve2", "sme",
};

const char *nd_isa_name(int id)
{
    return (id >= 0 && id < ND_ISA_COUNT) ? nd_isa_names[id] : "?";
}

static void nd_copy(char *dst, size_t len, const char *src)
{
    size_t n = strlen(src);
    if (n >= len)
        n = len - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static void nd_trim(char *s)
{
    size_t n = strlen(s), a = 0;
    while (n > 0 && isspace((unsigned char)s[n - 1]))
        s[--n] = '\0';
    while (s[a] && isspace((unsigned char)s[a]))
        ++a;
    if (a > 0)
        memmove(s, s + a, n - a + 1);
}

/* ========================================================================================== */
/* CPU brand slug                                                                              */
/* ========================================================================================== */

static int nd_is_ordinal_token(const char *t, size_t n)
{
    size_t i = 0;
    while (i < n && isdigit((unsigned char)t[i]))
        ++i;
    if (i == 0 || n - i != 2)
        return 0;
    return (t[i] == 's' && t[i + 1] == 't') || (t[i] == 'n' && t[i + 1] == 'd') ||
           (t[i] == 'r' && t[i + 1] == 'd') || (t[i] == 't' && t[i + 1] == 'h');
}

static void nd_erase_all(char *s, const char *pat)
{
    size_t pn = strlen(pat);
    char *p;
    while ((p = strstr(s, pat)) != NULL)
        memset(p, ' ', pn);
}

void nd_bench_cpu_slug(const char *brand, char *out, size_t out_len)
{
    char low[256], joined[256];
    const char *tok[64];
    size_t tlen[64];
    size_t i, nt = 0, o = 0, k;
    char *at;
    int dash = 1;

    nd_copy(low, sizeof low, brand != NULL ? brand : "");
    for (i = 0; low[i]; ++i)
        low[i] = (char)tolower((unsigned char)low[i]);
    at = strchr(low, '@');
    if (at != NULL)
        *at = '\0';
    nd_erase_all(low, "(r)");
    nd_erase_all(low, "(tm)");
    nd_erase_all(low, "(c)");

    /* whitespace tokens */
    for (i = 0; low[i] && nt < 64;) {
        while (low[i] && isspace((unsigned char)low[i]))
            ++i;
        if (!low[i])
            break;
        tok[nt] = low + i;
        while (low[i] && !isspace((unsigned char)low[i]))
            ++i;
        tlen[nt] = (size_t)(low + i - tok[nt]);
        ++nt;
    }

    joined[0] = '\0';
    for (k = 0; k < nt; ++k) {
        if (nd_is_ordinal_token(tok[k], tlen[k]) && k + 1 < nt && tlen[k + 1] == 3 &&
            strncmp(tok[k + 1], "gen", 3) == 0) {
            ++k; /* drop "<n>th gen" */
            continue;
        }
        if ((tlen[k] == 3 && strncmp(tok[k], "cpu", 3) == 0) ||
            (tlen[k] == 9 && strncmp(tok[k], "processor", 9) == 0))
            continue;
        if (joined[0] != '\0')
            strncat(joined, "-", sizeof joined - strlen(joined) - 1);
        strncat(joined, tok[k], tlen[k] < sizeof joined - strlen(joined) - 1
                                    ? tlen[k] : sizeof joined - strlen(joined) - 1);
    }

    /* runs of non-alphanumerics become one '-', no leading or trailing '-' */
    for (i = 0; joined[i] && o + 1 < out_len; ++i) {
        unsigned char ch = (unsigned char)joined[i];
        if (isalnum(ch)) {
            out[o++] = (char)ch;
            dash = 0;
        } else if (!dash) {
            out[o++] = '-';
            dash = 1;
        }
    }
    while (o > 0 && out[o - 1] == '-')
        --o;
    out[o] = '\0';
    if (o == 0)
        nd_copy(out, out_len, "unknown-cpu");
}

/* ========================================================================================== */
/* x86-64: CPUID / XGETBV                                                                      */
/* ========================================================================================== */

#if defined(ND_X86)

static void nd_cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4])
{
#  if defined(_MSC_VER) && !defined(__clang__)
    int v[4];
    __cpuidex(v, (int)leaf, (int)sub);
    r[0] = (uint32_t)v[0];
    r[1] = (uint32_t)v[1];
    r[2] = (uint32_t)v[2];
    r[3] = (uint32_t)v[3];
#  else
    uint32_t a, b, c, d;
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(sub));
    r[0] = a;
    r[1] = b;
    r[2] = c;
    r[3] = d;
#  endif
}

static uint64_t nd_xgetbv0(void)
{
#  if defined(_MSC_VER) && !defined(__clang__)
    return (uint64_t)_xgetbv(0);
#  else
    uint32_t lo, hi;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
#  endif
}

#  define ND_BIT(x, n) (((x) >> (n)) & 1u)

static void nd_probe_x86(nd_bench_machine *m)
{
    uint32_t r[4];
    uint32_t max_leaf, max_ext, ecx1;
    uint64_t xcr0 = 0;
    int avx_os, avx512_os, amx_os;

    nd_cpuid(0, 0, r);
    max_leaf = r[0];
    nd_cpuid(1, 0, r);
    ecx1 = r[2];
    if (ND_BIT(ecx1, 27)) /* OSXSAVE: XGETBV is usable */
        xcr0 = nd_xgetbv0();
    avx_os = (xcr0 & 0x6u) == 0x6u;                             /* XMM and YMM state */
    avx512_os = avx_os && (xcr0 & 0xE0u) == 0xE0u;              /* opmask, ZMM_Hi256, Hi16_ZMM */
    amx_os = (xcr0 & UINT64_C(0x60000)) == UINT64_C(0x60000);   /* XTILECFG, XTILEDATA */

    m->isa[ND_ISA_SSE42] = (unsigned char)ND_BIT(ecx1, 20);
    m->isa[ND_ISA_POPCNT] = (unsigned char)ND_BIT(ecx1, 23);
    m->isa[ND_ISA_AVX] = (unsigned char)(ND_BIT(ecx1, 28) && avx_os);
    m->isa[ND_ISA_FMA] = (unsigned char)(ND_BIT(ecx1, 12) && avx_os);
    m->isa[ND_ISA_F16C] = (unsigned char)(ND_BIT(ecx1, 29) && avx_os);

    if (max_leaf >= 7) {
        uint32_t ebx7, ecx7, edx7, sub_max;
        nd_cpuid(7, 0, r);
        sub_max = r[0];
        ebx7 = r[1];
        ecx7 = r[2];
        edx7 = r[3];
        m->isa[ND_ISA_AVX2] = (unsigned char)(ND_BIT(ebx7, 5) && avx_os);
        m->isa[ND_ISA_BMI2] = (unsigned char)ND_BIT(ebx7, 8);
        m->isa[ND_ISA_AVX512F] = (unsigned char)(ND_BIT(ebx7, 16) && avx512_os);
        m->isa[ND_ISA_AVX512DQ] = (unsigned char)(ND_BIT(ebx7, 17) && avx512_os);
        m->isa[ND_ISA_AVX512BW] = (unsigned char)(ND_BIT(ebx7, 30) && avx512_os);
        m->isa[ND_ISA_AVX512VL] = (unsigned char)(ND_BIT(ebx7, 31) && avx512_os);
        m->isa[ND_ISA_AVX512_VNNI] = (unsigned char)(ND_BIT(ecx7, 11) && avx512_os);
        m->isa[ND_ISA_AVX512_FP16] = (unsigned char)(ND_BIT(edx7, 23) && avx512_os);
        m->isa[ND_ISA_AMX_BF16] = (unsigned char)(ND_BIT(edx7, 22) && amx_os);
        m->isa[ND_ISA_AMX_TILE] = (unsigned char)(ND_BIT(edx7, 24) && amx_os);
        m->isa[ND_ISA_AMX_INT8] = (unsigned char)(ND_BIT(edx7, 25) && amx_os);
        if (sub_max >= 1) {
            nd_cpuid(7, 1, r);
            m->isa[ND_ISA_AVX_VNNI] = (unsigned char)(ND_BIT(r[0], 4) && avx_os);
            m->isa[ND_ISA_AVX512_BF16] = (unsigned char)(ND_BIT(r[0], 5) && avx512_os);
        }
    }
    nd_copy(m->isa_source, sizeof m->isa_source, "cpuid+xgetbv");

    nd_cpuid(0x80000000u, 0, r);
    max_ext = r[0];
    if (max_ext >= 0x80000004u) {
        char brand[49];
        uint32_t leaf;
        for (leaf = 0; leaf < 3; ++leaf) {
            nd_cpuid(0x80000002u + leaf, 0, r);
            memcpy(brand + 16 * leaf, r, 16);
        }
        brand[48] = '\0';
        nd_trim(brand);
        nd_copy(m->cpu_brand, sizeof m->cpu_brand, brand);
    }
}

#endif /* ND_X86 */

/* ========================================================================================== */
/* Windows topology and caches                                                                 */
/* ========================================================================================== */

#if defined(_WIN32)

static void nd_probe_windows(nd_bench_machine *m)
{
    DWORD len = 0;
    unsigned char *buf;
    DWORD off;
    int min_class = 256, max_class = -1, n_max = 0;

    m->logical_cpus = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);

    GetLogicalProcessorInformationEx(RelationAll, NULL, &len);
    if (len == 0)
        return;
    buf = (unsigned char *)malloc(len);
    if (buf == NULL)
        return;
    if (!GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        free(buf);
        return;
    }
    for (off = 0; off < len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
        if (info->Relationship == RelationProcessorCore) {
            int cls = (int)info->Processor.EfficiencyClass;
            ++m->physical_cores;
            if (cls < min_class)
                min_class = cls;
            if (cls > max_class) {
                max_class = cls;
                n_max = 0;
            }
            if (cls == max_class)
                ++n_max;
        } else if (info->Relationship == RelationCache) {
            const CACHE_RELATIONSHIP *c = &info->Cache;
            int64_t size = (int64_t)c->CacheSize;
            int serves_ref = c->GroupMask.Group == 0 && m->cache_ref_cpu < 64 &&
                             ((c->GroupMask.Mask >> m->cache_ref_cpu) & 1u) != 0;
            if (c->Level == 2)
                ++m->l2_instances;
            else if (c->Level == 3)
                ++m->l3_instances;
            if (serves_ref) {
                if (c->Level == 1 && c->Type == CacheData)
                    m->l1d_bytes = size;
                else if (c->Level == 1 && c->Type == CacheInstruction)
                    m->l1i_bytes = size;
                else if (c->Level == 2)
                    m->l2_bytes = size;
                else if (c->Level == 3)
                    m->l3_bytes = size;
            }
        }
        if (info->Size == 0)
            break;
        off += info->Size;
    }
    if (max_class > min_class) {
        m->perf_cores = n_max;
        m->efficiency_cores = m->physical_cores - n_max;
    }
    free(buf);

#  if defined(ND_ARM64)
    m->isa[ND_ISA_NEON] = 1;
#    if defined(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
    m->isa[ND_ISA_DOTPROD] = (unsigned char)(IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0);
#    endif
#    if defined(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE)
    m->isa[ND_ISA_SVE] = (unsigned char)(IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0);
#    endif
    nd_copy(m->isa_source, sizeof m->isa_source, "IsProcessorFeaturePresent");
#  endif
}

#endif /* _WIN32 */

/* ========================================================================================== */
/* Linux topology, caches, ARM brand and HWCAP                                                 */
/* ========================================================================================== */

#if defined(__linux__)

enum { ND_LX_MAX_CPUS = 1024 };

static int nd_lx_read(const char *path, char *buf, size_t len)
{
    FILE *f = fopen(path, "r");
    size_t n;
    if (f == NULL)
        return -1;
    n = fread(buf, 1, len - 1, f);
    fclose(f);
    buf[n] = '\0';
    nd_trim(buf);
    return 0;
}

static long nd_lx_read_long(const char *path, long fallback)
{
    char buf[64];
    if (nd_lx_read(path, buf, sizeof buf) != 0 || buf[0] == '\0')
        return fallback;
    return strtol(buf, NULL, 10);
}

/* "48K", "2048K", "30M" → bytes */
static int64_t nd_lx_size(const char *s)
{
    char *end;
    double v = strtod(s, &end);
    if (*end == 'K' || *end == 'k')
        v *= 1024.0;
    else if (*end == 'M' || *end == 'm')
        v *= 1024.0 * 1024.0;
    else if (*end == 'G' || *end == 'g')
        v *= 1024.0 * 1024.0 * 1024.0;
    return (int64_t)v;
}

static int nd_lx_parse_list(const char *s, unsigned char *set)
{
    int count = 0;
    while (*s) {
        char *end;
        long a, b;
        while (*s == ',' || *s == ' ')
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
        for (; a <= b && a < ND_LX_MAX_CPUS; ++a)
            if (a >= 0 && !set[a]) {
                set[a] = 1;
                ++count;
            }
    }
    return count;
}

/* number of distinct (package, core) pairs among the CPUs in set */
static int nd_lx_count_cores(const unsigned char *set)
{
    static long seen[ND_LX_MAX_CPUS];
    int n = 0, cpu, k;
    char path[128];
    for (cpu = 0; cpu < ND_LX_MAX_CPUS; ++cpu) {
        long pkg, core, key;
        if (!set[cpu])
            continue;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        pkg = nd_lx_read_long(path, 0);
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        core = nd_lx_read_long(path, cpu);
        key = pkg * 1000003L + core;
        for (k = 0; k < n; ++k)
            if (seen[k] == key)
                break;
        if (k == n)
            seen[n++] = key;
    }
    return n;
}

static void nd_lx_caches(nd_bench_machine *m, const unsigned char *online)
{
    static uint64_t l2_seen[ND_LX_MAX_CPUS], l3_seen[ND_LX_MAX_CPUS];
    int n2 = 0, n3 = 0, cpu, idx, k;
    char path[160], buf[256], type[32];

    for (cpu = 0; cpu < ND_LX_MAX_CPUS; ++cpu) {
        if (!online[cpu])
            continue;
        for (idx = 0; idx < 10; ++idx) {
            long level;
            int64_t size;
            uint64_t h = 1469598103934665603ULL;
            size_t i;
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/level", cpu, idx);
            level = nd_lx_read_long(path, -1);
            if (level < 0)
                break;
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/type", cpu, idx);
            if (nd_lx_read(path, type, sizeof type) != 0)
                continue;
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/size", cpu, idx);
            if (nd_lx_read(path, buf, sizeof buf) != 0)
                continue;
            size = nd_lx_size(buf);
            if (cpu == m->cache_ref_cpu) {
                if (level == 1 && strcmp(type, "Data") == 0)
                    m->l1d_bytes = size;
                else if (level == 1 && strcmp(type, "Instruction") == 0)
                    m->l1i_bytes = size;
                else if (level == 2)
                    m->l2_bytes = size;
                else if (level == 3)
                    m->l3_bytes = size;
            }
            if (level != 2 && level != 3)
                continue;
            /* one cache instance per distinct shared_cpu_list */
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", cpu, idx);
            if (nd_lx_read(path, buf, sizeof buf) != 0)
                continue;
            for (i = 0; buf[i]; ++i)
                h = (h ^ (unsigned char)buf[i]) * 1099511628211ULL;
            if (level == 2) {
                for (k = 0; k < n2 && l2_seen[k] != h; ++k) {}
                if (k == n2 && n2 < ND_LX_MAX_CPUS)
                    l2_seen[n2++] = h;
            } else {
                for (k = 0; k < n3 && l3_seen[k] != h; ++k) {}
                if (k == n3 && n3 < ND_LX_MAX_CPUS)
                    l3_seen[n3++] = h;
            }
        }
    }
    m->l2_instances = n2;
    m->l3_instances = n3;
}

#  if defined(ND_ARM64)
static const char *nd_arm_part_name(unsigned impl, unsigned part)
{
    /* a few server and desktop cores, from the vendors' public MIDR tables */
    if (impl == 0x41) {
        switch (part) {
        case 0xd0b: return "Arm Cortex-A76";
        case 0xd0c: return "Arm Neoverse-N1";
        case 0xd40: return "Arm Neoverse-V1";
        case 0xd41: return "Arm Cortex-A78";
        case 0xd44: return "Arm Cortex-X1";
        case 0xd49: return "Arm Neoverse-N2";
        case 0xd4f: return "Arm Neoverse-V2";
        case 0xd84: return "Arm Neoverse-V3";
        case 0xd8e: return "Arm Neoverse-N3";
        default: break;
        }
    }
    if (impl == 0xc0 && part == 0xac3)
        return "Ampere AmpereOne";
    return NULL;
}
#  endif

static void nd_probe_linux(nd_bench_machine *m)
{
    static unsigned char online[ND_LX_MAX_CPUS], set[ND_LX_MAX_CPUS];
    char buf[8192];

    m->logical_cpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    memset(online, 0, sizeof online);
    if (nd_lx_read("/sys/devices/system/cpu/online", buf, sizeof buf) == 0 && nd_lx_parse_list(buf, online) > 0) {
        m->physical_cores = nd_lx_count_cores(online);
        memset(set, 0, sizeof set);
        if (nd_lx_read("/sys/devices/cpu_core/cpus", buf, sizeof buf) == 0 && nd_lx_parse_list(buf, set) > 0) {
            m->perf_cores = nd_lx_count_cores(set);
            memset(set, 0, sizeof set);
            if (nd_lx_read("/sys/devices/cpu_atom/cpus", buf, sizeof buf) == 0 && nd_lx_parse_list(buf, set) > 0)
                m->efficiency_cores = nd_lx_count_cores(set);
        }
        nd_lx_caches(m, online);
    }

    if (m->cpu_brand[0] == '\0') {
        /* x86 brand already came from CPUID; on ARM read /proc/cpuinfo */
        FILE *f = fopen("/proc/cpuinfo", "r");
        unsigned impl = 0, part = 0;
        if (f != NULL) {
            char line[512];
            while (fgets(line, sizeof line, f) != NULL) {
                char *colon = strchr(line, ':');
                if (colon == NULL)
                    continue;
                if (strncmp(line, "model name", 10) == 0 && m->cpu_brand[0] == '\0') {
                    nd_copy(m->cpu_brand, sizeof m->cpu_brand, colon + 1);
                    nd_trim(m->cpu_brand);
                } else if (strncmp(line, "CPU implementer", 15) == 0 && impl == 0) {
                    impl = (unsigned)strtoul(colon + 1, NULL, 0);
                } else if (strncmp(line, "CPU part", 8) == 0 && part == 0) {
                    part = (unsigned)strtoul(colon + 1, NULL, 0);
                }
            }
            fclose(f);
        }
#  if defined(ND_ARM64)
        if (m->cpu_brand[0] == '\0' && impl != 0) {
            const char *name = nd_arm_part_name(impl, part);
            if (name != NULL)
                nd_copy(m->cpu_brand, sizeof m->cpu_brand, name);
            else
                snprintf(m->cpu_brand, sizeof m->cpu_brand, "arm implementer 0x%02x part 0x%03x", impl, part);
        }
#  else
        (void)impl;
        (void)part;
#  endif
    }

#  if defined(ND_ARM64)
    {
        unsigned long hw = getauxval(AT_HWCAP);
        unsigned long hw2 = getauxval(AT_HWCAP2);
        (void)hw2;
        m->isa[ND_ISA_NEON] = 1; /* Advanced SIMD is mandatory on AArch64 Linux */
#    if defined(HWCAP_FPHP) && defined(HWCAP_ASIMDHP)
        m->isa[ND_ISA_FP16] = (unsigned char)((hw & HWCAP_FPHP) && (hw & HWCAP_ASIMDHP));
#    endif
#    if defined(HWCAP_ASIMDDP)
        m->isa[ND_ISA_DOTPROD] = (unsigned char)((hw & HWCAP_ASIMDDP) != 0);
#    endif
#    if defined(HWCAP_SVE)
        m->isa[ND_ISA_SVE] = (unsigned char)((hw & HWCAP_SVE) != 0);
#    endif
#    if defined(HWCAP2_SVE2)
        m->isa[ND_ISA_SVE2] = (unsigned char)((hw2 & HWCAP2_SVE2) != 0);
#    endif
#    if defined(HWCAP2_I8MM)
        m->isa[ND_ISA_I8MM] = (unsigned char)((hw2 & HWCAP2_I8MM) != 0);
#    endif
#    if defined(HWCAP2_BF16)
        m->isa[ND_ISA_BF16] = (unsigned char)((hw2 & HWCAP2_BF16) != 0);
#    endif
#    if defined(HWCAP2_SME)
        m->isa[ND_ISA_SME] = (unsigned char)((hw2 & HWCAP2_SME) != 0);
#    endif
#    if defined(PR_SVE_GET_VL) && defined(PR_SVE_VL_LEN_MASK)
        if (m->isa[ND_ISA_SVE]) {
            int vl = prctl(PR_SVE_GET_VL);
            if (vl > 0)
                m->sve_vector_bytes = vl & PR_SVE_VL_LEN_MASK;
        }
#    endif
        nd_copy(m->isa_source, sizeof m->isa_source, "getauxval(AT_HWCAP, AT_HWCAP2)");
    }
#  endif
}

#endif /* __linux__ */

/* ========================================================================================== */
/* macOS                                                                                       */
/* ========================================================================================== */

#if defined(__APPLE__)

static int64_t nd_sysctl_i64(const char *name)
{
    int64_t v64 = 0;
    int32_t v32 = 0;
    size_t len = sizeof v64;
    if (sysctlbyname(name, &v64, &len, NULL, 0) == 0) {
        if (len == sizeof v64)
            return v64;
        if (len == sizeof v32) {
            memcpy(&v32, &v64, sizeof v32);
            return v32;
        }
    }
    return 0;
}

static void nd_probe_macos(nd_bench_machine *m)
{
    char brand[128];
    size_t len = sizeof brand;
    int64_t levels;

    if (m->cpu_brand[0] == '\0' && sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0) == 0) {
        brand[sizeof brand - 1] = '\0';
        nd_copy(m->cpu_brand, sizeof m->cpu_brand, brand);
        nd_trim(m->cpu_brand);
    }
    m->logical_cpus = (int)nd_sysctl_i64("hw.logicalcpu");
    m->physical_cores = (int)nd_sysctl_i64("hw.physicalcpu");
    levels = nd_sysctl_i64("hw.nperflevels");
    if (levels >= 2) {
        m->perf_cores = (int)nd_sysctl_i64("hw.perflevel0.physicalcpu");
        m->efficiency_cores = (int)nd_sysctl_i64("hw.perflevel1.physicalcpu");
        m->l2_bytes = nd_sysctl_i64("hw.perflevel0.l2cachesize");
        m->l1d_bytes = nd_sysctl_i64("hw.perflevel0.l1dcachesize");
        m->l1i_bytes = nd_sysctl_i64("hw.perflevel0.l1icachesize");
    }
    if (m->l1d_bytes == 0)
        m->l1d_bytes = nd_sysctl_i64("hw.l1dcachesize");
    if (m->l1i_bytes == 0)
        m->l1i_bytes = nd_sysctl_i64("hw.l1icachesize");
    if (m->l2_bytes == 0)
        m->l2_bytes = nd_sysctl_i64("hw.l2cachesize");
    m->l3_bytes = nd_sysctl_i64("hw.l3cachesize");

#  if defined(ND_ARM64)
    m->isa[ND_ISA_NEON] = 1;
    m->isa[ND_ISA_FP16] = (unsigned char)(nd_sysctl_i64("hw.optional.arm.FEAT_FP16") != 0);
    m->isa[ND_ISA_DOTPROD] = (unsigned char)(nd_sysctl_i64("hw.optional.arm.FEAT_DotProd") != 0);
    m->isa[ND_ISA_I8MM] = (unsigned char)(nd_sysctl_i64("hw.optional.arm.FEAT_I8MM") != 0);
    m->isa[ND_ISA_BF16] = (unsigned char)(nd_sysctl_i64("hw.optional.arm.FEAT_BF16") != 0);
    m->isa[ND_ISA_SME] = (unsigned char)(nd_sysctl_i64("hw.optional.arm.FEAT_SME") != 0);
    nd_copy(m->isa_source, sizeof m->isa_source, "sysctl hw.optional.arm");
#  endif
}

#endif /* __APPLE__ */

/* ========================================================================================== */
/* Entry points                                                                                */
/* ========================================================================================== */

static void nd_probe_compiler(nd_bench_machine *m)
{
#if defined(__clang__)
#  if defined(__apple_build_version__)
    snprintf(m->compiler, sizeof m->compiler, "Apple clang %s", __clang_version__);
    snprintf(m->compiler_tag, sizeof m->compiler_tag, "appleclang%d", __clang_major__);
#  else
    snprintf(m->compiler, sizeof m->compiler, "clang %s", __clang_version__);
    snprintf(m->compiler_tag, sizeof m->compiler_tag, "clang%d", __clang_major__);
#  endif
#elif defined(__GNUC__)
    snprintf(m->compiler, sizeof m->compiler, "gcc %s", __VERSION__);
    snprintf(m->compiler_tag, sizeof m->compiler_tag, "gcc%d", __GNUC__);
#elif defined(_MSC_VER)
    snprintf(m->compiler, sizeof m->compiler, "MSVC %d.%02d.%05d", _MSC_VER / 100, _MSC_VER % 100,
             (int)(_MSC_FULL_VER % 100000));
    snprintf(m->compiler_tag, sizeof m->compiler_tag, "msvc%d", _MSC_VER);
#else
    nd_copy(m->compiler, sizeof m->compiler, "unknown");
    nd_copy(m->compiler_tag, sizeof m->compiler_tag, "cc");
#endif
    nd_trim(m->compiler);
}

void nd_bench_machine_probe(nd_bench_machine *m)
{
    memset(m, 0, sizeof *m);
#if defined(_WIN32)
    nd_copy(m->os, sizeof m->os, "windows");
#elif defined(__APPLE__)
    nd_copy(m->os, sizeof m->os, "macos");
#elif defined(__linux__)
    nd_copy(m->os, sizeof m->os, "linux");
#else
    nd_copy(m->os, sizeof m->os, "other");
#endif
#if defined(ND_X86)
    nd_copy(m->arch, sizeof m->arch, "x64");
#elif defined(ND_ARM64)
    nd_copy(m->arch, sizeof m->arch, "arm64");
#else
    nd_copy(m->arch, sizeof m->arch, "other");
#endif
    nd_copy(m->isa_source, sizeof m->isa_source, "none");
    m->cache_ref_cpu = nd_bench_pick_cpu();
    if (m->cache_ref_cpu < 0)
        m->cache_ref_cpu = 0;
    nd_probe_compiler(m);
#if defined(ND_X86)
    nd_probe_x86(m);
#endif
#if defined(_WIN32)
    nd_probe_windows(m);
#elif defined(__linux__)
    nd_probe_linux(m);
#elif defined(__APPLE__)
    nd_probe_macos(m);
#endif
    if (m->cpu_brand[0] == '\0')
        nd_copy(m->cpu_brand, sizeof m->cpu_brand, "unknown cpu");
    nd_bench_cpu_slug(m->cpu_brand, m->cpu_slug, sizeof m->cpu_slug);
    snprintf(m->machine_id, sizeof m->machine_id, "%s-%s-%s", m->os, m->arch, m->cpu_slug);
}

void nd_bench_machine_json(nd_json *j, const char *key, const nd_bench_machine *m)
{
    int i, first_isa, last_isa;
    nd_json_begin_object(j, key);
    nd_json_str(j, "machine_id", m->machine_id);
    nd_json_str(j, "os", m->os);
    nd_json_str(j, "arch", m->arch);
    nd_json_str(j, "cpu_brand", m->cpu_brand);
    nd_json_str(j, "cpu_slug", m->cpu_slug);
    nd_json_int(j, "logical_cpus", m->logical_cpus);
    nd_json_int(j, "physical_cores", m->physical_cores);
    nd_json_int(j, "perf_cores", m->perf_cores);
    nd_json_int(j, "efficiency_cores", m->efficiency_cores);
    nd_json_begin_object(j, "caches");
    nd_json_int(j, "reference_cpu", m->cache_ref_cpu);
    nd_json_int(j, "l1d_bytes", m->l1d_bytes);
    nd_json_int(j, "l1i_bytes", m->l1i_bytes);
    nd_json_int(j, "l2_bytes", m->l2_bytes);
    nd_json_int(j, "l2_instances", m->l2_instances);
    nd_json_int(j, "l3_bytes", m->l3_bytes);
    nd_json_int(j, "l3_instances", m->l3_instances);
    nd_json_end_object(j);
    nd_json_str(j, "isa_source", m->isa_source);
    nd_json_begin_object(j, "isa");
#if defined(ND_ARM64)
    first_isa = ND_ISA_NEON;
    last_isa = ND_ISA_COUNT;
#else
    first_isa = 0;
    last_isa = ND_ISA_NEON;
#endif
    for (i = first_isa; i < last_isa; ++i)
        nd_json_bool(j, nd_isa_name(i), m->isa[i]);
    nd_json_end_object(j);
    if (m->sve_vector_bytes > 0)
        nd_json_int(j, "sve_vector_bytes", m->sve_vector_bytes);
    nd_json_str(j, "compiler", m->compiler);
    nd_json_end_object(j);
}
