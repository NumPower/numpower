/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#lifecycle
 * References: php-src headers and the documented Zend API (zend_modules.h, zend_ini.h, zend_API.h,
 *             zend_alloc.h, main/php_main.h); Windows API documentation (GetModuleHandleExA,
 *             GetProcAddress);
 *             POSIX dlsym(3); Intel SDM Vol. 2A (through the core's CPU detection)
 */

/*
 * The module: INI entries, class registration, the module life cycle, ISA selection, the run-time
 * lookup of the fallible request allocator, module information and the two functions that do not
 * belong to the spike files (NumPower\Debug\liveObjects and NumPower\Spike\engineInfo).
 *
 * Module-scope statics here are written only during MINIT (and never again), which makes them
 * safe to read from every thread under ZTS without locks (docs/spec/build.md#isa-tiers).
 *
 * This file does not include config.h: the build defines COMPILE_DL_NUMPOWER for shared builds.
 */

#include "nd_php.h"
#include "numpower_arginfo.h"
#include "spike/spike.h"
#include "../core/dispatch.h"

ZEND_DECLARE_MODULE_GLOBALS(numpower)

#if defined(ZTS) && defined(COMPILE_DL_NUMPOWER)
ZEND_TSRMLS_CACHE_DEFINE()
#endif

zend_class_entry *numpower_ce_ndarray;
zend_class_entry *numpower_ce_operator;
zend_class_entry *numpower_ce_arithmetic_operand;

/* The hooks the module entry lists (declared here for -Wmissing-prototypes). */
PHP_MINIT_FUNCTION(numpower);
PHP_MSHUTDOWN_FUNCTION(numpower);
PHP_RINIT_FUNCTION(numpower);
PHP_RSHUTDOWN_FUNCTION(numpower);
PHP_MINFO_FUNCTION(numpower);
ZEND_MODULE_POST_ZEND_DEACTIVATE_D(numpower);
/* The globals constructor and destructor are spelled out, not declared with PHP_GINIT_FUNCTION:
 * that macro names its parameter numpower_globals, which hides the global of the same name in
 * non-ZTS builds, and its typed parameter forces a cast to the module entry's void * parameter
 * (a call through a mismatched function type, which Clang's strict cast check rejects). */
void ZEND_MODULE_GLOBALS_CTOR_N(numpower)(void *raw_globals);
void ZEND_MODULE_GLOBALS_DTOR_N(numpower)(void *raw_globals);

/* INI entries (docs/spec/binding.md#lifecycle). The spike entries are removed with the spike. */

#if defined(_MSC_VER)
/* C4232: the table holds the address of a dllimport function (OnUpdateString, OnUpdateLong) in a
 * static initialiser. Every PHP extension declares its INI entries this way; the identity of the
 * address does not matter here. */
#pragma warning(push)
#pragma warning(disable : 4232)
#endif
PHP_INI_BEGIN()
    STD_PHP_INI_ENTRY("numpower.isa", "auto", PHP_INI_SYSTEM, OnUpdateString, isa_ini,
                      zend_numpower_globals, numpower_globals)
    STD_PHP_INI_ENTRY("numpower.spike_probe", "0", PHP_INI_SYSTEM, OnUpdateLong, spike_probe,
                      zend_numpower_globals, numpower_globals)
    STD_PHP_INI_ENTRY("numpower.spike_move", "0", PHP_INI_SYSTEM, OnUpdateLong, spike_move,
                      zend_numpower_globals, numpower_globals)
    STD_PHP_INI_ENTRY("numpower.spike_predicate_reps", "0", PHP_INI_SYSTEM, OnUpdateLong,
                      spike_predicate_reps, zend_numpower_globals, numpower_globals)
    STD_PHP_INI_ENTRY("numpower.spike_warn", "0", PHP_INI_SYSTEM, OnUpdateLong, spike_warn,
                      zend_numpower_globals, numpower_globals)
PHP_INI_END()
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

/* ISA selection (docs/spec/build.md#isa-override). */

/* The one kernel table of the process: filled at MINIT, read-only afterwards. */
static nd_kernel_table numpower_kernels;

static nd_isa_tier numpower_isa_used;       /* the tier of numpower_kernels (not when none) */
static bool numpower_isa_none;              /* no kernel tier could be filled: nothing is in use */
static nd_isa_tier numpower_isa_requested;  /* the tier asked for; meaningless when auto */
static bool numpower_isa_requested_auto = true;
static const char *numpower_isa_source = "auto"; /* "env", "ini" or "auto" */
static bool numpower_isa_capped;            /* the used tier is below the requested one */

/* Every tier name the core knows, lowest first; the compiled ones are listed in the reports. */
static const nd_isa_tier numpower_all_tiers[] = {ND_ISA_X86_64, ND_ISA_X86_64_V2, ND_ISA_X86_64_V3,
                                                 ND_ISA_X86_64_V4, ND_ISA_AARCH64};

const nd_kernel_table *nd_php_kernels(void) {
    return &numpower_kernels;
}

/* The tier below `tier` in the fallback order; the baseline tiers have none and return themselves. */
static nd_isa_tier numpower_isa_next_lower(nd_isa_tier tier) {
    switch (tier) {
    case ND_ISA_X86_64_V4:
        return ND_ISA_X86_64_V3;
    case ND_ISA_X86_64_V3:
        return ND_ISA_X86_64_V2;
    case ND_ISA_X86_64_V2:
        return ND_ISA_X86_64;
    case ND_ISA_X86_64:
    case ND_ISA_AARCH64:
    default:
        return tier;
    }
}

/*
 * Copy untrusted text for a message: printable ASCII only (anything else becomes '?'), at most
 * cap - 1 bytes, "..." at the end when it was cut. cap must be at least 8.
 */
static void numpower_printable(const char *text, char *out, size_t cap) {
    size_t i = 0;
    size_t limit = cap - 4; /* room for "..." and the terminator */

    while (i < limit && text[i] != '\0') {
        unsigned char c = (unsigned char)text[i];

        out[i] = (c >= 0x20 && c <= 0x7e) ? (char)c : '?';
        i++;
    }
    if (text[i] != '\0') {
        out[i++] = '.';
        out[i++] = '.';
        out[i++] = '.';
    }
    out[i] = '\0';
}

#if defined(_WIN32)
/*
 * The text of NUMPOWER_ISA, or NULL when the variable is unset or empty. Windows reads it through
 * the Win32 API: the UCRT marks getenv() as deprecated and the warning level is not lowered.
 *
 * The value goes into buf (cap bytes, at least 8). A value that does not fit is never parsed: it
 * sets *too_long, and buf then holds a printable, truncated copy of it for the message that
 * reports it as an invalid tier.
 */
static const char *numpower_env_isa(char *buf, size_t cap, bool *too_long) {
    DWORD len = GetEnvironmentVariableA("NUMPOWER_ISA", buf, (DWORD)cap);

    *too_long = false;
    if (len == 0) {
        return NULL;
    }
    if (len < cap) {
        return buf;
    }

    /* After a read that did not fit the contents of buf are undefined, and len is the size the
     * value needs (terminator included): read it again into a block of that size, only to copy
     * the start of it into buf. The read is repeated, so a variable that changed in between
     * shows as "...". */
    *too_long = true;
    {
        char *whole = emalloc(len);
        DWORD got = GetEnvironmentVariableA("NUMPOWER_ISA", whole, len);

        numpower_printable((got > 0 && got < len) ? whole : "...", buf, cap);
        efree(whole);
    }
    return buf;
}
#endif

static void numpower_isa_select(void) {
#if defined(_WIN32)
    char env_buf[64];
    bool env_too_long = false;
    const char *env = numpower_env_isa(env_buf, sizeof env_buf, &env_too_long);
#else
    const bool env_too_long = false; /* getenv() has no length limit */
    const char *env = getenv("NUMPOWER_ISA");
#endif
    const char *ini = ND_G(isa_ini);
    const char *text = NULL;
    const char *where = NULL;
    const char *source = "auto";
    bool from_env = false;
    nd_isa_tier requested = ND_ISA_X86_64;
    bool is_auto = true;
    bool capped = false;
    nd_isa_tier best;
    nd_isa_tier wanted;
    nd_isa_tier used;
    bool filled = false;

    /* The environment wins when it is set and not empty; otherwise the INI entry decides. */
    if (env != NULL && env[0] != '\0') {
        text = env;
        where = "the environment variable NUMPOWER_ISA";
        source = "env";
        from_env = true;
    } else if (ini != NULL && ini[0] != '\0') {
        text = ini;
        where = "the INI setting numpower.isa";
        source = "ini";
    }

    if (text != NULL) {
        if (env_too_long || !nd_isa_parse(text, strlen(text), &requested, &is_auto)) {
            char shown[64];

            numpower_printable(text, shown, sizeof shown);
            php_error_docref(NULL, E_CORE_WARNING, "Invalid ISA tier \"%s\" in %s; using auto",
                             shown, where);
            is_auto = true;
        } else if (is_auto && !from_env) {
            /* An INI request for auto is no override; an environment request for auto is one. */
            source = "auto";
        }
    }

    best = nd_isa_best(nd_cpu_detect());
    wanted = nd_isa_resolve(is_auto, requested, best, &capped);
    if (capped) {
        php_error_docref(NULL, E_CORE_WARNING,
                         "ISA tier %s was requested but this CPU or operating system supports "
                         "at most %s; using %s",
                         nd_isa_name(requested), nd_isa_name(wanted), nd_isa_name(wanted));
    }

    /* A tier whose kernels were not compiled in falls back to the best compiled one below it. */
    used = wanted;
    for (;;) {
        nd_isa_tier lower;

        if (nd_kernel_table_fill(&numpower_kernels, used)) {
            filled = true;
            break;
        }
        lower = numpower_isa_next_lower(used);
        if (lower == used) {
            break; /* the baseline is always compiled; this cannot happen in a correct build */
        }
        used = lower;
    }
    if (!filled) {
        php_error_docref(NULL, E_CORE_WARNING, "No kernel tier is available in this build");
    } else if (used != wanted) {
        php_error_docref(NULL, E_CORE_WARNING,
                         "ISA tier %s is not built into this binary; using %s",
                         nd_isa_name(wanted), nd_isa_name(used));
        capped = true;
    }

    numpower_isa_used = used;
    numpower_isa_none = !filled;
    numpower_isa_requested = requested;
    numpower_isa_requested_auto = is_auto;
    numpower_isa_source = source;
    numpower_isa_capped = capped;
}

static const char *numpower_isa_used_name(void) {
    return numpower_isa_none ? "none" : nd_isa_name(numpower_isa_used);
}

static const char *numpower_isa_requested_name(void) {
    return numpower_isa_requested_auto ? "auto" : nd_isa_name(numpower_isa_requested);
}

/* Append text to buf (capacity cap) at len; text that does not fit is dropped. Returns the new length. */
static size_t numpower_append(char *buf, size_t cap, size_t len, const char *text) {
    size_t n = strlen(text);

    if (len + n + 1 > cap) {
        return len;
    }
    memcpy(buf + len, text, n + 1);
    return len + n;
}

/* The compiled tiers as "x86-64, x86-64-v2, ...". */
static void numpower_compiled_list(char *buf, size_t cap) {
    size_t len = 0;
    size_t i;

    buf[0] = '\0';
    for (i = 0; i < sizeof numpower_all_tiers / sizeof numpower_all_tiers[0]; i++) {
        if (nd_isa_compiled(numpower_all_tiers[i])) {
            if (len > 0) {
                len = numpower_append(buf, cap, len, ", ");
            }
            len = numpower_append(buf, cap, len, nd_isa_name(numpower_all_tiers[i]));
        }
    }
}

/* Fallible allocator and out-of-memory flag (docs/spec/binding.md#version-gates). */

static nd_femalloc_fn numpower_femalloc;
static const char *numpower_femalloc_symbol;
static bool numpower_oom_flag_readable;

nd_femalloc_fn nd_php_femalloc(void) {
    return numpower_femalloc;
}

const char *nd_php_femalloc_symbol(void) {
    return numpower_femalloc_symbol;
}

bool nd_php_oom_flag_readable(void) {
    return numpower_oom_flag_readable;
}

bool nd_php_has_oom(void) {
#ifdef ZEND_HAS_OOM
    return numpower_oom_flag_readable && nd_php_read_oom_flag();
#else
    return false;
#endif
}

/*
 * Look for the fallible allocator in the running PHP. The module may load into a different patch
 * release than the one whose headers it was built against, so the answer is found at run time.
 * Every release the module accepts (8.4.28, 8.5.13 and 8.6 or later) exports the allocator, so on
 * those the lookup succeeds; the NULL result stays a state the callers handle.
 */
static void numpower_find_femalloc(void) {
    numpower_femalloc = NULL;
    numpower_femalloc_symbol = NULL;

#if defined(_WIN32)
    {
        /* ZEND_FASTCALL is __vectorcall on x64, which decorates the exported name with the size of
         * the parameters in bytes: 8 for the size argument of a release build, 40 when a debug
         * build adds file, line, original file and original line. */
        static const char *const names[] = {"_femalloc", "_femalloc@@8", "_femalloc@@40"};
        HMODULE core = NULL;
        size_t i;

        /* The PHP core is the module that holds _emalloc. */
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               (LPCSTR)(void *)&_emalloc, &core) != 0) {
            for (i = 0; i < sizeof names / sizeof names[0]; i++) {
                FARPROC found = GetProcAddress(core, names[i]);

                if (found != NULL) {
                    /* Through memcpy: no cast between unrelated function pointer types. */
                    memcpy((void *)&numpower_femalloc, (const void *)&found,
                           sizeof numpower_femalloc);
                    numpower_femalloc_symbol = names[i];
                    break;
                }
            }
        }
    }
#else
    {
        void *found = dlsym(RTLD_DEFAULT, "_femalloc");

        if (found != NULL) {
            memcpy((void *)&numpower_femalloc, (const void *)&found, sizeof numpower_femalloc);
            numpower_femalloc_symbol = "_femalloc";
        }
    }
#endif
}

#ifdef ZEND_HAS_OOM
/* The first release of each branch that has the out-of-memory flag in its executor globals. Every
 * release the module accepts has it; the table stays so that the answer is derived, not assumed. */
static bool numpower_oom_release(unsigned int id) {
    switch (id / 100U) {
    case 804U:
        return id >= 80427U;
    case 805U:
        return id >= 80512U;
    default:
        return id >= 80600U; /* 8.6 and every later branch */
    }
}
#endif

static void numpower_decide_oom_flag(void) {
#ifdef ZEND_HAS_OOM
    numpower_oom_flag_readable = numpower_oom_release(php_version_id());
#else
    /* Headers from before the change (8.4.26, 8.5.11 and older): the flag does not exist at compile
     * time, whatever PHP the module is loaded into. */
    numpower_oom_flag_readable = false;
#endif
}

/* Minimum PHP patch release (docs/spec/binding.md#version-gates). */

/* Set once the running engine has passed the check below; engineInfo() reports it. */
static bool numpower_engine_accepted;

/* The first branch the module supports: PHP 8.4. Every older PHP is refused as a whole. */
#define NUMPOWER_FIRST_BRANCH_ID 80400U

/*
 * The first release of the running branch that the module accepts, or 0 when every release of the
 * branch is accepted. The JIT of the 8.4 releases before 8.4.28 and of the 8.5 releases before
 * 8.5.13 calls its helper for property increments and decrements without storing the current
 * opline, so a TypeError thrown by an object handler there leaks the operand or crashes the
 * process. 8.6 and every later branch are not affected. PHP 8.3 and older never reach this table:
 * the function JIT of 8.3 corrupts memory when an exception is thrown during a property increment
 * or decrement, no 8.3 release fixes that, and numpower_check_engine() refuses them first.
 */
static unsigned int numpower_branch_floor(unsigned int id) {
    switch (id / 100U) {
    case 804U:
        return 80428U;
    case 805U:
        return 80513U;
    default:
        return 0U;
    }
}

/*
 * Check the running engine, not the headers this file was compiled against: a module built against
 * newer headers can be loaded into an older patch release of the same branch. A refusal is reported
 * at error level (E_ERROR, not E_CORE_ERROR: the latter exits the process on the spot, before the
 * caller can return FAILURE). While the engine starts, the message is printed and the caller
 * returns FAILURE; the engine then ends startup with its own "Unable to start" line. Under dl() the
 * engine stops the script at the message.
 *
 * A module built against 8.4 or newer headers cannot load into PHP 8.3 or older at all (the module
 * API number differs), so the first refusal below is a second line of defence behind the engine's
 * own check and behind the header and configure-time guards.
 */
static bool numpower_check_engine(void) {
    const unsigned int running = php_version_id();
    const unsigned int minimum = numpower_branch_floor(running);

    if (running < NUMPOWER_FIRST_BRANCH_ID) {
        const unsigned int first = numpower_branch_floor(NUMPOWER_FIRST_BRANCH_ID);

        php_error_docref(NULL, E_ERROR,
                         "NumPower requires PHP %u.%u.%u or later, but PHP %s is running: PHP %u.%u "
                         "is not supported",
                         NUMPOWER_FIRST_BRANCH_ID / 10000U, (first / 100U) % 100U, first % 100U,
                         php_version(), running / 10000U, (running / 100U) % 100U);
        return false;
    }
    if (running < minimum) {
        php_error_docref(NULL, E_ERROR,
                         "NumPower requires PHP %u.%u.%u or later on the %u.%u branch, but PHP %s "
                         "is running: its JIT mishandles errors thrown during property increments",
                         minimum / 10000U, (minimum / 100U) % 100U, minimum % 100U,
                         minimum / 10000U, (minimum / 100U) % 100U, php_version());
        return false;
    }
    numpower_engine_accepted = true;
    return true;
}

/* Life cycle (docs/spec/binding.md#lifecycle). */

void ZEND_MODULE_GLOBALS_CTOR_N(numpower)(void *raw_globals) {
    zend_numpower_globals *globals = raw_globals;

#ifdef ZTS
    ZEND_TSRMLS_CACHE_UPDATE();
#endif
    *globals = (zend_numpower_globals){0};
    numpower_spike_ginit(&globals->spike_state);
}

void ZEND_MODULE_GLOBALS_DTOR_N(numpower)(void *raw_globals) {
    zend_numpower_globals *globals = raw_globals;

    numpower_spike_gshutdown(globals->spike_state);
    globals->spike_state = NULL;
}

PHP_MINIT_FUNCTION(numpower) {
    (void)type;

    /* First, before anything is registered or allocated: an engine below the floor is refused. */
    if (!numpower_check_engine()) {
        return FAILURE;
    }

    REGISTER_INI_ENTRIES();

    numpower_ce_ndarray = register_class_NumPower_NDArray(
        zend_ce_arrayaccess, zend_ce_aggregate, zend_ce_countable, zend_ce_stringable);
    numpower_ce_operator = register_class_NumPower_Operator();
    numpower_ce_arithmetic_operand = register_class_NumPower_ArithmeticOperand();
    numpower_spike_minit(module_number);

    numpower_isa_select();
    numpower_find_femalloc();
    numpower_decide_oom_flag();
    return SUCCESS;
}

PHP_MSHUTDOWN_FUNCTION(numpower) {
    (void)type;

    UNREGISTER_INI_ENTRIES();
    return SUCCESS;
}

PHP_RINIT_FUNCTION(numpower) {
    (void)type;
    (void)module_number;

#ifdef ZTS
    ZEND_TSRMLS_CACHE_UPDATE();
#endif
    numpower_spike_rinit();
#if ND_DEBUG
    if (ND_G(live_objects) != 0) {
        (void)fprintf(stderr,
                      "numpower: " ZEND_LONG_FMT " NDArray objects survived the previous request\n",
                      ND_G(live_objects));
    }
#endif
    return SUCCESS;
}

PHP_RSHUTDOWN_FUNCTION(numpower) {
    /* No memory work here: the objects that outlive the script are still alive at this point. */
    (void)type;
    (void)module_number;
    return SUCCESS;
}

ZEND_MODULE_POST_ZEND_DEACTIVATE_D(numpower) {
#if ND_DEBUG
    /*
     * Objects that the engine's final object sweep freed after it had stopped (EG(active) is already 0 there):
     * they were still referenced when the script ended, held by a global inside an array, a static variable or
     * property, a constant, a cycle, or leaked through a refcount bug. That alone is not a leak, so the message
     * only reports what was found. The leak evidence is the live-object epilogue of the tests and the check in
     * RINIT (live_objects is not 0 at the next request). Report without raising or allocating.
     */
    if (ND_G(swept_objects) > 0) {
        (void)fprintf(stderr,
                      "numpower: " ZEND_LONG_FMT " NDArray objects were still alive at shutdown\n",
                      ND_G(swept_objects));
        ND_G(swept_objects) = 0;
    }
#endif
    return SUCCESS;
}

/* Module information. */

static const char *numpower_yes_no(bool value) {
    return value ? "yes" : "no";
}

PHP_MINFO_FUNCTION(numpower) {
    char compiled[96];
    zend_long optimization_level;

    numpower_compiled_list(compiled, sizeof compiled);

    php_info_print_table_start();
    php_info_print_table_header(2, "numpower support", "enabled");
    php_info_print_table_row(2, "version", PHP_NUMPOWER_VERSION);
    php_info_print_table_row(2, "ISA tier used", numpower_isa_used_name());
    php_info_print_table_row(2, "ISA tier requested", numpower_isa_requested_name());
    php_info_print_table_row(2, "ISA override source", numpower_isa_source);
    php_info_print_table_row(2, "ISA tiers compiled", compiled);
    php_info_print_table_row(2, "_femalloc symbol",
                             numpower_femalloc_symbol != NULL ? numpower_femalloc_symbol : "not found");
    php_info_print_table_row(2, "out-of-memory flag readable",
                             numpower_yes_no(numpower_oom_flag_readable));
    php_info_print_table_row(2, "ND_DEBUG", numpower_yes_no(ND_DEBUG != 0));
    php_info_print_table_row(2, "ZEND_DEBUG", numpower_yes_no(ZEND_DEBUG != 0));
#ifdef ZTS
    php_info_print_table_row(2, "ZTS", "yes");
#else
    php_info_print_table_row(2, "ZTS", "no");
#endif

    /* Bit 16 of opcache.optimization_level (ignore overloading) breaks operators on objects. */
    optimization_level = zend_ini_long("opcache.optimization_level",
                                       sizeof("opcache.optimization_level") - 1, 0);
    if (((uint64_t)optimization_level & (UINT64_C(1) << 16)) != 0) {
        php_info_print_table_row(2, "warning",
                                 "opcache.optimization_level has bit 16 set (ignore overloading): "
                                 "operators on NumPower objects will not work");
    }
    php_info_print_table_end();

    DISPLAY_INI_ENTRIES();
}

/* Functions (the spike files hold the others). */

ZEND_FUNCTION(NumPower_Debug_liveObjects) {
    ZEND_PARSE_PARAMETERS_NONE();

    RETURN_LONG(ND_G(live_objects));
}

/* Spike (removed when the binding lands): what the engine and the module resolved at startup. */
ZEND_FUNCTION(NumPower_Spike_engineInfo) {
    size_t i;
    zval list;

    ZEND_PARSE_PARAMETERS_NONE();

    array_init(return_value);
    add_assoc_long(return_value, "php_version_id", (zend_long)php_version_id());
    add_assoc_bool(return_value, "php_version_floor_ok", numpower_engine_accepted);
#ifdef ZTS
    add_assoc_bool(return_value, "zts", true);
#else
    add_assoc_bool(return_value, "zts", false);
#endif
    add_assoc_bool(return_value, "zend_debug", ZEND_DEBUG != 0);
    add_assoc_bool(return_value, "nd_debug", ND_DEBUG != 0);
    add_assoc_string(return_value, "sapi", sapi_module.name != NULL ? sapi_module.name : "");
    add_assoc_string(return_value, "isa", numpower_isa_used_name());
    add_assoc_string(return_value, "isa_requested", numpower_isa_requested_name());
    add_assoc_string(return_value, "isa_source", numpower_isa_source);
    add_assoc_bool(return_value, "isa_capped", numpower_isa_capped);

    array_init(&list);
    for (i = 0; i < sizeof numpower_all_tiers / sizeof numpower_all_tiers[0]; i++) {
        if (nd_isa_compiled(numpower_all_tiers[i])) {
            add_next_index_string(&list, nd_isa_name(numpower_all_tiers[i]));
        }
    }
    add_assoc_zval(return_value, "isa_compiled", &list);

    if (numpower_femalloc_symbol != NULL) {
        add_assoc_string(return_value, "femalloc", numpower_femalloc_symbol);
    } else {
        add_assoc_null(return_value, "femalloc");
    }
    add_assoc_bool(return_value, "oom_flag_readable", numpower_oom_flag_readable);
    add_assoc_long(return_value, "object_size", (zend_long)numpower_spike_object_size());
    add_assoc_long(return_value, "object_alloc_size", (zend_long)numpower_spike_object_alloc_size());
}

/* Module entry. */

zend_module_entry numpower_module_entry = {
    STANDARD_MODULE_HEADER,
    "numpower",
    ext_functions,
    PHP_MINIT(numpower),
    PHP_MSHUTDOWN(numpower),
    PHP_RINIT(numpower),
    PHP_RSHUTDOWN(numpower),
    PHP_MINFO(numpower),
    PHP_NUMPOWER_VERSION,
    PHP_MODULE_GLOBALS(numpower),
    PHP_GINIT(numpower),
    PHP_GSHUTDOWN(numpower),
    ZEND_MODULE_POST_ZEND_DEACTIVATE_N(numpower),
    STANDARD_MODULE_PROPERTIES_EX};

#ifdef COMPILE_DL_NUMPOWER
ZEND_DLEXPORT zend_module_entry *get_module(void);
ZEND_GET_MODULE(numpower)
#endif
