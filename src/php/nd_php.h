/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#lifecycle
 * References: php-src headers and the documented Zend API (php.h, zend_API.h, zend_modules.h);
 *             GCC and Clang manuals (diagnostic pragmas); MSVC documentation (pragma warning)
 */

/*
 * The only file in src/php that includes PHP headers. Every binding translation unit includes
 * this header first and includes core headers (nd_common.h and friends) only afterwards: the
 * core bans the C allocator names with a poison pragma, and the PHP headers mention those names
 * in their own code.
 *
 * The PHP headers are wrapped in diagnostic push and pop pragmas. The build systems already mark
 * the PHP include directories as external or system headers (docs/spec/build.md#warnings); the
 * pragmas are a second line of defence for warnings that survive that treatment.
 *
 * Besides the PHP headers, the platform header that the _femalloc lookup needs is included here
 * too (windows.h on Windows, dlfcn.h elsewhere), for the same reason: it has to come before the
 * core's raw-allocation ban.
 */

#ifndef ND_PHP_H
#define ND_PHP_H

/* PHP 8.3 and older are not supported (docs/spec/binding.md#version-gates). The version header is
 * tiny and has no dependencies, so the check comes before anything else in the PHP headers can fail
 * with a less helpful message. */
#include "php_version.h"
#if PHP_VERSION_ID < 80400
#error "NumPower needs the headers of PHP 8.4 or later; PHP 8.3 and older are not supported"
#endif

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
/* The warnings of the binding set that fire inside the PHP headers when they are not treated as
 * system headers (open check S13, measured with GCC 14, Clang 23 and clang-cl 23 on 8.4 to 8.6). */
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wundef"
#if defined(__clang__)
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wconditional-uninitialized"
#else
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#endif

#include "php.h"
#include "php_ini.h"
#include "ext/standard/info.h"
#include "zend_exceptions.h"
#include "zend_interfaces.h"
#include "zend_enum.h"
#include "zend_smart_str.h"
#include "zend_operators.h"
#include "zend_execute.h"
#include "zend_observer.h"
#include "zend_fibers.h"
#include "SAPI.h"
#include "main/php_main.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

/* True when the PHP headers this file was compiled against are at least version id (80400 ...). */
#define ND_PHP_AT_LEAST(id) (PHP_VERSION_ID >= (id))

/* The module globals, the ND_G accessor and the declarations shared by the binding files. */
#include "php_numpower.h"

/*
 * The engine's delayed out-of-memory flag, read without any check: callers use nd_php_has_oom(),
 * which first makes sure the running PHP has the flag. The macro does not exist in the headers of
 * releases from before the change, so this helper does not either.
 */
#ifdef ZEND_HAS_OOM
static inline bool nd_php_read_oom_flag(void) {
#if defined(__GNUC__) || defined(__clang__)
/* -Wsign-conversion fires inside the executor-globals offset arithmetic of the macro under ZTS
 * (GCC 14; Clang 23 as well when the PHP headers are not system headers). */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
    return ZEND_HAS_OOM();
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
}
#endif

/* Live-object counter (docs/spec/binding.md#leak-checks). Kept in every build. */

/* create_object calls this once per new array object. */
static inline void nd_php_live_inc(void) {
    ND_G(live_objects)++;
}

/*
 * free_obj calls this once per freed array object. engine_active is false when the engine has
 * already stopped, which is when its final object sweep frees what is still referenced at the end
 * of the script (held by globals inside arrays, static variables or properties, constants, cycles,
 * or leaked through a refcount bug): the object is then also counted as swept. A swept object is
 * not evidence of a leak by itself. The leak evidence is the live-object epilogue and the RINIT
 * check (live_objects is not 0 at the next request).
 */
static inline void nd_php_live_dec(bool engine_active) {
    ND_G(live_objects)--;
    if (!engine_active) {
        ND_G(swept_objects)++;
    }
}

#endif /* ND_PHP_H */
