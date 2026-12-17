/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#lifecycle
 * References: php-src headers and the documented Zend API (zend_modules.h, zend_API.h module
 *             globals macros, zend_alloc.h allocator prototypes)
 */

/*
 * Module declaration, module globals and the small interface that module.c offers to the rest of
 * the binding. Not included directly: include nd_php.h, which brings the PHP headers first and
 * this file after them.
 */

#ifndef PHP_NUMPOWER_H
#define PHP_NUMPOWER_H

#ifndef ND_PHP_H
#error "php_numpower.h needs the PHP headers: include nd_php.h instead"
#endif

#define PHP_NUMPOWER_VERSION "1.0.0-dev"

extern zend_module_entry numpower_module_entry;
#define phpext_numpower_ptr &numpower_module_entry

/* Module globals. One set per thread under ZTS. */

ZEND_BEGIN_MODULE_GLOBALS(numpower)
    char *isa_ini;                /* numpower.isa */
    zend_long live_objects;       /* NumPower array objects alive in this thread */
    zend_long swept_objects;      /* objects freed by the engine's final sweep (still referenced at the end) */
    zend_long spike_probe;        /* numpower.spike_probe (spike) */
    zend_long spike_move;         /* numpower.spike_move (spike) */
    zend_long spike_predicate_reps; /* numpower.spike_predicate_reps (spike) */
    zend_long spike_warn;         /* numpower.spike_warn (spike) */
    void *spike_state;            /* owned by the spike files through the spike hooks */
ZEND_END_MODULE_GLOBALS(numpower)

ZEND_EXTERN_MODULE_GLOBALS(numpower)

#define ND_G(v) ZEND_MODULE_GLOBALS_ACCESSOR(numpower, v)

#ifdef ZTS
ZEND_TSRMLS_CACHE_EXTERN()
#endif

/* Class entries, set during MINIT before the spike MINIT hook runs. */

extern zend_class_entry *numpower_ce_ndarray;
extern zend_class_entry *numpower_ce_operator;
extern zend_class_entry *numpower_ce_arithmetic_operand;

/* Kernel table, fallible allocator and out-of-memory flag (all resolved once, at MINIT). */

struct nd_kernel_table;

/* The kernel table of the tier in use. Written only during MINIT, read-only afterwards. */
const struct nd_kernel_table *nd_php_kernels(void);

/*
 * The fallible request allocator (returns NULL on failure) of PHP releases that have it, and
 * its type. The type spells the debug-build file and line parameters through the engine's own
 * macros, so it matches the symbol of the PHP core in the build the module is loaded into.
 */
typedef void *(ZEND_FASTCALL *nd_femalloc_fn)(size_t size ZEND_FILE_LINE_DC ZEND_FILE_LINE_ORIG_DC);

/* The fallible allocator, or NULL when the running PHP does not export one. */
nd_femalloc_fn nd_php_femalloc(void);

/* The symbol name that matched ("_femalloc", "_femalloc@@8" or "_femalloc@@40"), or NULL. */
const char *nd_php_femalloc_symbol(void);

/*
 * Whether the engine's delayed out-of-memory flag may be read: the headers define it and the
 * running PHP is at least the first patched release of its branch.
 */
bool nd_php_oom_flag_readable(void);

/* The engine's delayed out-of-memory flag; false whenever it is not readable. */
bool nd_php_has_oom(void);

#endif /* PHP_NUMPOWER_H */
