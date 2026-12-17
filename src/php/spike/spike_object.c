/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#handler-contract
 * References: php-src headers and the documented Zend API (zend_object_handlers.h, zend_objects_API.h,
 *             zend_iterators.h, zend_interfaces.h, zend_smart_str.h, zend_observer.h, zend_fibers.h,
 *             ZEND_METHOD, zend_throw_error); C11 (N1570) offsetof
 */

/*
 * Spike (removed when the binding lands): the NumPower\NDArray object over a one-dimensional float64
 * array, its handlers and its methods.
 *
 * The object model is permanent: the layout (spike_layout.h), the handler contracts of
 * docs/spec/binding.md#handler-contract, the leak counter and the fiber observer. The array is not:
 * it is a throwaway one-dimensional float64 array with at most 8 embedded elements.
 *
 * Rules every handler here follows: no user code, no warning or notice in the middle of a handler,
 * and an exception (never a fatal error) for every user mistake. Handlers other than the ones that must
 * not raise (free_obj, get_gc, and the isset, empty and dump paths) check that the object is
 * initialised first, because unserialisation can expose an object whose __unserialize has not run yet.
 */

#include "../nd_php.h"
#include "spike.h"
#include "spike_alloc.h"

/*
 * The parameter parsing macros (Z_PARAM_*) of a PHP built without ZEND_DEBUG assert through __builtin_assume.
 * Clang and clang-cl cannot see that the asserted conditions are free of side effects and report -Wassume for every
 * use, which the warnings-as-errors development build turns into an error. The binding never uses __builtin_assume
 * itself, so the warning is dropped for this file only: the push is here, the pop is the last line of the file.
 * Reason and reference: the warnings that fire inside PHP headers, open check S13 of docs/spec/build.md#open-checks.
 */
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wassume"
#endif

/* The handler tables. Written only during MINIT, read-only afterwards (safe to read from every thread). */
static zend_object_handlers nd_handlers;
static zend_object_handlers ao_handlers;

/* Small helpers. */

/* \OutOfBoundsException lives in the SPL; the class is looked up by name and never autoloaded. */
static zend_class_entry *spike_out_of_bounds_class(void) {
    zend_class_entry *ce = spike_class_by_lc_name("outofboundsexception", sizeof("outofboundsexception") - 1);

    return ce != NULL ? ce : zend_ce_exception;
}

static bool spike_is_init(const php_ndarray *nd) {
    return (nd->a.flags & SPIKE_ARR_INIT) != 0;
}

/* True when the object is initialised; otherwise throws \Error and returns false. */
static bool spike_require_init(const php_ndarray *nd) {
    if (UNEXPECTED(!spike_is_init(nd))) {
        zend_throw_error(NULL, "NDArray is not initialized");
        return false;
    }
    return true;
}

/* True when an array of this size can become a PHP list; otherwise throws \Error. */
static bool spike_require_list_size(const php_ndarray *nd) {
    if (UNEXPECTED((uint64_t)nd->a.size > (uint64_t)HT_MAX_SIZE)) {
        zend_throw_error(NULL, "NDArray is too large to be turned into a PHP array");
        return false;
    }
    return true;
}

/* A fresh packed list of the elements (the size has been checked with spike_require_list_size). */
static void spike_make_list(const php_ndarray *nd, zval *out) {
    int64_t i;

    array_init_size(out, (uint32_t)nd->a.size);
    for (i = 0; i < nd->a.size; i++) {
        add_next_index_double(out, nd->a.data[i]);
    }
}

/* Filling an array from PHP input (constructor, __unserialize, __set_state). */

/*
 * Check every element first, then allocate, then copy. Values are taken in iteration order and the keys
 * are ignored. `where` names the caller in messages. On failure an exception is set and nothing is
 * allocated (a failure of the allocation itself leaves the array untouched).
 */
static zend_result spike_fill_from_ht(php_ndarray *nd, HashTable *ht, const char *where) {
    zval *zv;
    zend_long position = 0;
    double *out;

    ZEND_HASH_FOREACH_VAL(ht, zv) {
        ZVAL_DEREF(zv);
        if (Z_TYPE_P(zv) != IS_LONG && Z_TYPE_P(zv) != IS_DOUBLE) {
            zend_type_error("%s: element at index " ZEND_LONG_FMT " must be int|float, %s given", where,
                            position, spike_type_name(zv));
            return FAILURE;
        }
        position++;
    }
    ZEND_HASH_FOREACH_END();

    if (!spike_array_alloc(nd, (size_t)zend_hash_num_elements(ht))) {
        return FAILURE;
    }

    out = nd->a.data;
    position = 0;
    ZEND_HASH_FOREACH_VAL(ht, zv) {
        ZVAL_DEREF(zv);
        out[position++] = Z_TYPE_P(zv) == IS_LONG ? (double)Z_LVAL_P(zv) : Z_DVAL_P(zv);
    }
    ZEND_HASH_FOREACH_END();
    return SUCCESS;
}

/* The state array of __unserialize and __set_state: the key "data" holds a list of int and float. */
static zend_result spike_load_state(php_ndarray *nd, HashTable *state, const char *where) {
    zval *data = zend_hash_str_find(state, "data", sizeof("data") - 1);

    if (data == NULL) {
        zend_value_error("%s: the array has no \"data\" key", where);
        return FAILURE;
    }
    ZVAL_DEREF(data);
    if (Z_TYPE_P(data) != IS_ARRAY) {
        zend_type_error("%s: \"data\" must be an array, %s given", where, spike_type_name(data));
        return FAILURE;
    }
    if (!zend_array_is_list(Z_ARRVAL_P(data))) {
        zend_value_error("%s: \"data\" must be a list", where);
        return FAILURE;
    }
    return spike_fill_from_ht(nd, Z_ARRVAL_P(data), where);
}

/* Object lifecycle: create_object, free_obj, clone_obj. */

/* A new, uninitialised object, as the allocation (the engine object is nd->std). */
static php_ndarray *spike_new_ndarray(zend_class_entry *ce) {
    php_ndarray *nd = (php_ndarray *)zend_object_alloc(sizeof(php_ndarray), ce);

    zend_object_std_init(&nd->std, ce);
    object_properties_init(&nd->std, ce);
    nd->std.handlers = &nd_handlers;
    GC_ADD_FLAGS(&nd->std, GC_NOT_COLLECTABLE);
#if ND_DEBUG
    nd->canary = ND_SPIKE_CANARY;
    nd->emb.magic = SPIKE_STORAGE_MAGIC;
    nd->emb.owner = (uintptr_t)nd;
#endif
    nd_php_live_inc();
    return nd;
}

static zend_object *spike_create_object(zend_class_entry *ce) {
    return &spike_new_ndarray(ce)->std;
}

static void spike_free_obj(zend_object *object) {
    php_ndarray *nd = spike_nd_from_obj(object);

#if ND_DEBUG
    if (nd->canary != ND_SPIKE_CANARY || nd->emb.magic != SPIKE_STORAGE_MAGIC) {
        nd_panic("NDArray object header is corrupted");
    }
#endif
    spike_array_release(&nd->a);
    /* An object that the engine's final sweep frees (engine no longer active) is counted as swept: a report only. */
    nd_php_live_dec(spike_engine_active());
    zend_object_std_dtor(&nd->std);
}

/* Always returns a valid object (the 8.4 engine does not check for NULL); on failure it is empty. */
static zend_object *spike_clone_obj(zend_object *old_object) {
    const php_ndarray *src = spike_nd_from_obj(old_object);
    php_ndarray *dst = spike_new_ndarray(old_object->ce);

    zend_objects_clone_members(&dst->std, old_object);
    if (spike_require_init(src) && spike_array_alloc(dst, (size_t)src->a.size)) {
        memcpy(dst->a.data, src->a.data, (size_t)src->a.size * sizeof(double));
    }
    return &dst->std;
}

/* Dimension access. */

typedef enum spike_index_status {
    SPIKE_INDEX_OK = 0,
    SPIKE_INDEX_ERROR,        /* an exception has been thrown */
    SPIKE_INDEX_OUT_OF_RANGE  /* no exception: the caller decides */
} spike_index_status;

/*
 * Turn an offset (already dereferenced) into an element index. A negative offset counts from the end.
 * A type other than int throws \TypeError. With throw_range set, an out-of-range offset throws
 * \OutOfBoundsException; without it, SPIKE_INDEX_OUT_OF_RANGE is returned silently.
 */
static spike_index_status spike_resolve_index(const php_ndarray *nd, const zval *offset, bool throw_range,
                                              zend_long *idx) {
    zend_long position;

    if (Z_TYPE_P(offset) != IS_LONG) {
        zend_type_error("NDArray offset must be int, %s given", spike_type_name(offset));
        return SPIKE_INDEX_ERROR;
    }
    position = Z_LVAL_P(offset);
    if (position < 0) {
        position += (zend_long)nd->a.size;
    }
    if (position < 0 || position >= (zend_long)nd->a.size) {
        if (throw_range) {
            zend_throw_exception_ex(spike_out_of_bounds_class(), 0,
                                    "NDArray offset " ZEND_LONG_FMT " is out of range for a size of " ZEND_LONG_FMT,
                                    Z_LVAL_P(offset), (zend_long)nd->a.size);
            return SPIKE_INDEX_ERROR;
        }
        return SPIKE_INDEX_OUT_OF_RANGE;
    }
    *idx = position;
    return SPIKE_INDEX_OK;
}

/* Quiet form for isset, empty and offsetExists: an offset that is not an int in range is "not there". */
static bool spike_index_exists(const php_ndarray *nd, const zval *offset, zend_long *idx) {
    return Z_TYPE_P(offset) == IS_LONG && spike_resolve_index(nd, offset, false, idx) == SPIKE_INDEX_OK;
}

/* The value written into an element: an int, a float or a one-element NDArray (read before any write). */
static bool spike_element_value(zval *value, double *out) {
    ZVAL_DEREF(value);
    if (Z_TYPE_P(value) == IS_LONG) {
        *out = (double)Z_LVAL_P(value);
        return true;
    }
    if (Z_TYPE_P(value) == IS_DOUBLE) {
        *out = Z_DVAL_P(value);
        return true;
    }
    if (Z_TYPE_P(value) == IS_OBJECT && Z_OBJCE_P(value) == numpower_ce_ndarray) {
        const php_ndarray *other = spike_nd_from_zval(value);

        if (!spike_require_init(other)) {
            return false;
        }
        if (other->a.size == 1) {
            *out = other->a.data[0];
            return true;
        }
    }
    zend_type_error("NDArray element must be int, float or a one-element NDArray, %s given",
                    spike_type_name(value));
    return false;
}

static zval *spike_read_dimension(zend_object *object, zval *offset, int type, zval *rv) {
    const php_ndarray *nd = spike_nd_from_obj(object);
    zend_long idx = 0;

    if (!spike_require_init(nd)) {
        return NULL;
    }
    if (offset == NULL) {
        zend_throw_error(NULL, "NDArray does not support the append syntax $a[] for fetching");
        return NULL;
    }
    ZVAL_DEREF(offset);
    /* Write and read-write fetches behave like reads in the spike: there are no views yet. */
    if (spike_resolve_index(nd, offset, type != BP_VAR_IS, &idx) != SPIKE_INDEX_OK) {
        return NULL;
    }
    ZVAL_DOUBLE(rv, nd->a.data[idx]);
    return rv;
}

static void spike_write_dimension(zend_object *object, zval *offset, zval *value) {
    php_ndarray *nd = spike_nd_from_obj(object);
    zend_long idx = 0;
    double element = 0.0;

    if (!spike_require_init(nd)) {
        return;
    }
    if (offset == NULL) {
        zend_throw_error(NULL, "NDArray does not support appending with $a[] = ...");
        return;
    }
    ZVAL_DEREF(offset);
    if (spike_resolve_index(nd, offset, true, &idx) != SPIKE_INDEX_OK) {
        return;
    }
    /* The value is borrowed. A one-element NDArray is read here, before the write: $a[0] = $a is safe. */
    if (!spike_element_value(value, &element)) {
        return;
    }
    nd->a.data[idx] = element;
}

static int spike_has_dimension(zend_object *object, zval *offset, int check_empty) {
    const php_ndarray *nd = spike_nd_from_obj(object);
    zend_long idx = 0;

    if (spike_exception_pending() || offset == NULL || !spike_is_init(nd)) {
        return 0;
    }
    ZVAL_DEREF(offset);
    if (!spike_index_exists(nd, offset, &idx)) {
        return 0;
    }
    return check_empty == 0 || nd->a.data[idx] != 0.0;
}

static void spike_unset_dimension(zend_object *object, zval *offset) {
    (void)object;
    (void)offset;
    zend_throw_error(NULL, "NDArray elements cannot be unset");
}

/* Conversions and comparison. */

static zend_string *spike_to_string(const php_ndarray *nd) {
    smart_str text = {0};
    int64_t i;

    smart_str_appendc(&text, '[');
    for (i = 0; i < nd->a.size; i++) {
        if (i != 0) {
            smart_str_appends(&text, ", ");
        }
        smart_str_append_double(&text, nd->a.data[i], spike_serialize_precision(), false);
    }
    smart_str_appendc(&text, ']');
    return smart_str_extract(&text);
}

static zend_result spike_cast_object(zend_object *object, zval *dst, int type) {
    const php_ndarray *nd = spike_nd_from_obj(object);
    double value = 0.0;

    if (type == _IS_BOOL) {
        /* With FAILURE the engine would raise a fatal error: always succeed, with the exception pending. */
        if (!spike_exception_pending()) {
            zend_value_error("NDArray has no truth value; compare it explicitly (for example against a scalar)");
        }
        ZVAL_FALSE(dst);
        return SUCCESS;
    }
    if (spike_exception_pending() || !spike_require_init(nd)) {
        return FAILURE;
    }

    switch (type) {
    case IS_LONG:
    case IS_DOUBLE:
    case _IS_NUMBER:
        if (nd->a.size != 1) {
            zend_type_error("NDArray with " ZEND_LONG_FMT " elements cannot be converted to a number",
                            (zend_long)nd->a.size);
            return FAILURE;
        }
        value = nd->a.data[0];
        if (type == IS_LONG) {
            if (!zend_finite(value) || !ZEND_DOUBLE_FITS_LONG(value)) {
                zend_value_error("NDArray element does not fit in an int");
                return FAILURE;
            }
            ZVAL_LONG(dst, zend_dval_to_lval(value));
        } else {
            ZVAL_DOUBLE(dst, value);
        }
        return SUCCESS;
    case IS_STRING:
        ZVAL_STR(dst, spike_to_string(nd));
        return SUCCESS;
    default:
        return FAILURE;
    }
}

/*
 * One side of compare: 1 with *out set for an int, a float or a one-element NDArray; 0 for any other
 * type; -1 with an exception thrown for an NDArray that cannot take part in a comparison.
 */
static int spike_compare_operand(zval *operand, double *out) {
    ZVAL_DEREF(operand);
    if (Z_TYPE_P(operand) == IS_OBJECT && Z_OBJCE_P(operand) == numpower_ce_ndarray) {
        const php_ndarray *nd = spike_nd_from_zval(operand);

        if (!spike_require_init(nd)) {
            return -1;
        }
        if (nd->a.size != 1) {
            zend_value_error("NDArray with " ZEND_LONG_FMT " elements cannot be compared; compare element by element",
                             (zend_long)nd->a.size);
            return -1;
        }
        *out = nd->a.data[0];
        return 1;
    }
    if (Z_TYPE_P(operand) == IS_LONG) {
        *out = (double)Z_LVAL_P(operand);
        return 1;
    }
    if (Z_TYPE_P(operand) == IS_DOUBLE) {
        *out = Z_DVAL_P(operand);
        return 1;
    }
    return 0;
}

static int spike_compare(zval *op1, zval *op2) {
    double left = 0.0;
    double right = 0.0;
    int left_kind;
    int right_kind;

    if (spike_exception_pending()) {
        return ZEND_UNCOMPARABLE;
    }
    /* Both sides are looked at before deciding: a many-element NDArray throws against any other type. */
    left_kind = spike_compare_operand(op1, &left);
    if (left_kind < 0) {
        return ZEND_UNCOMPARABLE;
    }
    right_kind = spike_compare_operand(op2, &right);
    if (right_kind < 0 || left_kind == 0 || right_kind == 0) {
        return ZEND_UNCOMPARABLE;
    }
    if (zend_isnan(left) || zend_isnan(right)) {
        return ZEND_UNCOMPARABLE;
    }
    return (left > right) - (left < right);
}

static zend_result spike_count_elements(zend_object *object, zend_long *count) {
    const php_ndarray *nd = spike_nd_from_obj(object);

    if (!spike_require_init(nd)) {
        return FAILURE;
    }
    *count = (zend_long)nd->a.size;
    return SUCCESS;
}

/* Properties: virtual, read-only size and shape. No dynamic properties. */

static bool spike_is_size(const zend_string *name) {
    return zend_string_equals_literal(name, "size");
}

static bool spike_is_shape(const zend_string *name) {
    return zend_string_equals_literal(name, "shape");
}

static zend_array *spike_get_properties_for(zend_object *object, zend_prop_purpose purpose) {
    const php_ndarray *nd = spike_nd_from_obj(object);
    zval table;
    zval shape;
    zval data;

    switch (purpose) {
    case ZEND_PROP_PURPOSE_DEBUG:
    case ZEND_PROP_PURPOSE_VAR_EXPORT:
    case ZEND_PROP_PURPOSE_JSON:
    case ZEND_PROP_PURPOSE_ARRAY_CAST:
    case ZEND_PROP_PURPOSE_GET_OBJECT_VARS: /* get_object_vars() asks for a purpose of its own since 8.4 */
        break;
    default:
        return NULL;
    }

    /* An object that was never initialised shows no properties: dumping it must never throw. */
    if (!spike_is_init(nd)) {
        return zend_new_array(0);
    }
    if (!spike_require_list_size(nd)) {
        return NULL;
    }

    array_init_size(&table, 3);
    array_init_size(&shape, 1);
    add_next_index_long(&shape, (zend_long)nd->a.size);
    add_assoc_zval(&table, "shape", &shape);
    add_assoc_string(&table, "dtype", "float64");
    spike_make_list(nd, &data);
    add_assoc_zval(&table, "data", &data);
    return Z_ARR(table);
}

static HashTable *spike_get_gc(zend_object *object, zval **table, int *n) {
    (void)object;
    *table = NULL;
    *n = 0;
    return NULL;
}

static zval *spike_read_property(zend_object *object, zend_string *name, int type, void **cache_slot,
                                 zval *rv) {
    const php_ndarray *nd = spike_nd_from_obj(object);

    (void)cache_slot;
    if (spike_is_size(name) || spike_is_shape(name)) {
        if (type == BP_VAR_W || type == BP_VAR_RW || type == BP_VAR_UNSET) {
            zend_throw_error(NULL, "NDArray properties are read-only: $%s cannot be modified", ZSTR_VAL(name));
            return spike_uninitialized_zval();
        }
        if (!spike_require_init(nd)) {
            return spike_uninitialized_zval();
        }
        if (spike_is_size(name)) {
            ZVAL_LONG(rv, (zend_long)nd->a.size);
        } else {
            array_init_size(rv, 1);
            add_next_index_long(rv, (zend_long)nd->a.size);
        }
        return rv;
    }
    if (type != BP_VAR_IS) {
        zend_throw_error(NULL, "Undefined property: NumPower\\NDArray::$%s", ZSTR_VAL(name));
    }
    return spike_uninitialized_zval();
}

static int spike_has_property(zend_object *object, zend_string *name, int has_set_exists,
                              void **cache_slot) {
    const php_ndarray *nd = spike_nd_from_obj(object);

    (void)cache_slot;
    if (!spike_is_size(name) && !spike_is_shape(name)) {
        return 0;
    }
    if (has_set_exists == ZEND_PROPERTY_EXISTS) {
        return 1;
    }
    /* isset and empty never throw: an object that was never initialised has nothing set. */
    if (!spike_is_init(nd)) {
        return 0;
    }
    if (has_set_exists == ZEND_PROPERTY_NOT_EMPTY && spike_is_size(name)) {
        return nd->a.size != 0;
    }
    return 1;
}

static zval *spike_write_property(zend_object *object, zend_string *name, zval *value, void **cache_slot) {
    (void)object;
    (void)value;
    (void)cache_slot;
    if (spike_is_size(name) || spike_is_shape(name)) {
        zend_throw_error(NULL, "NDArray properties are read-only: $%s cannot be written", ZSTR_VAL(name));
    } else {
        zend_throw_error(NULL, "NDArray does not accept dynamic properties: $%s cannot be created",
                         ZSTR_VAL(name));
    }
    return spike_error_zval();
}

static void spike_unset_property(zend_object *object, zend_string *name, void **cache_slot) {
    (void)object;
    (void)cache_slot;
    zend_throw_error(NULL, "NDArray properties cannot be unset: $%s", ZSTR_VAL(name));
}

static zval *spike_get_property_ptr_ptr(zend_object *object, zend_string *name, int type, void **cache_slot) {
    (void)object;
    (void)name;
    (void)type;
    (void)cache_slot;
    return NULL;
}

/* Iteration: foreach by value. The iterator dies with its last reference and never frees itself. */

typedef struct spike_iterator {
    zend_object_iterator it; /* first, so that the engine can free the whole block through it */
    zval current;
    zend_long position;
} spike_iterator;

static void spike_iterator_dtor(zend_object_iterator *it) {
    spike_iterator *iter = (spike_iterator *)it;

    /* Only the reference to the array; the engine frees the iterator block itself. */
    zval_ptr_dtor(&iter->it.data);
    ZVAL_UNDEF(&iter->it.data);
}

static zend_result spike_iterator_valid(zend_object_iterator *it) {
    spike_iterator *iter = (spike_iterator *)it;
    const php_ndarray *nd = spike_nd_from_zval(&iter->it.data);

    return (iter->position >= 0 && (int64_t)iter->position < nd->a.size) ? SUCCESS : FAILURE;
}

static zval *spike_iterator_current(zend_object_iterator *it) {
    spike_iterator *iter = (spike_iterator *)it;
    const php_ndarray *nd = spike_nd_from_zval(&iter->it.data);

    if (iter->position < 0 || (int64_t)iter->position >= nd->a.size) {
        return NULL;
    }
    ZVAL_DOUBLE(&iter->current, nd->a.data[iter->position]);
    return &iter->current;
}

static void spike_iterator_key(zend_object_iterator *it, zval *key) {
    const spike_iterator *iter = (const spike_iterator *)it;

    ZVAL_LONG(key, iter->position);
}

static void spike_iterator_next(zend_object_iterator *it) {
    ((spike_iterator *)it)->position++;
}

static void spike_iterator_rewind(zend_object_iterator *it) {
    ((spike_iterator *)it)->position = 0;
}

static HashTable *spike_iterator_gc(zend_object_iterator *it, zval **table, int *n) {
    spike_iterator *iter = (spike_iterator *)it;

    *table = &iter->it.data;
    *n = 1;
    return NULL;
}

static const zend_object_iterator_funcs spike_iterator_funcs = {
    .dtor = spike_iterator_dtor,
    .valid = spike_iterator_valid,
    .get_current_data = spike_iterator_current,
    .get_current_key = spike_iterator_key,
    .move_forward = spike_iterator_next,
    .rewind = spike_iterator_rewind,
    .invalidate_current = NULL,
    .get_gc = spike_iterator_gc,
};

static zend_object_iterator *spike_get_iterator(zend_class_entry *ce, zval *object, int by_ref) {
    spike_iterator *iter;

    (void)ce;
    if (by_ref) {
        zend_throw_error(NULL, "NDArray cannot be iterated by reference");
        return NULL;
    }
    if (!spike_require_init(spike_nd_from_zval(object))) {
        return NULL;
    }

    /* safe_emalloc and not emalloc: with a constant size, the emalloc macro of a clang-cl build calls a sized
     * allocator (_emalloc_112 and the like) that the official Windows PHP does not export. */
    iter = (spike_iterator *)safe_emalloc(1, sizeof(spike_iterator), 0);
    zend_iterator_init(&iter->it);
    ZVAL_OBJ_COPY(&iter->it.data, Z_OBJ_P(object));
    iter->it.funcs = &spike_iterator_funcs;
    iter->it.index = 0;
    ZVAL_UNDEF(&iter->current);
    iter->position = 0;
    return &iter->it;
}

/* Fiber observer probe (docs/spec/binding.md#fiber-observer). */

/*
 * Later phases keep per-fiber state that has to follow Fiber::suspend and resume. These handlers only
 * count: they never allocate, throw, call user code or touch the contexts beyond one comparison.
 */
static void spike_fiber_switch(zend_fiber_context *from, zend_fiber_context *to) {
    spike_state *st = spike_state_get();

    (void)from;
    if (st != NULL) {
        st->fiber_switches++;
        if (to == spike_main_fiber_context()) {
            st->fiber_switches_to_main++;
        }
    }
}

static void spike_fiber_destroy(zend_fiber_context *destroying) {
    spike_state *st = spike_state_get();

    (void)destroying;
    if (st != NULL) {
        st->fiber_destroys++;
    }
}

/* MINIT and the sizes reported to the phpt layout checks. */

void numpower_spike_minit(int module_number) {
    zend_class_entry *ce = numpower_ce_ndarray;

    (void)module_number;

    /* The allocation drops the unused property slot only for a class with no declared properties and
     * no property guards: a declared property or a __get/__set would grow every object. */
    ND_ASSERT(ce->default_properties_count == 0 && !(ce->ce_flags & ZEND_ACC_USE_GUARDS));

    memcpy(&nd_handlers, &std_object_handlers, sizeof nd_handlers);
#if PHP_VERSION_ID >= 80600
    nd_handlers.offset = offsetof(php_ndarray, std);
#else
    nd_handlers.offset = (int)offsetof(php_ndarray, std);
#endif
    nd_handlers.free_obj = spike_free_obj;
    nd_handlers.clone_obj = spike_clone_obj;
    nd_handlers.read_dimension = spike_read_dimension;
    nd_handlers.write_dimension = spike_write_dimension;
    nd_handlers.has_dimension = spike_has_dimension;
    nd_handlers.unset_dimension = spike_unset_dimension;
    nd_handlers.cast_object = spike_cast_object;
    nd_handlers.compare = spike_compare;
    nd_handlers.count_elements = spike_count_elements;
    nd_handlers.get_properties_for = spike_get_properties_for;
    nd_handlers.get_gc = spike_get_gc;
    nd_handlers.read_property = spike_read_property;
    nd_handlers.write_property = spike_write_property;
    nd_handlers.has_property = spike_has_property;
    nd_handlers.unset_property = spike_unset_property;
    nd_handlers.get_property_ptr_ptr = spike_get_property_ptr_ptr;
    nd_handlers.do_operation = spike_do_operation;

    ce->create_object = spike_create_object;
    ce->get_iterator = spike_get_iterator;
    ce->ce_flags |= ZEND_ACC_NO_DYNAMIC_PROPERTIES;

    /* ArithmeticOperand: the standard handlers with only do_operation replaced; no create_object. */
    memcpy(&ao_handlers, &std_object_handlers, sizeof ao_handlers);
    ao_handlers.do_operation = spike_ao_do_operation;
    numpower_ce_arithmetic_operand->default_object_handlers = &ao_handlers;

    /* MINIT is the only time the engine accepts observer registration. */
    zend_observer_fiber_switch_register(spike_fiber_switch);
    zend_observer_fiber_destroy_register(spike_fiber_destroy);
}

size_t numpower_spike_object_size(void) {
    return sizeof(php_ndarray);
}

/* Size arithmetic on purpose: the property term is (size_t)-16 here and the sum wraps around to 368. */
size_t numpower_spike_object_alloc_size(void) {
    return sizeof(php_ndarray) + zend_object_properties_size(numpower_ce_ndarray);
}

/* Methods. Every one checks that the object is initialised first. */

ZEND_METHOD(NumPower_NDArray, __construct) {
    php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    HashTable *data = NULL;

    ZEND_PARSE_PARAMETERS_START(1, 1)
    Z_PARAM_ARRAY_HT(data)
    ZEND_PARSE_PARAMETERS_END();

    if (spike_is_init(nd)) {
        zend_throw_error(NULL, "NDArray is already initialized");
        SPIKE_RETURN_THROWS();
    }
    if (spike_fill_from_ht(nd, data, "NumPower\\NDArray::__construct()") == FAILURE) {
        SPIKE_RETURN_THROWS();
    }
}

ZEND_METHOD(NumPower_NDArray, toArray) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);

    ZEND_PARSE_PARAMETERS_NONE();

    if (!spike_require_init(nd) || !spike_require_list_size(nd)) {
        SPIKE_RETURN_THROWS();
    }
    spike_make_list(nd, return_value);
}

ZEND_METHOD(NumPower_NDArray, count) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);

    ZEND_PARSE_PARAMETERS_NONE();

    if (!spike_require_init(nd)) {
        SPIKE_RETURN_THROWS();
    }
    RETURN_LONG((zend_long)nd->a.size);
}

ZEND_METHOD(NumPower_NDArray, offsetExists) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    zval *offset = NULL;
    zend_long idx = 0;

    ZEND_PARSE_PARAMETERS_START(1, 1)
    Z_PARAM_ZVAL(offset)
    ZEND_PARSE_PARAMETERS_END();

    if (!spike_require_init(nd)) {
        SPIKE_RETURN_THROWS();
    }
    RETURN_BOOL(spike_index_exists(nd, offset, &idx));
}

ZEND_METHOD(NumPower_NDArray, offsetGet) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    zval *offset = NULL;
    zend_long idx = 0;

    ZEND_PARSE_PARAMETERS_START(1, 1)
    Z_PARAM_ZVAL(offset)
    ZEND_PARSE_PARAMETERS_END();

    if (!spike_require_init(nd)) {
        SPIKE_RETURN_THROWS();
    }
    if (spike_resolve_index(nd, offset, true, &idx) != SPIKE_INDEX_OK) {
        SPIKE_RETURN_THROWS();
    }
    RETURN_DOUBLE(nd->a.data[idx]);
}

ZEND_METHOD(NumPower_NDArray, offsetSet) {
    php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    zval *offset = NULL;
    zval *value = NULL;
    zend_long idx = 0;
    double element = 0.0;

    ZEND_PARSE_PARAMETERS_START(2, 2)
    Z_PARAM_ZVAL(offset)
    Z_PARAM_ZVAL(value)
    ZEND_PARSE_PARAMETERS_END();

    if (!spike_require_init(nd)) {
        SPIKE_RETURN_THROWS();
    }
    if (Z_TYPE_P(offset) == IS_NULL) {
        /* offsetSet(null, ...) is how the engine spells $a[] = ... for an ArrayAccess object. */
        zend_throw_error(NULL, "NDArray does not support appending with $a[] = ...");
        SPIKE_RETURN_THROWS();
    }
    if (spike_resolve_index(nd, offset, true, &idx) != SPIKE_INDEX_OK || !spike_element_value(value, &element)) {
        SPIKE_RETURN_THROWS();
    }
    nd->a.data[idx] = element;
}

ZEND_METHOD(NumPower_NDArray, offsetUnset) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    zval *offset = NULL;

    ZEND_PARSE_PARAMETERS_START(1, 1)
    Z_PARAM_ZVAL(offset)
    ZEND_PARSE_PARAMETERS_END();

    (void)offset;
    if (!spike_require_init(nd)) {
        SPIKE_RETURN_THROWS();
    }
    zend_throw_error(NULL, "NDArray elements cannot be unset");
    SPIKE_RETURN_THROWS();
}

ZEND_METHOD(NumPower_NDArray, getIterator) {
    ZEND_PARSE_PARAMETERS_NONE();

    if (!spike_require_init(spike_nd_from_zval(ZEND_THIS))) {
        SPIKE_RETURN_THROWS();
    }
    if (zend_create_internal_iterator_zval(return_value, ZEND_THIS) == FAILURE) {
        SPIKE_RETURN_THROWS();
    }
}

ZEND_METHOD(NumPower_NDArray, __toString) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);

    ZEND_PARSE_PARAMETERS_NONE();

    if (!spike_require_init(nd)) {
        SPIKE_RETURN_THROWS();
    }
    RETURN_STR(spike_to_string(nd));
}

ZEND_METHOD(NumPower_NDArray, __serialize) {
    const php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    zval data;

    ZEND_PARSE_PARAMETERS_NONE();

    if (!spike_require_init(nd) || !spike_require_list_size(nd)) {
        SPIKE_RETURN_THROWS();
    }
    spike_make_list(nd, &data);
    array_init_size(return_value, 1);
    add_assoc_zval(return_value, "data", &data);
}

ZEND_METHOD(NumPower_NDArray, __unserialize) {
    php_ndarray *nd = spike_nd_from_zval(ZEND_THIS);
    HashTable *state = NULL;

    ZEND_PARSE_PARAMETERS_START(1, 1)
    Z_PARAM_ARRAY_HT(state)
    ZEND_PARSE_PARAMETERS_END();

    if (spike_is_init(nd)) {
        zend_throw_error(NULL, "NDArray is already initialized");
        SPIKE_RETURN_THROWS();
    }
    if (spike_load_state(nd, state, "NumPower\\NDArray::__unserialize()") == FAILURE) {
        SPIKE_RETURN_THROWS();
    }
}

ZEND_METHOD(NumPower_NDArray, __set_state) {
    HashTable *state = NULL;
    zval created;

    ZEND_PARSE_PARAMETERS_START(1, 1)
    Z_PARAM_ARRAY_HT(state)
    ZEND_PARSE_PARAMETERS_END();

    /* Built in a local, so that nothing is left in return_value when the state is refused. */
    object_init_ex(&created, numpower_ce_ndarray);
    if (spike_load_state(spike_nd_from_zval(&created), state, "NumPower\\NDArray::__set_state()") == FAILURE) {
        zval_ptr_dtor(&created);
        SPIKE_RETURN_THROWS();
    }
    ZVAL_COPY_VALUE(return_value, &created);
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
