/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#spike-api
 * References: php-src headers and the documented Zend API (zend_alloc.h, ZEND_FUNCTION,
 *             zend_throw_error); C11 (N1570) allocation functions
 */

/*
 * Spike (removed when the binding lands): the spike allocator, its per-thread state and
 * NumPower\Spike\counters().
 *
 * The state is the only memory here that does not come from the request allocator: GINIT and
 * GSHUTDOWN run when no request memory exists, so they use malloc and free
 * (docs/spec/binding.md#lifecycle). That is why this file asks for the raw allocator names before
 * the core headers.
 */

#define ND_ALLOW_RAW_ALLOC 1

#include "../nd_php.h"
#include "spike.h"
#include "spike_alloc.h"

/* Per-thread state: GINIT, GSHUTDOWN and RINIT hooks. */

void numpower_spike_ginit(void **state) {
    spike_state *st = (spike_state *)malloc(sizeof(spike_state));

    /*
     * GINIT cannot fail loudly. A NULL state is tolerated everywhere: the counters stay at zero. So is a NULL probe
     * block (the probe then records nothing).
     */
    if (st != NULL) {
        memset(st, 0, sizeof *st);
        st->probe = (spike_probe_state *)malloc(spike_probe_state_size());
        if (st->probe != NULL) {
            memset(st->probe, 0, spike_probe_state_size());
        }
    }
    *state = st;
}

void numpower_spike_gshutdown(void *state) {
    spike_state *st = (spike_state *)state;

    if (st != NULL) {
        free(st->probe);
    }
    free(st);
}

void numpower_spike_rinit(void) {
    spike_state *st = spike_state_get();
    spike_probe_state *probe = st != NULL ? st->probe : NULL;

    /* The request starts with every counter at zero and with an empty probe ring. The probe block stays. */
    if (st != NULL) {
        memset(st, 0, sizeof *st);
        st->probe = probe;
    }
    spike_probe_rinit(probe);
}

/* Allocator. */

void *spike_alloc(size_t nbytes) {
    nd_femalloc_fn fallible = nd_php_femalloc();
    spike_state *st;
    void *ptr;

    if (fallible != NULL) {
        ptr = fallible(nbytes ZEND_FILE_LINE_CC ZEND_FILE_LINE_EMPTY_CC);
    } else {
        ptr = emalloc(nbytes);
    }
    if (ptr == NULL) {
        return NULL;
    }

    st = spike_state_get();
    if (st != NULL) {
        st->live_blocks++;
        st->live_bytes += (int64_t)nbytes;
        st->total_allocs++;
        if (fallible != NULL) {
            st->fallible_allocs++;
        }
    }
    return ptr;
}

void spike_free(void *ptr, size_t nbytes) {
    spike_state *st;

    if (ptr == NULL) {
        return;
    }
    efree(ptr);

    st = spike_state_get();
    if (st != NULL) {
        st->live_blocks--;
        st->live_bytes -= (int64_t)nbytes;
    }
}

double *spike_alloc_doubles(size_t n) {
    double *data = NULL;

    /* No single block may take more than half of the address space: anything larger is refused. */
    if (n <= (SIZE_MAX / 2) / sizeof(double)) {
        data = (double *)spike_alloc(n * sizeof(double));
    }
    if (data == NULL) {
        zend_throw_error(NULL, "spike: allocation failed");
    }
    return data;
}

bool spike_array_alloc(php_ndarray *nd, size_t n) {
    if (n <= SPIKE_EMB_MAX_ELEMS) {
        nd->a.data = (double *)nd->emb_data;
        nd->a.flags = SPIKE_ARR_INIT;
    } else {
        double *data = spike_alloc_doubles(n);

        if (data == NULL) {
            return false;
        }
        nd->a.data = data;
        nd->a.flags = SPIKE_ARR_INIT | SPIKE_ARR_HEAP;
    }
    nd->a.size = (int64_t)n;
    return true;
}

void spike_array_release(spike_array *arr) {
    if ((arr->flags & SPIKE_ARR_HEAP) != 0) {
        spike_free(arr->data, (size_t)arr->size * sizeof(double));
    }
    memset(arr, 0, sizeof *arr);
}

/* NumPower\Spike\counters() */

ZEND_FUNCTION(NumPower_Spike_counters) {
    static const spike_state zero_state = {0};
    const spike_state *st = spike_state_get();

    ZEND_PARSE_PARAMETERS_NONE();

    if (st == NULL) {
        st = &zero_state;
    }

    array_init(return_value);
    add_assoc_long(return_value, "alloc_live_blocks", (zend_long)st->live_blocks);
    add_assoc_long(return_value, "alloc_live_bytes", (zend_long)st->live_bytes);
    add_assoc_long(return_value, "alloc_total", (zend_long)st->total_allocs);
    add_assoc_long(return_value, "alloc_fallible", (zend_long)st->fallible_allocs);
    add_assoc_long(return_value, "fiber_switches", (zend_long)st->fiber_switches);
    add_assoc_long(return_value, "fiber_switches_to_main", (zend_long)st->fiber_switches_to_main);
    add_assoc_long(return_value, "fiber_destroys", (zend_long)st->fiber_destroys);
    add_assoc_long(return_value, "shells_created", (zend_long)st->shells_created);
    add_assoc_long(return_value, "shells_moved", (zend_long)st->shells_moved);

    /* The probe counters (probe_dropped, predicate_evals) are added by the probe file. */
    spike_probe_counters(return_value);
}
