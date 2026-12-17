/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#spike-api
 * References: php-src headers and the documented Zend API (zend_alloc.h: emalloc, efree);
 *             C11 (N1570) overflow-checked size arithmetic
 */

/*
 * Spike (removed when the binding lands): the spike allocator, the per-thread spike state and the
 * storage helpers of the spike array.
 *
 * Request memory comes from spike_alloc, which prefers the fallible allocator that module.c looks up
 * at MINIT and falls back to emalloc. Blocks are released with efree (spike_free). The counters of
 * the state are reported by NumPower\Spike\counters().
 *
 * The state is allocated with malloc in GINIT and freed with free in GSHUTDOWN (no request memory
 * exists at those points), and is reached through ND_G(spike_state). RINIT resets the counters and
 * empties the probe state. The probe state (spike_state.probe) is a second block with the same
 * lifetime: the ring of the engine probe is too large to sit in the state itself.
 */

#ifndef ND_SPIKE_ALLOC_H
#define ND_SPIKE_ALLOC_H

#include "../nd_php.h"
#include "spike_layout.h"
#include "spike_probe.h"

typedef struct spike_state {
    /* Allocator: blocks and bytes handed out by spike_alloc and not yet released. */
    int64_t live_blocks;
    int64_t live_bytes;
    int64_t total_allocs;
    /* Allocations that the fallible allocator served (a subset of total_allocs). */
    int64_t fallible_allocs;
    /* Fiber observer (spike_object.c). */
    int64_t fiber_switches;
    int64_t fiber_switches_to_main;
    int64_t fiber_destroys;
    /* Elision probe (spike_ops.c): results marked as shells and shells whose buffer was taken. */
    int64_t shells_created;
    int64_t shells_moved;
    /*
     * Engine probe (spike_probe.c): the ring of records and the probe counters. A separate block, because the
     * ring is large. NULL when GINIT could not allocate it; the probe then records nothing.
     */
    spike_probe_state *probe;
} spike_state;

/* The state of the running thread; NULL only when GINIT could not allocate it. */
static inline spike_state *spike_state_get(void) {
    return (spike_state *)ND_G(spike_state);
}

/*
 * nbytes of request memory, or NULL when the allocator refuses (no exception is raised here). Uses the
 * fallible allocator when the running PHP has one, emalloc otherwise.
 */
void *spike_alloc(size_t nbytes);

/* Release a block from spike_alloc; nbytes is the size that was requested. NULL is ignored. */
void spike_free(void *ptr, size_t nbytes);

/*
 * A block for n doubles. The size is computed with a checked multiplication (more than
 * (SIZE_MAX / 2) / sizeof(double) elements is refused). On refusal or failure an
 * \Error("spike: allocation failed") is thrown and NULL returned.
 */
double *spike_alloc_doubles(size_t n);

/*
 * Provide storage for n elements to an object whose array has none yet (nd->a is all zero): inside the
 * object when n <= SPIKE_EMB_MAX_ELEMS, otherwise a heap block. Sets the size and the flags
 * (SPIKE_ARR_INIT, plus SPIKE_ARR_HEAP for a heap block). The elements are not written. Returns false
 * with an exception set when the allocation fails; the array is then left untouched.
 */
bool spike_array_alloc(php_ndarray *nd, size_t n);

/* Release the storage of the array and zero the header. Safe on a zero or already released array. */
void spike_array_release(spike_array *arr);

#endif /* ND_SPIKE_ALLOC_H */
