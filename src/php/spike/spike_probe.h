/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: php-src headers and the documented Zend API (zend_compile.h opline layout,
 *             zend_execute.h zend_get_user_opcode_handler, zend.h zend_error_at, SAPI.h sapi_module)
 */

/*
 * Spike (removed when the binding lands): the interface between spike_ops.c and the probe.
 *
 * The probe records what the engine exposes inside do_operation (the executing opline, the next
 * opline, the operand slots, the user opcode handlers), evaluates the elision predicate and the
 * statement-fusion predicate of docs/spec/binding.md#elision-predicate and #fusion-probe, and runs the
 * opt-in move experiment. Everything here is read-only towards the engine and is switched on by the
 * numpower.spike_* INI entries; with all of them at 0 the only cost in do_operation is a few loads of
 * the module globals.
 */

#ifndef ND_SPIKE_PROBE_H
#define ND_SPIKE_PROBE_H

#include "../nd_php.h"
#include "spike_layout.h"

/* The size gate of the fusion predicate: results of at least this many elements may be deferred. */
#define ND_SPIKE_FUSE_MIN ((size_t)4096)

/*
 * The probe state of one thread: the ring of records, the sites its records name, and the two probe counters
 * (probe_dropped and predicate_evals). The type is defined in spike_probe.c. The state is a block that
 * spike_alloc.c allocates in GINIT, resets in RINIT and frees in GSHUTDOWN, reached through
 * spike_state.probe; so it is per thread under ZTS and starts empty in every request.
 */
typedef struct spike_probe_state spike_probe_state;

/* sizeof(spike_probe_state), for the block that spike_alloc.c owns. */
size_t spike_probe_state_size(void);

/*
 * RINIT: the request starts with an empty ring and with the probe counters at zero (a NULL block is ignored). The
 * whole block is cleared only when an INI entry of the probe is on; otherwise only the counts are reset.
 */
void spike_probe_rinit(spike_probe_state *st);

/*
 * Out-of-line parts. The inline hooks below call them only when the matching INI entry is on.
 */

/* Append one record of the running call to the per-thread ring (drops and counts when it is full). */
void spike_probe_record(uint8_t opcode, zval *result, zval *op1, zval *op2);

/*
 * The statement-fusion predicate without the size gate (docs/spec/binding.md#fusion-probe, rules 1 to
 * 8): may the result of the operation that runs now be deferred into the next operation. `result` is
 * the zval the handler received for the result. Reads the engine, never changes it.
 */
bool spike_fusion_predicate(uint8_t opcode, const zval *result);

/* Evaluate the fusion predicate `count` times into the sink and add count to the evaluation counter. */
void spike_probe_eval_reps(uint8_t opcode, const zval *result, zend_long count);

/*
 * Move experiment (numpower.spike_move=1), step one: when op1 or op2 is a shell that satisfies the
 * elision predicate for an output of n elements, take its buffer into dst (an array that has no
 * storage yet) and leave the shell empty. Returns true when the buffer was moved (dst is then
 * initialised, with the size and the heap flag), false when nothing was changed. left and right are
 * the NDArray behind op1 and op2, or NULL for a scalar.
 */
bool spike_probe_move(uint8_t opcode, const zval *op1, const zval *op2, php_ndarray *left, php_ndarray *right,
                      size_t n, php_ndarray *dst);

/* Move experiment, step two: mark dst as a shell when the fusion predicate holds for the producer. */
void spike_probe_mark_shell(uint8_t opcode, const zval *result, php_ndarray *dst);

/* numpower.spike_warn=1: warn at the line of the executing opline, in the file of the executing frame. */
void spike_probe_warn(void);

/*
 * Hooks of spike_do_operation.
 */

/* After the entry checks and before the ++/-- check: one record per call when numpower.spike_probe is on. */
static inline void spike_probe_on_entry(uint8_t opcode, zval *result, zval *op1, zval *op2) {
    if (ND_UNLIKELY(ND_G(spike_probe) != 0)) {
        spike_probe_record(opcode, result, op1, op2);
    }
}

/*
 * After the size of the result is known, before computing. numpower.spike_predicate_reps = R: evaluate
 * the size gate and then the fusion predicate |R| times; a negative R forces the gate open. The gate is
 * one compare of a value that is already in a register, so a closed gate (a 1-element add) costs |R|
 * stores of its answer into the sink and nothing else.
 */
static inline void spike_probe_on_size(uint8_t opcode, const zval *result, size_t n) {
    zend_long reps = ND_G(spike_predicate_reps);

    if (ND_UNLIKELY(reps != 0)) {
        /* -reps would overflow for the most negative value: that value is treated as the most positive one. */
        const zend_long count = reps > 0 ? reps : (reps == ZEND_LONG_MIN ? ZEND_LONG_MAX : -reps);

        if (reps > 0 && n < ND_SPIKE_FUSE_MIN) {
            /* A local sink, volatile so that no evaluation can be removed; no thread shares it. */
            volatile int sink = 0;
            zend_long i;

            for (i = 0; i < count; i++) {
                sink = n >= ND_SPIKE_FUSE_MIN ? 1 : 0;
            }
            (void)sink;
        } else {
            spike_probe_eval_reps(opcode, result, count);
        }
    }
}

/* True when the move experiment is on. */
static inline bool spike_probe_move_enabled(void) {
    return ND_G(spike_move) != 0;
}

/* After a new result was written: numpower.spike_warn=1 raises the warning of the multi-line probe. */
static inline void spike_probe_on_written(void) {
    if (ND_UNLIKELY(ND_G(spike_warn) != 0)) {
        spike_probe_warn();
    }
}

#endif /* ND_SPIKE_PROBE_H */
