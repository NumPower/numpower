/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#object-layout
 * References: php-src headers and the documented Zend API (zend_object, zend_objects_API.h);
 *             C11 (N1570) _Static_assert and offsetof
 */

/*
 * Spike (removed when the binding lands): the object layout of NumPower\NDArray.
 *
 * Every NDArray object is one allocation: an array header, an embedded storage header, a small
 * embedded payload and the engine's zend_object, which has to be the last member. The array header
 * and the storage header here are stand-ins with the planned sizes, so that the measurements of the
 * object size carry over to the real binding unchanged. The stand-ins hold only what the spike uses.
 *
 * The two static assertions at the end are permanent decisions (docs/spec/binding.md#object-layout).
 * They are never edited, loosened, reordered or removed to make a build pass: a failure is reported
 * with the compiler, the PHP version and the measured sizeof and offsetof values.
 */

#ifndef ND_SPIKE_LAYOUT_H
#define ND_SPIKE_LAYOUT_H

#include "../nd_php.h"
#include "../../core/nd_common.h"

/* Array header stand-in: exactly 200 bytes, 8-byte aligned. */

/* The data buffer is a heap block obtained from spike_alloc and freed with efree. */
#define SPIKE_ARR_HEAP UINT32_C(0x1)
/* The array is a result that a later operation may take the buffer from (spike elision probe). */
#define SPIKE_ARR_SHELL UINT32_C(0x2)
/* The array has storage and a size; clear on an object that was created but not constructed. */
#define SPIKE_ARR_INIT UINT32_C(0x4)

typedef struct spike_array {
    double *data;
    int64_t size;
    uint32_t flags;
    uint32_t pad_;
    unsigned char reserved[176];
} spike_array;

/* Storage header stand-in: 64 bytes in release builds, 80 bytes under ND_DEBUG. */

typedef struct spike_storage {
    uint64_t reserved[8];
#if ND_DEBUG
    uint32_t magic;
    uintptr_t owner;
#endif
} spike_storage;

/* The object. The payload is 8-byte aligned on purpose (no _Alignas): kernels use unaligned */
/* loads on embedded data, and a 16-byte-aligned payload would pad the release struct to 400 */
/* bytes. std MUST be the last member. */

typedef struct php_ndarray {
    spike_array a;
    spike_storage emb;
    char emb_data[64];
#if ND_DEBUG
    uint64_t canary;
#endif
    zend_object std; /* MUST be last */
} php_ndarray;

/* Arrays of at most this many float64 elements live in emb_data. */
#define SPIKE_EMB_MAX_ELEMS ((size_t)8)

#if ND_DEBUG
/* Debug builds only: values written at create_object and checked in free_obj. */
#define ND_SPIKE_CANARY UINT64_C(0x4e4453504b43414e)
#define SPIKE_STORAGE_MAGIC UINT32_C(0x4e445350)
#endif

/* The container of a zend_object that belongs to an NDArray (the handler offset is offsetof). */
static inline php_ndarray *spike_nd_from_obj(zend_object *obj) {
    return (php_ndarray *)((char *)obj - offsetof(php_ndarray, std));
}

static inline php_ndarray *spike_nd_from_zval(zval *zv) {
    return spike_nd_from_obj(Z_OBJ_P(zv));
}

/* Layout assertions. Permanent; see the comment at the top of this file. */

ND_STATIC_ASSERT(offsetof(php_ndarray, std) + sizeof(zend_object) == sizeof(php_ndarray),
                 "std must be the last member with no tail padding");
#if !ND_DEBUG
ND_STATIC_ASSERT(sizeof(php_ndarray) - sizeof(zval) + 8 <= 384,
                 "release object plus one reserved 8-byte word must fit the 384-byte zend_mm bin");
#endif

/* The stand-ins keep the planned sizes, and the payload keeps its alignment. */
ND_STATIC_ASSERT(sizeof(spike_array) == 200, "the array header stand-in must be exactly 200 bytes");
ND_STATIC_ASSERT(sizeof(spike_storage) == (ND_DEBUG ? 80 : 64),
                 "the storage header stand-in must be 64 bytes (80 under ND_DEBUG)");
ND_STATIC_ASSERT(offsetof(php_ndarray, emb_data) % 8 == 0,
                 "the embedded payload must be 8-byte aligned");

#endif /* ND_SPIKE_LAYOUT_H */
