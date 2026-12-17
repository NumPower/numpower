/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#spike-api
 * References: php-src headers and the documented Zend API (ZEND_FUNCTION, ZEND_METHOD,
 *             zend_object_handlers do_operation)
 */

/*
 * Spike (removed when the binding lands): the interface between module.c and the spike files.
 *
 * module.c includes only this header from src/php/spike and calls only the hooks declared here;
 * the spike files implement them. Everything below disappears together with the spike (P7).
 *
 * Besides the hooks, this header holds the prototypes of every function and method that the
 * spike files define, so those files need not include the generated arginfo header (which
 * defines static tables that a file other than module.c would leave unused).
 */

#ifndef ND_SPIKE_H
#define ND_SPIKE_H

#include "../nd_php.h"
#include "../../core/nd_common.h"

/* Engine globals behind functions. */

/*
 * Under ZTS, GCC 14 reports -Wsign-conversion inside the accessor macros of the engine globals
 * (EG, CG and PG, and RETURN_THROWS, which asserts on EG(exception)) wherever they expand in a file
 * that is compiled with the binding warning set. The spike files read the engine globals only through
 * these few functions, with the warning silenced for their bodies, and return from a method that
 * threw through SPIKE_RETURN_THROWS.
 */
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif

static inline bool spike_exception_pending(void) {
    return EG(exception) != NULL;
}

/* False once the engine has stopped: its final object sweep then frees what is still referenced (no leak by itself). */
static inline bool spike_engine_active(void) {
    return EG(active);
}

static inline zval *spike_uninitialized_zval(void) {
    return &EG(uninitialized_zval);
}

static inline zval *spike_error_zval(void) {
    return &EG(error_zval);
}

static inline const zend_fiber_context *spike_main_fiber_context(void) {
    return EG(main_fiber_context);
}

/* A class that is already declared, by its lower-case name; never autoloads. */
static inline zend_class_entry *spike_class_by_lc_name(const char *lc_name, size_t length) {
    return (zend_class_entry *)zend_hash_str_find_ptr(CG(class_table), lc_name, length);
}

static inline int spike_serialize_precision(void) {
    return (int)PG(serialize_precision);
}

/*
 * The frame the engine is executing, or NULL outside any frame. do_operation reads it, and the opline
 * of a user frame, to tell a compound assignment from a plain operator
 * (docs/spec/binding.md#compound-assignment). Reading engine internals is allowed in the spike only.
 */
static inline zend_execute_data *spike_current_execute_data(void) {
    return EG(current_execute_data);
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

/* Operand identity: the zvals that an opline names. */

/*
 * The constant operand of an opline. RT_CONSTANT casts the opline to char *, which -Wcast-qual rejects for the
 * const opline of an executing frame, so the address goes through an integer first.
 */
static inline zval *spike_constant_operand(const zend_op *opline, znode_op node) {
    zend_op *address = (zend_op *)(uintptr_t)opline;

    return RT_CONSTANT(address, node);
}

/*
 * Is `received` the zval that the engine names with this operand of `opline`: the slot of a TMP, VAR or CV, or the
 * literal of a CONST? `execute_data` is the frame that runs `opline`.
 */
static inline bool spike_is_operand_slot(zend_execute_data *execute_data, const zend_op *opline, const zval *received,
                                         uint8_t type, znode_op node) {
    switch (type) {
    case IS_CONST:
        return received == spike_constant_operand(opline, node);
    case IS_TMP_VAR:
    case IS_VAR:
    case IS_CV:
        return received == EX_VAR(node.var);
    default:
        return false;
    }
}

/* Does `slot` hold a reference, and is `received` the value inside it? */
static inline bool spike_is_reference_value(const zval *slot, const zval *received) {
    return Z_TYPE_P(slot) == IS_REFERENCE && received == &Z_REF_P(slot)->val;
}

/*
 * Is `received` the slot or literal that the ZEND_OP_DATA line of the compound assignment `opline` names for its
 * value (the line after `opline`: where ASSIGN_DIM_OP, ASSIGN_OBJ_OP and ASSIGN_STATIC_PROP_OP keep the right-hand
 * side)? With `through_reference`, the value inside the reference that a variable slot holds counts as well: the
 * engine dereferences the right operand before it offers the operation to an object handler for + - * / and **, so a
 * variable that holds a reference arrives as the reference's value. False when the line after `opline` is not
 * ZEND_OP_DATA.
 */
static inline bool spike_is_op_data_operand(zend_execute_data *execute_data, const zend_op *opline,
                                            const zval *received, bool through_reference) {
    const zend_op *data = opline + 1;

    if (data->opcode != ZEND_OP_DATA) {
        return false;
    }
    if (spike_is_operand_slot(execute_data, data, received, data->op1_type, data->op1)) {
        return true;
    }
    return through_reference && data->op1_type != IS_CONST && data->op1_type != IS_UNUSED &&
           spike_is_reference_value(EX_VAR(data->op1.var), received);
}

/*
 * Condition 5 of the in-place trigger (docs/spec/binding.md#compound-assignment, "Operand identity"): the zvals that
 * do_operation received, as received (not dereferenced by the handler), are the ones the compound assignment
 * `opline` names. It is what makes the trigger fail closed under a stale opline.
 *
 *  - ZEND_ASSIGN_OP: op1 is the variable slot, or the value inside the reference that the slot holds. A slot of type
 *    VAR (a variable whose name is computed, `$$name op= ...`) holds an indirect pointer to the variable instead.
 *  - ZEND_ASSIGN_DIM_OP, ZEND_ASSIGN_OBJ_OP, ZEND_ASSIGN_STATIC_PROP_OP: op2 is the operand of the OP_DATA line, or
 *    the value inside the reference that its variable slot holds.
 *
 * Any other opline never matches.
 */
static inline bool spike_compound_operands_match(zend_execute_data *execute_data, const zend_op *opline,
                                                 const zval *op1, const zval *op2) {
    const zval *slot;

    switch (opline->opcode) {
    case ZEND_ASSIGN_OP:
        if (opline->op1_type != IS_CV && opline->op1_type != IS_VAR) {
            return false;
        }
        slot = EX_VAR(opline->op1.var);
        if (Z_TYPE_P(slot) == IS_INDIRECT) {
            slot = Z_INDIRECT_P(slot);
        }
        return op1 == slot || spike_is_reference_value(slot, op1);
    case ZEND_ASSIGN_DIM_OP:
    case ZEND_ASSIGN_OBJ_OP:
    case ZEND_ASSIGN_STATIC_PROP_OP:
        return spike_is_op_data_operand(execute_data, opline, op2, true);
    default:
        return false;
    }
}

/*
 * The type word used in messages: a class name for an object, otherwise the name get_debug_type() gives.
 * It does not change between PHP versions (zend_zval_type_name does). The one definition of the spike files.
 */
static inline const char *spike_type_name(const zval *zv) {
    switch (Z_TYPE_P(zv)) {
    case IS_NULL:
        return "null";
    case IS_FALSE:
    case IS_TRUE:
        return "bool";
    case IS_LONG:
        return "int";
    case IS_DOUBLE:
        return "float";
    case IS_STRING:
        return "string";
    case IS_ARRAY:
        return "array";
    case IS_OBJECT:
        return ZSTR_VAL(Z_OBJCE_P(zv)->name);
    case IS_RESOURCE:
        return "resource";
    default:
        return "mixed";
    }
}

/* RETURN_THROWS with ND_ASSERT in place of ZEND_ASSERT (the binding never uses ZEND_ASSERT). */
#define SPIKE_RETURN_THROWS()                                                                      \
    do {                                                                                           \
        ND_ASSERT(spike_exception_pending());                                                      \
        (void)return_value;                                                                        \
        return;                                                                                    \
    } while (0)

/* Hooks called by module.c. */

/*
 * MINIT, after the classes are registered (numpower_ce_ndarray, numpower_ce_operator and
 * numpower_ce_arithmetic_operand are set): install the NDArray object handlers and the default
 * handlers of ArithmeticOperand, register the engine observers (spike_object.c).
 */
void numpower_spike_minit(int module_number);

/*
 * GINIT and GSHUTDOWN: *state is &ND_G(spike_state) of the thread whose globals are set up
 * (spike_alloc.c; the state is allocated with malloc and freed with free).
 */
void numpower_spike_ginit(void **state);
void numpower_spike_gshutdown(void *state);

/* RINIT: reset the per-request spike counters (spike_alloc.c). */
void numpower_spike_rinit(void);

/*
 * sizeof(php_ndarray) and the size of the allocation behind one NDArray object, for
 * NumPower\Spike\engineInfo() (spike_object.c).
 */
size_t numpower_spike_object_size(void);
size_t numpower_spike_object_alloc_size(void);

/*
 * do_operation handlers of NDArray and of ArithmeticOperand (spike_ops.c), following the contract
 * of docs/spec/binding.md#do-operation: op2 is NULL for ZEND_BW_NOT; every failure leaves an
 * exception set (except ZEND_CONCAT and ZEND_BOOL_XOR, which decline silently).
 */
zend_result spike_do_operation(uint8_t opcode, ND_INOUT zval *result, ND_INOUT zval *op1, zval *op2);
zend_result spike_ao_do_operation(uint8_t opcode, ND_INOUT zval *result, ND_INOUT zval *op1, zval *op2);

/*
 * Called by NumPower\Spike\counters() (spike_alloc.c) to add the probe counters (probe_dropped
 * and predicate_evals) to the array it is building; defined in spike_probe.c.
 */
void spike_probe_counters(zval *counters);

/* Functions and methods defined by the spike files (names fixed by the generated arginfo). */

/* spike_object.c */
ZEND_METHOD(NumPower_NDArray, __construct);
ZEND_METHOD(NumPower_NDArray, toArray);
ZEND_METHOD(NumPower_NDArray, count);
ZEND_METHOD(NumPower_NDArray, offsetExists);
ZEND_METHOD(NumPower_NDArray, offsetGet);
ZEND_METHOD(NumPower_NDArray, offsetSet);
ZEND_METHOD(NumPower_NDArray, offsetUnset);
ZEND_METHOD(NumPower_NDArray, getIterator);
ZEND_METHOD(NumPower_NDArray, __toString);
ZEND_METHOD(NumPower_NDArray, __serialize);
ZEND_METHOD(NumPower_NDArray, __unserialize);
ZEND_METHOD(NumPower_NDArray, __set_state);

/* spike_alloc.c */
ZEND_FUNCTION(NumPower_Spike_counters);

/* spike_probe.c */
ZEND_FUNCTION(NumPower_Spike_probeReset);
ZEND_FUNCTION(NumPower_Spike_probeLog);
ZEND_FUNCTION(NumPower_Spike_userHandlers);

/*
 * Body of every placeholder function and method: the spike files that follow replace these.
 * Used inside a ZEND_FUNCTION or ZEND_METHOD body only (it names execute_data and return_value).
 */
#define SPIKE_NOT_IMPLEMENTED()                                                                    \
    do {                                                                                           \
        (void)execute_data;                                                                        \
        (void)return_value;                                                                        \
        zend_throw_error(NULL, "not implemented");                                                 \
    } while (0)

#endif /* ND_SPIKE_H */
