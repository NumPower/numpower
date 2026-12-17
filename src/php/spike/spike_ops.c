/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#do-operation
 * References: php-src headers and the documented Zend API (zend_object_handlers.h do_operation,
 *             zend_compile.h opline layout, zend_vm_opcodes.h, zend_enum.h, zend_API.h
 *             zend_call_known_instance_method); IEEE 754-2019 (arithmetic); C11 (N1570) pow and fmod
 */

/*
 * Spike (removed when the binding lands): the do_operation handlers of NDArray and of
 * ArithmeticOperand.
 *
 * The handler contract is permanent (docs/spec/binding.md#do-operation and #compound-assignment):
 * the order of the steps, the in-place trigger, the guard for properties, the result rules and the
 * error path are what the real binding keeps. The arithmetic is not: it is a throwaway float64
 * elementwise operation over one-dimensional arrays, with a one-element operand repeated.
 *
 * Engine internals (the executing frame and its opline) are read here and nowhere else in the
 * binding code, which the general rules of docs/spec/binding.md allow during P1.
 */

#include "../nd_php.h"
#include "spike.h"
#include "spike_alloc.h"
#include "spike_probe.h"

/* Small helpers. */

/* The operator as written in PHP source. */
static const char *spike_op_symbol(uint8_t opcode) {
    switch (opcode) {
    case ZEND_ADD:
        return "+";
    case ZEND_SUB:
        return "-";
    case ZEND_MUL:
        return "*";
    case ZEND_DIV:
        return "/";
    case ZEND_MOD:
        return "%";
    case ZEND_POW:
        return "**";
    case ZEND_SL:
        return "<<";
    case ZEND_SR:
        return ">>";
    case ZEND_BW_AND:
        return "&";
    case ZEND_BW_OR:
        return "|";
    case ZEND_BW_XOR:
        return "^";
    case ZEND_BW_NOT:
        return "~";
    case ZEND_CONCAT:
        return ".";
    case ZEND_BOOL_XOR:
        return "xor";
    default:
        return "?";
    }
}

/*
 * The error path of docs/spec/binding.md#do-operation (step 8). The caller has thrown; a path that
 * forgot gets a generic error here, so that FAILURE never comes back without an exception. tmp, when
 * given, is the half-built result and is released.
 */
static zend_result spike_fail(uint8_t opcode, zval *result, zval *op1, zval *tmp) {
    if (tmp != NULL) {
        zval_ptr_dtor(tmp);
        ZVAL_UNDEF(tmp);
    }
    if (!spike_exception_pending()) {
        zend_throw_error(NULL, "NumPower: the operation failed");
    }
    if (result != op1) {
        ZVAL_UNDEF(result);
    }
    /* After FAILURE the engine would raise its own, second error for the unary operator. */
    return opcode == ZEND_BW_NOT ? SUCCESS : FAILURE;
}

/* Operands and the float64 elementwise kernels. */

typedef struct spike_operand {
    const double *data; /* the elements; for an int or a float, &value */
    int64_t size;
    double value;
    php_ndarray *array; /* the NDArray, or NULL for a scalar */
} spike_operand;

/*
 * Fill op from an int, a float or an initialised NDArray. Returns 1 on success, 0 when the value is of
 * another type (nothing thrown), -1 when an exception was thrown (an uninitialised NDArray).
 */
static int spike_operand_load(zval *zv, spike_operand *op) {
    op->array = NULL;
    op->value = 0.0;
    op->size = 1;
    if (Z_TYPE_P(zv) == IS_LONG) {
        op->value = (double)Z_LVAL_P(zv);
        op->data = &op->value;
        return 1;
    }
    if (Z_TYPE_P(zv) == IS_DOUBLE) {
        op->value = Z_DVAL_P(zv);
        op->data = &op->value;
        return 1;
    }
    if (Z_TYPE_P(zv) == IS_OBJECT && Z_OBJCE_P(zv) == numpower_ce_ndarray) {
        php_ndarray *nd = spike_nd_from_zval(zv);

        if ((nd->a.flags & SPIKE_ARR_INIT) == 0) {
            zend_throw_error(NULL, "NDArray is not initialized");
            return -1;
        }
        op->array = nd;
        op->data = nd->a.data;
        op->size = nd->a.size;
        return 1;
    }
    return 0;
}

/*
 * out[i] = a[i * sa] OP b[i * sb] for i in [0, n). A stride of 0 repeats a one-element operand. The
 * operands may be the output (in place) or each other ($a += $a): every element is read before it is
 * written, and no other overlap exists.
 */
typedef void (*spike_kernel_fn)(double *out, const double *a, size_t sa, const double *b, size_t sb,
                                size_t n);

#define SPIKE_DEFINE_KERNEL(name, expr)                                                            \
    static void name(double *out, const double *a, size_t sa, const double *b, size_t sb,        \
                     size_t n) {                                                                   \
        size_t i;                                                                                  \
        for (i = 0; i < n; i++) {                                                                  \
            const double x = a[i * sa];                                                            \
            const double y = b[i * sb];                                                            \
            out[i] = (expr);                                                                       \
        }                                                                                          \
    }

SPIKE_DEFINE_KERNEL(spike_kernel_add, x + y)
SPIKE_DEFINE_KERNEL(spike_kernel_sub, x - y)
SPIKE_DEFINE_KERNEL(spike_kernel_mul, x * y)
SPIKE_DEFINE_KERNEL(spike_kernel_div, x / y)
SPIKE_DEFINE_KERNEL(spike_kernel_pow, pow(x, y))
SPIKE_DEFINE_KERNEL(spike_kernel_mod, fmod(x, y))

/* NULL for an operator that float64 does not support (the shifts and the bitwise operators). */
static spike_kernel_fn spike_kernel_for(uint8_t opcode) {
    switch (opcode) {
    case ZEND_ADD:
        return spike_kernel_add;
    case ZEND_SUB:
        return spike_kernel_sub;
    case ZEND_MUL:
        return spike_kernel_mul;
    case ZEND_DIV:
        return spike_kernel_div;
    case ZEND_POW:
        return spike_kernel_pow;
    case ZEND_MOD:
        return spike_kernel_mod;
    default:
        return NULL;
    }
}

/* Reading the engine: the frame and the opline of the operation that is running. */

/* True when `execute_data` is a frame of user code (a function or the main script); false for no frame at all and for
 * the frame of an internal function. */
static bool spike_is_user_frame(zend_execute_data *execute_data) {
    return execute_data != NULL && EX(func) != NULL && ZEND_USER_CODE(EX(func)->type);
}

/* True when the engine is executing user code; false for no frame at all and for an internal function. */
static bool spike_in_user_frame(void) {
    return spike_is_user_frame(spike_current_execute_data());
}

/*
 * The opline of `execute_data` (the frame the engine is executing), or NULL when the call does not come from user
 * code (no frame, or an internal function such as array_sum, whose frame has no valid opline) and when the frame holds
 * no usable opline: the engine has stored none (the JIT of some PHP versions does not store it for ++ and -- of a
 * property) or the stored one is not a line of the function's own opcodes. The opline is only the one of the running
 * operation when the engine stored it before the call; a caller that relies on it has to check it against the
 * operands.
 */
static const zend_op *spike_user_opline(zend_execute_data *execute_data) {
    const zend_op_array *op_array;
    uintptr_t opline;
    uintptr_t first;
    uintptr_t end;

    if (!spike_is_user_frame(execute_data)) {
        return NULL;
    }
    op_array = &EX(func)->op_array;
    opline = (uintptr_t)EX(opline);
    first = (uintptr_t)op_array->opcodes;
    end = (uintptr_t)(op_array->opcodes + op_array->last);
    return opline >= first && opline < end ? EX(opline) : NULL;
}

/*
 * Step 5a of docs/spec/binding.md#do-operation, for a call that does not come from user code. The caller
 * of such a call (array_sum and array_product combining reference entries, pow) expects a PHP number back
 * and cannot take an array object, so the operation is refused with a \TypeError that names the function.
 * `what` is the class of the values the handler was asked to combine. The caller takes the error path.
 */
static void spike_throw_internal_frame(const char *what) {
    zend_execute_data *execute_data = spike_current_execute_data();
    const zend_function *func = execute_data != NULL ? EX(func) : NULL;

    if (func != NULL && func->common.function_name != NULL) {
        if (func->common.scope != NULL) {
            zend_type_error("%s::%s() cannot combine %s values; use the NumPower reductions instead",
                            ZSTR_VAL(func->common.scope->name), ZSTR_VAL(func->common.function_name), what);
        } else {
            zend_type_error("%s() cannot combine %s values; use the NumPower reductions instead",
                            ZSTR_VAL(func->common.function_name), what);
        }
    } else {
        zend_type_error("an internal function cannot combine %s values; use the NumPower reductions instead", what);
    }
}

/* True for the twelve opcodes that reach do_operation through increment_function and decrement_function. */
static bool spike_is_incdec_opcode(uint8_t opcode) {
    switch (opcode) {
    case ZEND_PRE_INC:
    case ZEND_PRE_DEC:
    case ZEND_POST_INC:
    case ZEND_POST_DEC:
    case ZEND_PRE_INC_OBJ:
    case ZEND_PRE_DEC_OBJ:
    case ZEND_POST_INC_OBJ:
    case ZEND_POST_DEC_OBJ:
    case ZEND_PRE_INC_STATIC_PROP:
    case ZEND_PRE_DEC_STATIC_PROP:
    case ZEND_POST_INC_STATIC_PROP:
    case ZEND_POST_DEC_STATIC_PROP:
        return true;
    default:
        return false;
    }
}

/*
 * Is `received` the right operand that `opline` hands to the arithmetic of the engine: the slot or the literal of the
 * op2 of ADD, SUB and ASSIGN_OP, the slot or the literal of the OP_DATA line of the three ASSIGN_*_OP forms, or the
 * value inside the reference that one of those slots holds (the engine dereferences the right operand before it
 * offers the operation to an object handler)? Only addresses are compared; nothing a stale opline points at is
 * followed.
 */
static bool spike_opline_names_right_operand(zend_execute_data *execute_data, const zend_op *opline,
                                             const zval *received) {
    switch (opline->opcode) {
    case ZEND_ADD:
    case ZEND_SUB:
    case ZEND_ASSIGN_OP:
        if (spike_is_operand_slot(execute_data, opline, received, opline->op2_type, opline->op2)) {
            return true;
        }
        return (opline->op2_type == IS_CV || opline->op2_type == IS_VAR || opline->op2_type == IS_TMP_VAR) &&
               spike_is_reference_value(EX_VAR(opline->op2.var), received);
    case ZEND_ASSIGN_DIM_OP:
    case ZEND_ASSIGN_OBJ_OP:
    case ZEND_ASSIGN_STATIC_PROP_OP:
        return spike_is_op_data_operand(execute_data, opline, received, true);
    default:
        return false;
    }
}

/*
 * True for the ++ or -- of user code: ADD or SUB of the integer 1 that increment_function and decrement_function
 * offer (docs/spec/binding.md#do-operation, step 3), without trusting the opline. `result`, `op1` and `op2` are the
 * zvals as received, not dereferenced.
 *
 * Both functions call the handler as (opcode, op1, op1, &one) with `one` a zval on the C stack: the result is the
 * left operand, and the right operand is never a slot of the frame, a literal of the function or the value inside a
 * reference. So a call from user code counts as ++ or -- when the executing opline is one of the twelve ++/--
 * opcodes, or when the result is the left operand and either the frame holds no usable opline or the opline does not
 * name `op2` as its right operand. The second case is what holds when the JIT calls its ++/-- helper for a property
 * without storing EX(opline) (seen in the function JIT of PHP 8.4.26 and 8.5.11): the opline is then an older
 * one of the same function, which names some other operand or none, or it has never been stored and is NULL. The
 * classification fails closed for the ++/-- rules (the refusal of NDArray, the object-only result of
 * ArithmeticOperand). The condition on the result keeps out the other operations whose right operand lives on the C
 * stack and whose result is a separate zval, such as a constant expression that the engine evaluates (a global
 * constant or a parameter default that adds 1 to an object made with new).
 */
static bool spike_is_incdec(uint8_t opcode, const zval *result, const zval *op1, const zval *op2) {
    zend_execute_data *execute_data = spike_current_execute_data();
    const zval *value = op2;
    const zend_op *opline;

    if ((opcode != ZEND_ADD && opcode != ZEND_SUB) || !spike_is_user_frame(execute_data)) {
        return false;
    }
    ZVAL_DEREF(value);
    if (Z_TYPE_P(value) != IS_LONG || Z_LVAL_P(value) != 1) {
        return false;
    }
    opline = spike_user_opline(execute_data);
    if (opline != NULL && spike_is_incdec_opcode(opline->opcode)) {
        return true;
    }
    return result == op1 && (opline == NULL || !spike_opline_names_right_operand(execute_data, opline, op2));
}

/*
 * Whether the property that a ZEND_ASSIGN_OBJ_OP writes may be updated in place
 * (docs/spec/binding.md#compound-assignment, the guard). False, so that the result is computed out of
 * place, for a readonly property, an asymmetric-visibility property the executing scope may not set, a
 * hooked property, and a property that the class serves through __get and __set. A dynamic property, and a
 * property whose name is only known at run time, are in place; the name of a static property used through an
 * instance follows the rule of a dynamic property. What cannot be decided (the object or
 * the name is not readable here) is out of place: the new array then goes through write_property, which
 * is always correct.
 */
static bool spike_property_in_place(zend_execute_data *execute_data, const zend_op *opline) {
    zval *object_zv;
    zval *name_zv;
    zend_object *object;
    zend_string *name;
    zend_property_info *info;

    switch (opline->op1_type) {
    case IS_UNUSED:
        object_zv = &EX(This);
        break;
    case IS_CV:
    case IS_VAR:
    case IS_TMP_VAR:
        object_zv = EX_VAR(opline->op1.var);
        if (Z_TYPE_P(object_zv) == IS_INDIRECT) {
            object_zv = Z_INDIRECT_P(object_zv);
        }
        break;
    default:
        return false;
    }
    ZVAL_DEREF(object_zv);
    if (Z_TYPE_P(object_zv) != IS_OBJECT) {
        return false;
    }
    object = Z_OBJ_P(object_zv);

    if (opline->op2_type == IS_CONST) {
        name_zv = spike_constant_operand(opline, opline->op2);
    } else if (opline->op2_type == IS_CV || opline->op2_type == IS_VAR || opline->op2_type == IS_TMP_VAR) {
        name_zv = EX_VAR(opline->op2.var);
        ZVAL_DEREF(name_zv);
    } else {
        return false;
    }
    if (Z_TYPE_P(name_zv) != IS_STRING) {
        return false;
    }
    name = Z_STR_P(name_zv);

    info = zend_get_property_info(object->ce, name, /* silent */ 1);
    if (info == ZEND_WRONG_PROPERTY_INFO) {
        /* Not accessible from here: only a __get or __set can have let the operation get this far. */
        return false;
    }
    if (info == NULL || (info->flags & ZEND_ACC_STATIC) != 0) {
        /* Dynamic, or not there at all; a static property that is named through an instance counts here as well:
         * the engine treats such a name as a dynamic one (it keeps no slot for it in the object, and info->offset
         * indexes the static members, so OBJ_PROP must never be applied to it). A dynamic property that exists is
         * in place; a name that does not exist can only be served by __get and __set. */
        if (object->properties != NULL && zend_hash_find(object->properties, name) != NULL) {
            return true;
        }
        return object->ce->__get == NULL && object->ce->__set == NULL;
    }
    if ((info->flags & ZEND_ACC_READONLY) != 0) {
        return false;
    }
    if (info->hooks != NULL) {
        return false;
    }
    if ((info->flags & ZEND_ACC_PPP_SET_MASK) != 0 && !zend_asymmetric_property_has_set_access(info)) {
        return false;
    }
    if (object->ce->__get != NULL || object->ce->__set != NULL) {
        /* A declared property that is unset or uninitialised is served by the magic methods. */
        if (Z_TYPE_P(OBJ_PROP(object, info->offset)) == IS_UNDEF) {
            return false;
        }
    }
    return true;
}

/*
 * The in-place trigger of docs/spec/binding.md#compound-assignment, without the conditions on op1's value
 * (an initialised NDArray that can hold the result): the call comes from user code, the executing opline is a
 * compound assignment whose operator is this one, the zvals the handler received are the ones that opline names
 * (condition 5: a stale opline fails here), and (for a property) the property may be written in place. op1 and op2
 * are the operands as received, not dereferenced. result == op1 is never the trigger.
 */
static bool spike_compound_in_place(uint8_t opcode, const zval *op1, const zval *op2) {
    zend_execute_data *execute_data = spike_current_execute_data();
    const zend_op *opline = spike_user_opline(execute_data);

    if (opline == NULL || opline->extended_value != (uint32_t)opcode ||
        !spike_compound_operands_match(execute_data, opline, op1, op2)) {
        return false;
    }
    /* The operand match holds for the four compound assignment opcodes only. */
    return opline->opcode != ZEND_ASSIGN_OBJ_OP || spike_property_in_place(execute_data, opline);
}

/* NDArray do_operation. */

zend_result spike_do_operation(uint8_t opcode, ND_INOUT zval *result, ND_INOUT zval *op1, zval *op2) {
    zval *a;
    zval *b;
    zval tmp;
    zval old;
    spike_operand left = {NULL, 0, 0.0, NULL};
    spike_operand right = {NULL, 0, 0.0, NULL};
    spike_kernel_fn kernel;
    size_t n;
    size_t left_stride;
    size_t right_stride;
    int status;
    bool moved;

    ZVAL_UNDEF(&tmp);

    /* 1. Entry. */
    if (spike_exception_pending()) {
        return FAILURE;
    }
    a = op1;
    ZVAL_DEREF(a);
    if (opcode == ZEND_BW_NOT) {
        /* Unary: op2 is unused. The error path returns SUCCESS for this operator. */
        if (spike_operand_load(a, &left) >= 0) {
            zend_type_error("operator ~ is not supported for float64 arrays");
        }
        return spike_fail(opcode, result, op1, NULL);
    }
    b = op2;
    ZVAL_DEREF(b);

    /* 2. The engine falls back to cast_object for these two. */
    if (opcode == ZEND_CONCAT || opcode == ZEND_BOOL_XOR) {
        return FAILURE;
    }

    /* Probe hook (docs/spec/binding.md#fusion-probe): before the ++/-- check, so that those calls are recorded too. */
    spike_probe_on_entry(opcode, result, op1, op2);

    /* 3. ++ and -- of user code: refused. The engine's cast to a number then fails, an exception is pending. */
    if (spike_is_incdec(opcode, result, op1, op2)) {
        zend_type_error("NDArray does not support ++ and --; use += 1 or -= 1");
        return spike_fail(opcode, result, op1, NULL);
    }

    /* 4. A foreign handler on the right: the engine never asks op2's handler once op1's has failed. */
    if (Z_TYPE_P(b) == IS_OBJECT && Z_OBJ_HANDLER_P(b, do_operation) != NULL &&
        Z_OBJ_HANDLER_P(b, do_operation) != spike_do_operation) {
        return Z_OBJ_HANDLER_P(b, do_operation)(opcode, result, op1, op2);
    }

    /* 5. Operand check. */
    status = spike_operand_load(a, &left);
    if (status > 0) {
        status = spike_operand_load(b, &right);
    }
    if (status == 0) {
        zend_type_error("cannot apply %s to %s and %s", spike_op_symbol(opcode), spike_type_name(a),
                        spike_type_name(b));
    }
    if (status <= 0) {
        return spike_fail(opcode, result, op1, NULL);
    }

    /* 5a. Internal frames: array_sum, array_product and pow expect a number, and an array object would be wrong there. */
    if (!spike_in_user_frame()) {
        spike_throw_internal_frame("NumPower\\NDArray");
        return spike_fail(opcode, result, op1, NULL);
    }

    kernel = spike_kernel_for(opcode);
    if (kernel == NULL) {
        zend_type_error("operator %s is not supported for float64 arrays", spike_op_symbol(opcode));
        return spike_fail(opcode, result, op1, NULL);
    }

    /* Sizes must be equal, or one side must have one element (it is repeated). */
    if (left.size == right.size || right.size == 1) {
        n = (size_t)left.size;
    } else if (left.size == 1) {
        n = (size_t)right.size;
    } else {
        zend_value_error("operands of size " ZEND_LONG_FMT " and " ZEND_LONG_FMT " cannot be broadcast together",
                         (zend_long)left.size, (zend_long)right.size);
        return spike_fail(opcode, result, op1, NULL);
    }
    left_stride = left.size == 1 ? 0 : 1;
    right_stride = right.size == 1 ? 0 : 1;

    /* Probe hook: the predicate cost loop of numpower.spike_predicate_reps. */
    spike_probe_on_size(opcode, result, n);

    /* 6. In place: a compound assignment whose target can hold the result; one that cannot, throws. */
    if (left.array != NULL && spike_compound_in_place(opcode, op1, op2)) {
        if (n != (size_t)left.size) {
            zend_value_error("the result of size " ZEND_LONG_FMT " does not fit the target of size " ZEND_LONG_FMT
                             "; a compound assignment never grows an array",
                             (zend_long)n, (zend_long)left.size);
            return spike_fail(opcode, result, op1, NULL);
        }
        kernel(left.array->a.data, left.data, left_stride, right.data, right_stride, n);
        if (result != op1 && result != a) {
            ZVAL_COPY(result, a);
        }
        return SUCCESS;
    }

    /* 7. New value: built in a local; when it replaces op1, op1's old value is released after the write. */
    if (object_init_ex(&tmp, numpower_ce_ndarray) != SUCCESS) {
        ZVAL_UNDEF(&tmp);
        return spike_fail(opcode, result, op1, NULL);
    }
    /* Probe hook, move experiment: an eligible shell operand donates its buffer, which then needs no allocation. */
    moved = spike_probe_move_enabled() &&
            spike_probe_move(opcode, op1, op2, left.array, right.array, n, spike_nd_from_zval(&tmp));
    if (!moved && !spike_array_alloc(spike_nd_from_zval(&tmp), n)) {
        return spike_fail(opcode, result, op1, &tmp);
    }
    kernel(spike_nd_from_zval(&tmp)->a.data, left.data, left_stride, right.data, right_stride, n);
    if (spike_probe_move_enabled()) {
        spike_probe_mark_shell(opcode, result, spike_nd_from_zval(&tmp));
    }

    /*
     * Release after write (docs/spec/binding.md#do-operation, step 7): the old value of op1 is kept in a local while
     * the result is written and is released afterwards, so that code run by the release (a destructor) finds the
     * variable holding the new value and never the one that is being destroyed. The old value of an NDArray handler
     * cannot run user code when it is freed (an int, a float or an NDArray); the order is the one the contract fixes
     * for every handler, and the one that ArithmeticOperand needs.
     */
    ZVAL_UNDEF(&old);
    if (result == op1) {
        ZVAL_COPY_VALUE(&old, op1);
    }
    ZVAL_COPY_VALUE(result, &tmp);
    zval_ptr_dtor(&old);
    spike_probe_on_written();
    return SUCCESS;
}

/* ArithmeticOperand do_operation. */

/* The name of the NumPower\Operator case of an operator, or NULL for an operator that has none. */
static const char *spike_operator_case_name(uint8_t opcode) {
    switch (opcode) {
    case ZEND_ADD:
        return "Add";
    case ZEND_SUB:
        return "Subtract";
    case ZEND_MUL:
        return "Multiply";
    case ZEND_DIV:
        return "Divide";
    case ZEND_MOD:
        return "Modulo";
    case ZEND_POW:
        return "Power";
    case ZEND_SL:
        return "ShiftLeft";
    case ZEND_SR:
        return "ShiftRight";
    case ZEND_BW_AND:
        return "BitwiseAnd";
    case ZEND_BW_OR:
        return "BitwiseOr";
    case ZEND_BW_XOR:
        return "BitwiseXor";
    case ZEND_BW_NOT:
        return "BitwiseNot";
    default:
        return NULL;
    }
}

static bool spike_is_arithmetic_operand(const zval *zv) {
    return Z_TYPE_P(zv) == IS_OBJECT && instanceof_function(Z_OBJCE_P(zv), numpower_ce_arithmetic_operand);
}

/*
 * The operator as the message names it: ++ or -- when the engine reached the handler through an increment or a
 * decrement (an ADD or SUB of the integer 1), otherwise the operator of the opcode.
 */
static const char *spike_operator_text(uint8_t opcode, bool incdec) {
    if (incdec) {
        return opcode == ZEND_ADD ? "++" : "--";
    }
    return spike_op_symbol(opcode);
}

/*
 * The result check of docs/spec/binding.md#do-operation (ArithmeticOperand). PHP's optimiser and its JIT model an
 * overloaded operator by a few result types only, and a debug PHP asserts on any other (a release JIT may
 * miscompile). Returns NULL when `value`, the result of operate(), may be used for this operator, otherwise the
 * words that list what the operator allows, for the message. other_is_float says whether the operand that is
 * not the ArithmeticOperand is a PHP float (nothing for ~). incdec says that the operation is a ++ or --, which
 * the optimiser models as leaving the variable an object, so only an object is allowed (the integer 1 that the
 * engine passes as the other operand is not a PHP float for this purpose).
 */
static const char *spike_operate_refusal(uint8_t opcode, const zval *value, bool other_is_float, bool incdec) {
    const bool is_object = Z_TYPE_P(value) == IS_OBJECT;
    const bool is_false = Z_TYPE_P(value) == IS_FALSE;
    const bool is_int = Z_TYPE_P(value) == IS_LONG;
    const bool is_float = Z_TYPE_P(value) == IS_DOUBLE;

    if (incdec) {
        return is_object ? NULL : "object (a variable keeps an object after ++ and --)";
    }
    switch (opcode) {
    case ZEND_ADD:
    case ZEND_SUB:
    case ZEND_MUL:
    case ZEND_DIV:
    case ZEND_POW:
        if (other_is_float) {
            return is_object || is_false || is_float ? NULL : "object, false or float (the other operand is a float)";
        }
        return is_object || is_false || is_int || is_float ? NULL : "object, false, int or float";
    case ZEND_MOD:
    case ZEND_SL:
    case ZEND_SR:
    case ZEND_BW_AND:
    case ZEND_BW_OR:
    case ZEND_BW_XOR:
        return is_object || is_false || is_int ? NULL : "object, false or int";
    case ZEND_BW_NOT:
        return is_object || is_int ? NULL : "object or int";
    default:
        return "no result";
    }
}

zend_result spike_ao_do_operation(uint8_t opcode, ND_INOUT zval *result, ND_INOUT zval *op1, zval *op2) {
    zval *a;
    zval *b = NULL;
    zval *other;
    zval params[3];
    zval retval;
    zval old;
    zend_object *operand;
    zend_object *other_object = NULL;
    zend_object *case_object;
    zend_function *method;
    const char *case_name;
    const char *refusal;
    bool reflected;
    bool other_is_float;
    bool incdec;

    ZVAL_UNDEF(&retval);

    /* Entry, as for NDArray. */
    if (spike_exception_pending()) {
        return FAILURE;
    }
    a = op1;
    ZVAL_DEREF(a);
    if (opcode != ZEND_BW_NOT) {
        b = op2;
        ZVAL_DEREF(b);
    }
    if (opcode == ZEND_CONCAT || opcode == ZEND_BOOL_XOR) {
        return FAILURE;
    }

    case_name = spike_operator_case_name(opcode);
    case_object = case_name != NULL ? zend_enum_get_case_cstr(numpower_ce_operator, case_name) : NULL;
    if (case_object == NULL) {
        zend_throw_error(NULL, "ArithmeticOperand does not support the operator %s", spike_op_symbol(opcode));
        return spike_fail(opcode, result, op1, NULL);
    }

    /* The ArithmeticOperand is op1 (reflected false) or, otherwise, op2 (reflected true). */
    if (spike_is_arithmetic_operand(a)) {
        operand = Z_OBJ_P(a);
        other = b;
        reflected = false;
    } else if (b != NULL && spike_is_arithmetic_operand(b)) {
        operand = Z_OBJ_P(b);
        other = a;
        reflected = true;
    } else {
        zend_throw_error(NULL, "the ArithmeticOperand handler was called without an ArithmeticOperand");
        return spike_fail(opcode, result, op1, NULL);
    }

    /* 5a. Internal frames, as for NDArray: no user code runs, and no value is produced, for such a call. */
    if (!spike_in_user_frame()) {
        spike_throw_internal_frame("NumPower\\ArithmeticOperand");
        return spike_fail(opcode, result, op1, NULL);
    }
    /*
     * Read now: operate() may change or free what `other` points to (a reference the caller still holds), and the
     * opline is the one of the caller's frame only until user code runs. For ++ and -- the other operand is the
     * integer 1 that the engine adds or subtracts (step 3 of do_operation).
     */
    other_is_float = other != NULL && Z_TYPE_P(other) == IS_DOUBLE;
    incdec = other != NULL && !reflected && spike_is_incdec(opcode, result, op1, op2);

    /* The method is looked up on every call; nothing is cached across requests. */
    method = (zend_function *)zend_hash_str_find_ptr_lc(&operand->ce->function_table, "operate",
                                                          sizeof("operate") - 1);
    if (method == NULL) {
        zend_throw_error(NULL, "ArithmeticOperand::operate() is not defined");
        return spike_fail(opcode, result, op1, NULL);
    }

    /* B4: user code runs next, and it may drop every other reference to these objects. */
    GC_ADDREF(operand);
    if (other != NULL && Z_TYPE_P(other) == IS_OBJECT) {
        other_object = Z_OBJ_P(other);
        GC_ADDREF(other_object);
    }

    ZVAL_OBJ(&params[0], case_object);
    if (other != NULL) {
        ZVAL_COPY_VALUE(&params[1], other);
    } else {
        ZVAL_NULL(&params[1]);
    }
    ZVAL_BOOL(&params[2], reflected);
    zend_call_known_instance_method(method, operand, &retval, 3, params);

    if (other_object != NULL) {
        OBJ_RELEASE(other_object);
    }
    OBJ_RELEASE(operand);

    if (spike_exception_pending()) {
        return spike_fail(opcode, result, op1, &retval);
    }
    if (Z_TYPE(retval) == IS_UNDEF) {
        zend_throw_error(NULL, "ArithmeticOperand::operate() returned no value");
        return spike_fail(opcode, result, op1, NULL);
    }
    if (Z_ISREF(retval)) {
        /* Not zend_unwrap_reference: its inline free uses a constant-size efree, which clang-cl cannot link
         * against the official Windows PHP (the sized allocator symbols are not exported). */
        zval inner;

        ZVAL_COPY_DEREF(&inner, &retval);
        zval_ptr_dtor(&retval);
        ZVAL_COPY_VALUE(&retval, &inner);
    }

    /*
     * Both checks below run with the pins already dropped, so a count that is not 1 means that someone other than
     * this call holds the object. First the result types of the table: otherwise the value is released and the
     * operator fails.
     */
    refusal = spike_operate_refusal(opcode, &retval, other_is_float, incdec);
    if (refusal != NULL) {
        zend_type_error("ArithmeticOperand::operate() returned %s for operator %s; allowed: %s",
                        spike_type_name(&retval), spike_operator_text(opcode, incdec), refusal);
        return spike_fail(opcode, result, op1, &retval);
    }
    /*
     * Then the object must be new. The optimiser models the object that an overloaded operator returns (and the
     * variable after ++ or --) as one with a single owner, and JIT code may destroy it without a reference count
     * test, which frees an object that $this, a property or the other operand still holds. A shared object is
     * released (its other owners keep it intact) and the operator fails.
     */
    if (Z_TYPE(retval) == IS_OBJECT && GC_REFCOUNT(Z_OBJ(retval)) != 1) {
        zend_type_error("ArithmeticOperand::operate() must return a new object; return a clone (operator %s)",
                        spike_operator_text(opcode, incdec));
        return spike_fail(opcode, result, op1, &retval);
    }

    /*
     * New value: what operate() returned replaces op1 when the operation writes into it. Release after write, as
     * for NDArray (docs/spec/binding.md#do-operation, step 7): op1 can be the ArithmeticOperand itself (++, --,
     * `$ao op= x`), a plain user object or an array (reflected, `$arr += $ao`), and releasing it can run a
     * destructor. The old value is kept in a local until the result is in place, so that the destructor sees the
     * new value in the variable and can read or reassign it safely.
     */
    ZVAL_UNDEF(&old);
    if (result == op1) {
        ZVAL_COPY_VALUE(&old, op1);
    }
    ZVAL_COPY_VALUE(result, &retval);
    zval_ptr_dtor(&old);
    return SUCCESS;
}
