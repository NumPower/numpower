/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: php-src headers and the documented Zend API (zend_compile.h zend_op and znode_op,
 *             zend_execute.h EX/EX_VAR and zend_get_user_opcode_handler, zend_vm_opcodes.h,
 *             zend.h zend_error_at, SAPI.h sapi_module, TSRM thread-local storage conventions);
 *             C11 (N1570) _Thread_local
 */

/*
 * Spike (removed when the binding lands): the engine probe, the elision and fusion predicates, the
 * move experiment, the cost loop and NumPower\Spike\{probeReset, probeLog, userHandlers}.
 *
 * Everything in this file only READS the engine (the executing frame, its opline, the opline after it,
 * the operand slots, the user opcode handler table, the SAPI name). The one thing it writes is the
 * buffer pointer of an array object during the opt-in move experiment, and that happens inside
 * do_operation, in the call that computes the new result.
 *
 * Per-thread, per-request state. The ring of records and the two probe counters live in one block
 * (struct spike_probe_state) that spike_alloc.c allocates in GINIT (one per thread under ZTS), resets
 * in RINIT (so every request starts with an empty ring) and frees in GSHUTDOWN; it is reached through
 * the spike state. The ring holds no pointer to engine memory (file and function names are copied into
 * a small table), so nothing in it can dangle after a request ends.
 */

#include "../nd_php.h"
#include "spike.h"
#include "spike_alloc.h"
#include "spike_probe.h"

/* The ring. */

#define SPIKE_PROBE_RING 4096
#define SPIKE_PROBE_SITES 64
#define SPIKE_PROBE_NO_SITE 255
#define SPIKE_PROBE_FILE_MAX 192
#define SPIKE_PROBE_FUNC_MAX 112

/* Bits of spike_probe_record_data.flags. */
#define SPIKE_PF_FRAME_USER UINT32_C(0x0001)
#define SPIKE_PF_HAS_OPLINE UINT32_C(0x0002)
#define SPIKE_PF_HAS_NEXT UINT32_C(0x0004)
#define SPIKE_PF_CURRENT UINT32_C(0x0008)
#define SPIKE_PF_OP1_SLOT UINT32_C(0x0010)
#define SPIKE_PF_OP2_SLOT UINT32_C(0x0020)
#define SPIKE_PF_RESULT_SLOT UINT32_C(0x0040)
#define SPIKE_PF_SWAPPED UINT32_C(0x0080)
#define SPIKE_PF_CONSUMES UINT32_C(0x0100)
#define SPIKE_PF_HANDLER_CUR UINT32_C(0x0200)
#define SPIKE_PF_HANDLER_NEXT UINT32_C(0x0400)
#define SPIKE_PF_PHPDBG UINT32_C(0x0800)
#define SPIKE_PF_FUSION UINT32_C(0x1000)
#define SPIKE_PF_ELISION UINT32_C(0x2000)
#define SPIKE_PF_RESULT_IS_OP1 UINT32_C(0x4000)
#define SPIKE_PF_OP1_REF_TARGET UINT32_C(0x8000)
#define SPIKE_PF_OP2_DATA_SLOT UINT32_C(0x10000)

/* One call of do_operation. Plain numbers only: names are turned into strings when the log is read. */
typedef struct spike_probe_record_data {
    uint32_t flags;
    uint32_t ex_extended_value;
    uint32_t ex_lineno;
    uint32_t next_extended_value;
    uint32_t next_op1_var;
    uint32_t next_op2_var;
    int32_t op1_rc; /* object refcount of the dereferenced operand, -1 when it is not an object */
    int32_t op2_rc;
    uint8_t site; /* index into the site table */
    uint8_t op;
    uint8_t ex_opcode;
    uint8_t ex_op1_type;
    uint8_t ex_op2_type;
    uint8_t ex_result_type;
    uint8_t next_opcode;
    uint8_t next_op1_type;
    uint8_t next_op2_type;
} spike_probe_record_data;

/* The file and the function of a frame, stored once however many records share them. */
typedef struct spike_probe_site {
    char file[SPIKE_PROBE_FILE_MAX];
    char func[SPIKE_PROBE_FUNC_MAX];
} spike_probe_site;

struct spike_probe_state {
    int64_t count;
    int64_t dropped;
    int64_t predicate_evals;
    int32_t site_count;
    spike_probe_record_data ring[SPIKE_PROBE_RING];
    spike_probe_site sites[SPIKE_PROBE_SITES];
};

size_t spike_probe_state_size(void) {
    return sizeof(struct spike_probe_state);
}

void spike_probe_rinit(spike_probe_state *st) {
    if (st == NULL) {
        return;
    }
    /*
     * The ring and the site table need no clearing for an empty probe: a record is written in full before it is
     * counted, a site is written in full before the site count covers it, and the readers look below the counts only.
     * So a request that does not use the probe pays four stores. The whole block is cleared when an INI entry of the
     * probe is on, so that the requests of a measurement start from the same bytes.
     */
    if (ND_G(spike_probe) != 0 || ND_G(spike_move) != 0 || ND_G(spike_predicate_reps) != 0 || ND_G(spike_warn) != 0) {
        memset(st, 0, sizeof *st);
    }
    st->count = 0;
    st->dropped = 0;
    st->predicate_evals = 0;
    st->site_count = 0;
}

/* The probe state of the running thread; NULL when GINIT could not allocate it. */
static spike_probe_state *spike_probe_get(void) {
    const spike_state *st = spike_state_get();

    return st != NULL ? st->probe : NULL;
}

/* Reading the engine. */

/* The executing frame and the oplines the predicates look at. */
typedef struct spike_view {
    zend_execute_data *ex; /* the frame when it is user code, otherwise NULL */
    const zend_op *opline;
    const zend_op *next; /* the opline after opline when it lies inside the function's opcodes, else NULL */
} spike_view;

/* Fill the view; true when the engine is executing user code. */
static bool spike_view_load(spike_view *v) {
    zend_execute_data *execute_data = spike_current_execute_data();

    v->ex = NULL;
    v->opline = NULL;
    v->next = NULL;
    if (execute_data == NULL || EX(func) == NULL || !ZEND_USER_CODE(EX(func)->type)) {
        return false;
    }
    v->ex = execute_data;
    if (EX(opline) != NULL && EX(func)->op_array.opcodes != NULL) {
        /*
         * The engine may have stored no opline, or an older one (the JIT of some PHP versions does not store it for
         * ++ and -- of a property): the opline counts only when it is a line of the function's own opcodes (the
         * check of spike_user_opline, with the alignment as well), and the line after it only when that lies inside
         * the opcodes too. Anything else leaves the field NULL, and no predicate dereferences it.
         */
        const uintptr_t first = (uintptr_t)EX(func)->op_array.opcodes;
        const uintptr_t here = (uintptr_t)EX(opline);
        const uintptr_t end = first + (uintptr_t)EX(func)->op_array.last * sizeof(zend_op);

        if (here >= first && here + sizeof(zend_op) <= end && (here - first) % sizeof(zend_op) == 0) {
            v->opline = EX(opline);
            if (here + 2 * sizeof(zend_op) <= end) {
                v->next = v->opline + 1;
            }
        }
    }
    return true;
}

/* The twelve opcodes through which ++ and -- reach do_operation (binding.md#do-operation, step 3). */
static bool spike_probe_is_incdec_opcode(uint8_t opcode) {
    static const uint8_t table[] = {ZEND_PRE_INC,
                                    ZEND_PRE_DEC,
                                    ZEND_POST_INC,
                                    ZEND_POST_DEC,
                                    ZEND_PRE_INC_OBJ,
                                    ZEND_PRE_DEC_OBJ,
                                    ZEND_POST_INC_OBJ,
                                    ZEND_POST_DEC_OBJ,
                                    ZEND_PRE_INC_STATIC_PROP,
                                    ZEND_PRE_DEC_STATIC_PROP,
                                    ZEND_POST_INC_STATIC_PROP,
                                    ZEND_POST_DEC_STATIC_PROP};
    size_t i;

    for (i = 0; i < sizeof table / sizeof table[0]; i++) {
        if (table[i] == opcode) {
            return true;
        }
    }
    return false;
}

/* The compound assignment opcodes: the operator is in extended_value. */
static bool spike_probe_is_compound_opcode(uint8_t opcode) {
    return opcode == ZEND_ASSIGN_OP || opcode == ZEND_ASSIGN_DIM_OP || opcode == ZEND_ASSIGN_OBJ_OP ||
           opcode == ZEND_ASSIGN_STATIC_PROP_OP;
}

/* The operators a deferred result may flow into (binding.md#fusion-probe, rule 4). */
static bool spike_probe_is_fusable_operator(uint32_t opcode) {
    return opcode == ZEND_ADD || opcode == ZEND_SUB || opcode == ZEND_MUL || opcode == ZEND_DIV || opcode == ZEND_POW;
}

/* The predicates. */

/*
 * Rule 5 of the fusion predicate for one operand of the consumer: a numeric constant, or a defined CV, TMP or
 * VAR that holds an NDArray, an int or a float.
 */
static bool spike_fusion_other_operand_ok(const spike_view *v, const zend_op *consumer, uint8_t type, znode_op node) {
    zend_execute_data *execute_data = v->ex;
    const zval *zv;

    if (type == IS_CONST) {
        zv = spike_constant_operand(consumer, node);
        return Z_TYPE_P(zv) == IS_LONG || Z_TYPE_P(zv) == IS_DOUBLE;
    }
    if (type != IS_CV && type != IS_TMP_VAR && type != IS_VAR) {
        return false;
    }
    zv = EX_VAR(node.var);
    if (Z_TYPE_P(zv) == IS_INDIRECT) {
        zv = Z_INDIRECT_P(zv);
    }
    if (Z_TYPE_P(zv) == IS_REFERENCE) {
        zv = &Z_REF_P(zv)->val;
    }
    if (Z_TYPE_P(zv) == IS_LONG || Z_TYPE_P(zv) == IS_DOUBLE) {
        return true;
    }
    return Z_TYPE_P(zv) == IS_OBJECT && Z_OBJCE_P(zv) == numpower_ce_ndarray;
}

/* The fusion predicate over a loaded view (binding.md#fusion-probe, rules 1 to 8, without the size gate). */
static bool spike_fusion_eval(const spike_view *v, uint8_t opcode, const zval *result) {
    const zend_op *opline = v->opline;
    const zend_op *next = v->next;
    zend_execute_data *execute_data = v->ex;
    bool takes_op1;
    bool takes_op2;

    /* 1 and 2: a user frame whose opline is the executing opcode (and has a successor to look at). */
    if (execute_data == NULL || opline == NULL || next == NULL || opline->opcode != opcode) {
        return false;
    }
    /* 3: the result is the TMP slot of this opline. */
    if (opline->result_type != IS_TMP_VAR || result != EX_VAR(opline->result.var)) {
        return false;
    }
    /* 4: the next opline is an arithmetic operator, or ASSIGN_OP on a CV with one, and it takes this TMP. */
    if (next->opcode == ZEND_ASSIGN_OP) {
        if (next->op1_type != IS_CV || !spike_probe_is_fusable_operator(next->extended_value)) {
            return false;
        }
    } else if (!spike_probe_is_fusable_operator(next->opcode)) {
        return false;
    }
    takes_op1 = next->op1_type == IS_TMP_VAR && next->op1.var == opline->result.var;
    takes_op2 = next->op2_type == IS_TMP_VAR && next->op2.var == opline->result.var;
    if (!takes_op1 && !takes_op2) {
        return false;
    }
    /* 5: the consumer's other operand. */
    if (takes_op1 ? !spike_fusion_other_operand_ok(v, next, next->op2_type, next->op2)
                  : !spike_fusion_other_operand_ok(v, next, next->op1_type, next->op1)) {
        return false;
    }
    /* 6: no user opcode handler on either opcode, read now. */
    if (zend_get_user_opcode_handler(opline->opcode) != NULL || zend_get_user_opcode_handler(next->opcode) != NULL) {
        return false;
    }
    /* 7: not phpdbg. 8 (no external or user-owned leaf) always holds in the spike. */
    return sapi_module.name == NULL || strcmp(sapi_module.name, "phpdbg") != 0;
}

bool spike_fusion_predicate(uint8_t opcode, const zval *result) {
    /* A local: the sink needs no storage that outlives the call, so no thread shares it. */
    volatile int sink = 0;
    spike_view v;
    bool holds = false;

    if (spike_view_load(&v)) {
        holds = spike_fusion_eval(&v, opcode, result);
    }
    /* The store is a side effect the compiler must keep: the cost loop cannot be folded into one call. */
    sink = holds ? 1 : 0;
    (void)sink;
    return holds;
}

void spike_probe_eval_reps(uint8_t opcode, const zval *result, zend_long count) {
    spike_probe_state *st = spike_probe_get();
    volatile int sink = 0;
    zend_long i;

    for (i = 0; i < count; i++) {
        sink = spike_fusion_predicate(opcode, result) ? 1 : 0;
    }
    (void)sink;
    if (st != NULL) {
        st->predicate_evals += (int64_t)count;
    }
}

/* What the predicates need to know about one operand: the array behind it and its size. */
typedef struct spike_pview {
    php_ndarray *arr; /* NULL for a scalar */
    int64_t size;
    bool ok;
} spike_pview;

/* The operand as do_operation sees it: an int, a float or an initialised NDArray; anything else is not ok. */
static spike_pview spike_pview_of(zval *zv) {
    spike_pview p = {NULL, 0, false};

    if (Z_TYPE_P(zv) == IS_LONG || Z_TYPE_P(zv) == IS_DOUBLE) {
        p.size = 1;
        p.ok = true;
    } else if (Z_TYPE_P(zv) == IS_OBJECT && Z_OBJCE_P(zv) == numpower_ce_ndarray) {
        php_ndarray *nd = spike_nd_from_zval(zv);

        if ((nd->a.flags & SPIKE_ARR_INIT) != 0) {
            p.arr = nd;
            p.size = nd->a.size;
            p.ok = true;
        }
    }
    return p;
}

/* The size of the result of two operands, as spike_do_operation computes it; false when they do not fit. */
static bool spike_result_size(const spike_pview *l, const spike_pview *r, size_t *n) {
    if (!l->ok || !r->ok) {
        return false;
    }
    if (l->size == r->size || r->size == 1) {
        *n = (size_t)l->size;
        return true;
    }
    if (l->size == 1) {
        *n = (size_t)r->size;
        return true;
    }
    return false;
}

/*
 * The elision predicate for one operand (binding.md#elision-predicate, spike version): `received` is the zval the
 * handler got for it, before dereferencing, `arr` the array behind it (NULL for a scalar), n the output size.
 */
static bool spike_elision_eval(const spike_view *v, uint8_t opcode, const zval *received, uint8_t type, znode_op node,
                               const php_ndarray *arr, size_t n) {
    zend_object *object;

    /* 1 and 2: a user frame whose opline is the arithmetic opcode being executed. */
    if (v->ex == NULL || v->opline == NULL || v->opline->opcode != opcode || arr == NULL) {
        return false;
    }
    /* 3: a TMP or VAR, and the very slot of the opline. */
    if ((type != IS_TMP_VAR && type != IS_VAR) || !spike_is_operand_slot(v->ex, v->opline, received, type, node)) {
        return false;
    }
    /* 4: a lone, not weakly referenced object. */
    if (Z_TYPE_P(received) != IS_OBJECT) {
        return false;
    }
    object = Z_OBJ_P(received);
    if (GC_REFCOUNT(object) != 1 || (GC_FLAGS(object) & IS_OBJ_WEAKLY_REFERENCED) != 0) {
        return false;
    }
    /* 5 (spike): the array owns a heap buffer. 6 (spike): the result has the operand's size. */
    return (arr->a.flags & SPIKE_ARR_HEAP) != 0 && (size_t)arr->a.size == n;
}

/* The move experiment. */

bool spike_probe_move(uint8_t opcode, const zval *op1, const zval *op2, php_ndarray *left, php_ndarray *right,
                      size_t n, php_ndarray *dst) {
    spike_view v;
    spike_state *st;
    php_ndarray *src = NULL;

    if (!spike_view_load(&v) || v.opline == NULL) {
        return false;
    }
    if (left != NULL && (left->a.flags & SPIKE_ARR_SHELL) != 0 &&
        spike_elision_eval(&v, opcode, op1, v.opline->op1_type, v.opline->op1, left, n)) {
        src = left;
    } else if (right != NULL && (right->a.flags & SPIKE_ARR_SHELL) != 0 &&
               spike_elision_eval(&v, opcode, op2, v.opline->op2_type, v.opline->op2, right, n)) {
        src = right;
    }
    if (src == NULL) {
        return false;
    }

    /* Take the buffer: the shell is left empty (no data, size 0, no flags), which free_obj handles. */
    dst->a.data = src->a.data;
    dst->a.size = src->a.size;
    dst->a.flags = SPIKE_ARR_INIT | SPIKE_ARR_HEAP;
    src->a.data = NULL;
    src->a.size = 0;
    src->a.flags = 0;
    st = spike_state_get();
    if (st != NULL) {
        st->shells_moved++;
    }
    return true;
}

void spike_probe_mark_shell(uint8_t opcode, const zval *result, php_ndarray *dst) {
    if (spike_fusion_predicate(opcode, result)) {
        spike_state *st = spike_state_get();

        dst->a.flags |= SPIKE_ARR_SHELL;
        if (st != NULL) {
            st->shells_created++;
        }
    }
}

/* S16: a warning at the producer's line. */

void spike_probe_warn(void) {
    spike_view v;

    if (spike_view_load(&v) && v.opline != NULL && v.ex->func->op_array.filename != NULL) {
        zend_error_at(E_WARNING, v.ex->func->op_array.filename, v.opline->lineno, "spike producer warning");
    }
}

/* Recording. */

/* Copy at most cap - 1 bytes; with keep_tail the last bytes of a long text are kept instead of the first ones. */
static void spike_probe_copy(char *dst, size_t cap, const char *src, size_t len, bool keep_tail) {
    if (len > cap - 1) {
        if (keep_tail) {
            src += len - (cap - 1);
        }
        len = cap - 1;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/* The name of a function as a frame shows it: {main}, name, or Class::name. */
static void spike_probe_func_name(const zend_function *func, char *out, size_t cap) {
    const zend_string *name = func->common.function_name;
    const zend_class_entry *scope = func->common.scope;
    char text[SPIKE_PROBE_FUNC_MAX + 8];
    size_t len = 0;
    size_t part;

    if (name == NULL) {
        spike_probe_copy(out, cap, "{main}", sizeof("{main}") - 1, false);
        return;
    }
    if (scope != NULL && scope->name != NULL) {
        part = ZSTR_LEN(scope->name) < sizeof text - 3 ? ZSTR_LEN(scope->name) : sizeof text - 3;
        memcpy(text, ZSTR_VAL(scope->name), part);
        text[part] = ':';
        text[part + 1] = ':';
        len = part + 2;
    }
    part = ZSTR_LEN(name) < sizeof text - 1 - len ? ZSTR_LEN(name) : sizeof text - 1 - len;
    memcpy(text + len, ZSTR_VAL(name), part);
    len += part;
    text[len] = '\0';
    spike_probe_copy(out, cap, text, len, false);
}

/*
 * The index of the site (file, function) of a frame's function in the table, adding it when it is new;
 * NO_SITE when the table is full. An internal function has no file.
 */
static uint8_t spike_probe_site_for(spike_probe_state *st, const zend_function *func) {
    char file[SPIKE_PROBE_FILE_MAX] = {0};
    char name[SPIKE_PROBE_FUNC_MAX] = {0};
    int32_t i;

    if (ZEND_USER_CODE(func->type) && func->op_array.filename != NULL) {
        spike_probe_copy(file, sizeof file, ZSTR_VAL(func->op_array.filename), ZSTR_LEN(func->op_array.filename), true);
    }
    spike_probe_func_name(func, name, sizeof name);
    for (i = 0; i < st->site_count; i++) {
        if (strcmp(st->sites[i].file, file) == 0 && strcmp(st->sites[i].func, name) == 0) {
            return (uint8_t)i;
        }
    }
    if (st->site_count >= SPIKE_PROBE_SITES) {
        return SPIKE_PROBE_NO_SITE;
    }
    spike_probe_copy(st->sites[st->site_count].file, sizeof st->sites[0].file, file, strlen(file), false);
    spike_probe_copy(st->sites[st->site_count].func, sizeof st->sites[0].func, name, strlen(name), false);
    return (uint8_t)st->site_count++;
}

/* The object refcount of a (dereferenced) operand, or -1 when it is not an object. */
static int32_t spike_probe_refcount(const zval *zv) {
    return Z_TYPE_P(zv) == IS_OBJECT ? (int32_t)GC_REFCOUNT(Z_OBJ_P(zv)) : -1;
}

/* The facts about the executing opline and the one after it that need no operand; returns the flag bits. */
static uint32_t spike_probe_opline_facts(const spike_view *v, uint8_t opcode, spike_probe_record_data *rec) {
    const zend_op *opline = v->opline;
    const zend_op *next = v->next;
    uint32_t flags = SPIKE_PF_HAS_OPLINE;

    rec->ex_opcode = opline->opcode;
    rec->ex_extended_value = opline->extended_value;
    rec->ex_lineno = opline->lineno;
    rec->ex_op1_type = opline->op1_type;
    rec->ex_op2_type = opline->op2_type;
    rec->ex_result_type = opline->result_type;
    if (opline->opcode == opcode ||
        (spike_probe_is_compound_opcode(opline->opcode) && opline->extended_value == (uint32_t)opcode) ||
        (spike_probe_is_incdec_opcode(opline->opcode) && (opcode == ZEND_ADD || opcode == ZEND_SUB))) {
        flags |= SPIKE_PF_CURRENT;
    }
    if (zend_get_user_opcode_handler(opline->opcode) != NULL) {
        flags |= SPIKE_PF_HANDLER_CUR;
    }
    if (next != NULL) {
        flags |= SPIKE_PF_HAS_NEXT;
        rec->next_opcode = next->opcode;
        rec->next_extended_value = next->extended_value;
        rec->next_op1_type = next->op1_type;
        rec->next_op1_var = EX_VAR_TO_NUM(next->op1.var);
        rec->next_op2_type = next->op2_type;
        rec->next_op2_var = EX_VAR_TO_NUM(next->op2.var);
        if ((next->op1_type == IS_TMP_VAR && next->op1.var == opline->result.var) ||
            (next->op2_type == IS_TMP_VAR && next->op2.var == opline->result.var)) {
            flags |= SPIKE_PF_CONSUMES;
        }
        if (zend_get_user_opcode_handler(next->opcode) != NULL) {
            flags |= SPIKE_PF_HANDLER_NEXT;
        }
    }
    return flags;
}

/* The slot facts: which operand zvals are the slots of the opline, and whether the handler got them crossed. */
static uint32_t spike_probe_slot_facts(const spike_view *v, const zval *result, const zval *op1, const zval *op2) {
    const zend_op *opline = v->opline;
    zend_execute_data *execute_data = v->ex;
    const bool op1_slot = spike_is_operand_slot(execute_data, opline, op1, opline->op1_type, opline->op1);
    const bool op2_slot = spike_is_operand_slot(execute_data, opline, op2, opline->op2_type, opline->op2);
    uint32_t flags = 0;

    if (op1_slot) {
        flags |= SPIKE_PF_OP1_SLOT;
    }
    if (op2_slot) {
        flags |= SPIKE_PF_OP2_SLOT;
    }
    if ((opline->result_type == IS_TMP_VAR || opline->result_type == IS_VAR || opline->result_type == IS_CV) &&
        result == EX_VAR(opline->result.var)) {
        flags |= SPIKE_PF_RESULT_SLOT;
    }
    /* Crossed: the handler's op1 is the opline's op2 and the other way round (and the two are not one slot). */
    if (!(op1_slot && op2_slot) && spike_is_operand_slot(execute_data, opline, op1, opline->op2_type, opline->op2) &&
        spike_is_operand_slot(execute_data, opline, op2, opline->op1_type, opline->op1)) {
        flags |= SPIKE_PF_SWAPPED;
    }
    /* What the in-place guard of a compound assignment compares (open check S1, the identity guard). */
    if (result == op1) {
        flags |= SPIKE_PF_RESULT_IS_OP1;
    }
    if ((opline->op1_type == IS_CV || opline->op1_type == IS_VAR) &&
        spike_is_reference_value(EX_VAR(opline->op1.var), op1)) {
        flags |= SPIKE_PF_OP1_REF_TARGET;
    }
    /* Only when the line after the opline lies inside the function's opcodes (v->next). */
    if (v->next != NULL && spike_is_op_data_operand(execute_data, opline, op2, false)) {
        flags |= SPIKE_PF_OP2_DATA_SLOT;
    }
    return flags;
}

void spike_probe_record(uint8_t opcode, zval *result, zval *op1, zval *op2) {
    spike_probe_state *st = spike_probe_get();
    spike_probe_record_data *rec;
    spike_view v;
    zval *a = op1;
    zval *b = op2;
    uint32_t flags = 0;
    spike_pview left;
    spike_pview right;
    size_t n = 0;
    bool user_frame;

    if (st == NULL) {
        return;
    }
    if (st->count >= SPIKE_PROBE_RING) {
        st->dropped++;
        return;
    }
    rec = &st->ring[st->count];
    memset(rec, 0, sizeof *rec);
    rec->op = opcode;
    rec->site = SPIKE_PROBE_NO_SITE;

    ZVAL_DEREF(a);
    ZVAL_DEREF(b);
    rec->op1_rc = spike_probe_refcount(a);
    rec->op2_rc = spike_probe_refcount(b);
    left = spike_pview_of(a);
    right = spike_pview_of(b);

    user_frame = spike_view_load(&v);
    if (user_frame) {
        flags |= SPIKE_PF_FRAME_USER;
        rec->site = spike_probe_site_for(st, v.ex->func);
    } else {
        /* An internal frame (array_sum, pow, ...) is named by its function; with no frame there is nothing to name. */
        zend_execute_data *execute_data = spike_current_execute_data();

        if (execute_data != NULL && EX(func) != NULL) {
            rec->site = spike_probe_site_for(st, EX(func));
        }
        if (zend_get_user_opcode_handler(opcode) != NULL) {
            flags |= SPIKE_PF_HANDLER_CUR;
        }
    }
    if (user_frame && v.opline != NULL) {
        const zend_op *opline = v.opline;

        flags |= spike_probe_opline_facts(&v, opcode, rec) | spike_probe_slot_facts(&v, result, op1, op2);
        if (spike_fusion_eval(&v, opcode, result)) {
            flags |= SPIKE_PF_FUSION;
        }
        if (spike_result_size(&left, &right, &n) &&
            (spike_elision_eval(&v, opcode, op1, opline->op1_type, opline->op1, left.arr, n) ||
             spike_elision_eval(&v, opcode, op2, opline->op2_type, opline->op2, right.arr, n))) {
            flags |= SPIKE_PF_ELISION;
        }
    }
    if (sapi_module.name != NULL && strcmp(sapi_module.name, "phpdbg") == 0) {
        flags |= SPIKE_PF_PHPDBG;
    }
    rec->flags = flags;
    st->count++;
}

/* Reading the ring: probeLog() and the counters. */

void spike_probe_counters(zval *arr) {
    const spike_probe_state *st = spike_probe_get();

    /* No probe state (GINIT could not allocate it): nothing was recorded or evaluated. */
    add_assoc_long(arr, "probe_dropped", st != NULL ? (zend_long)st->dropped : 0);
    add_assoc_long(arr, "predicate_evals", st != NULL ? (zend_long)st->predicate_evals : 0);
}

/* The name of an opcode without the ZEND_ prefix. */
static void spike_probe_add_opcode(zval *row, const char *key, uint8_t opcode) {
    const char *name = zend_get_opcode_name(opcode);

    if (name == NULL) {
        add_assoc_string(row, key, "UNKNOWN");
        return;
    }
    if (strncmp(name, "ZEND_", 5) == 0) {
        name += 5;
    }
    add_assoc_string(row, key, name);
}

static void spike_probe_add_type(zval *row, const char *key, uint8_t type) {
    const char *text;

    switch (type) {
    case IS_CONST:
        text = "CONST";
        break;
    case IS_TMP_VAR:
        text = "TMP";
        break;
    case IS_VAR:
        text = "VAR";
        break;
    case IS_CV:
        text = "CV";
        break;
    case IS_UNUSED:
        text = "UNUSED";
        break;
    default:
        text = "NONE";
        break;
    }
    add_assoc_string(row, key, text);
}

/* The slot number of an operand that is a variable, null for the other operand types. */
static void spike_probe_add_var(zval *row, const char *key, uint8_t type, uint32_t var) {
    if (type == IS_TMP_VAR || type == IS_VAR || type == IS_CV) {
        add_assoc_long(row, key, (zend_long)var);
    } else {
        add_assoc_null(row, key);
    }
}

static void spike_probe_add_rc(zval *row, const char *key, int32_t rc) {
    if (rc >= 0) {
        add_assoc_long(row, key, (zend_long)rc);
    } else {
        add_assoc_null(row, key);
    }
}

/* The keys of the executing opline: nulls when the frame has no user opline. */
static void spike_probe_row_opline(zval *row, const spike_probe_record_data *rec) {
    if ((rec->flags & SPIKE_PF_HAS_OPLINE) != 0) {
        spike_probe_add_opcode(row, "ex_opcode", rec->ex_opcode);
        add_assoc_long(row, "ex_extended_value", (zend_long)rec->ex_extended_value);
        add_assoc_long(row, "ex_lineno", (zend_long)rec->ex_lineno);
        spike_probe_add_type(row, "ex_op1_type", rec->ex_op1_type);
        spike_probe_add_type(row, "ex_op2_type", rec->ex_op2_type);
        spike_probe_add_type(row, "ex_result_type", rec->ex_result_type);
    } else {
        add_assoc_null(row, "ex_opcode");
        add_assoc_null(row, "ex_extended_value");
        add_assoc_null(row, "ex_lineno");
        add_assoc_null(row, "ex_op1_type");
        add_assoc_null(row, "ex_op2_type");
        add_assoc_null(row, "ex_result_type");
    }
}

/* The keys of the opline after the executing one: nulls when it was not read. */
static void spike_probe_row_next(zval *row, const spike_probe_record_data *rec) {
    if ((rec->flags & SPIKE_PF_HAS_NEXT) != 0) {
        spike_probe_add_opcode(row, "next_opcode", rec->next_opcode);
        add_assoc_long(row, "next_extended_value", (zend_long)rec->next_extended_value);
        spike_probe_add_type(row, "next_op1_type", rec->next_op1_type);
        spike_probe_add_var(row, "next_op1_var", rec->next_op1_type, rec->next_op1_var);
        spike_probe_add_type(row, "next_op2_type", rec->next_op2_type);
        spike_probe_add_var(row, "next_op2_var", rec->next_op2_type, rec->next_op2_var);
    } else {
        add_assoc_null(row, "next_opcode");
        add_assoc_null(row, "next_extended_value");
        add_assoc_null(row, "next_op1_type");
        add_assoc_null(row, "next_op1_var");
        add_assoc_null(row, "next_op2_type");
        add_assoc_null(row, "next_op2_var");
    }
}

/* One record as an array, with the keys of docs/spec/binding.md#fusion-probe in that order. */
static void spike_probe_row(zval *row, const spike_probe_state *st, const spike_probe_record_data *rec) {
    const uint32_t f = rec->flags;

    array_init(row);
    spike_probe_add_opcode(row, "op", rec->op);
    add_assoc_bool(row, "frame_user", (f & SPIKE_PF_FRAME_USER) != 0);
    if (rec->site != SPIKE_PROBE_NO_SITE && (int32_t)rec->site < st->site_count) {
        add_assoc_string(row, "file", st->sites[rec->site].file);
        add_assoc_string(row, "func", st->sites[rec->site].func);
    } else {
        add_assoc_string(row, "file", "");
        add_assoc_string(row, "func", "");
    }
    spike_probe_row_opline(row, rec);
    add_assoc_bool(row, "opline_current", (f & SPIKE_PF_CURRENT) != 0);
    add_assoc_bool(row, "op1_is_slot", (f & SPIKE_PF_OP1_SLOT) != 0);
    add_assoc_bool(row, "op2_is_slot", (f & SPIKE_PF_OP2_SLOT) != 0);
    add_assoc_bool(row, "result_is_slot", (f & SPIKE_PF_RESULT_SLOT) != 0);
    add_assoc_bool(row, "swapped", (f & SPIKE_PF_SWAPPED) != 0);
    spike_probe_row_next(row, rec);
    add_assoc_bool(row, "next_consumes", (f & SPIKE_PF_CONSUMES) != 0);
    add_assoc_bool(row, "user_handler_cur", (f & SPIKE_PF_HANDLER_CUR) != 0);
    add_assoc_bool(row, "user_handler_next", (f & SPIKE_PF_HANDLER_NEXT) != 0);
    add_assoc_bool(row, "sapi_phpdbg", (f & SPIKE_PF_PHPDBG) != 0);
    add_assoc_bool(row, "fusion_pred", (f & SPIKE_PF_FUSION) != 0);
    add_assoc_bool(row, "elision_pred", (f & SPIKE_PF_ELISION) != 0);
    spike_probe_add_rc(row, "op1_rc", rec->op1_rc);
    spike_probe_add_rc(row, "op2_rc", rec->op2_rc);
    /* Not in the list of docs/spec/binding.md#fusion-probe: facts for the identity guard of the in-place trigger. */
    add_assoc_bool(row, "result_is_op1", (f & SPIKE_PF_RESULT_IS_OP1) != 0);
    add_assoc_bool(row, "op1_is_ref_target", (f & SPIKE_PF_OP1_REF_TARGET) != 0);
    add_assoc_bool(row, "op2_is_data_slot", (f & SPIKE_PF_OP2_DATA_SLOT) != 0);
}

ZEND_FUNCTION(NumPower_Spike_probeReset) {
    spike_probe_state *st = spike_probe_get();

    ZEND_PARSE_PARAMETERS_NONE();
    (void)return_value;

    if (st != NULL) {
        st->count = 0;
        st->dropped = 0;
        st->site_count = 0;
    }
}

ZEND_FUNCTION(NumPower_Spike_probeLog) {
    const spike_probe_state *st = spike_probe_get();
    int64_t i;

    ZEND_PARSE_PARAMETERS_NONE();

    if (st == NULL) {
        array_init(return_value);
        return;
    }
    array_init_size(return_value, (uint32_t)st->count);
    for (i = 0; i < st->count; i++) {
        zval row;

        spike_probe_row(&row, st, &st->ring[i]);
        add_next_index_zval(return_value, &row);
    }
}

/* NumPower\Spike\userHandlers() */

ZEND_FUNCTION(NumPower_Spike_userHandlers) {
    static const struct {
        const char *name;
        uint8_t opcode;
    } table[] = {{"ADD", ZEND_ADD},
                 {"SUB", ZEND_SUB},
                 {"MUL", ZEND_MUL},
                 {"DIV", ZEND_DIV},
                 {"MOD", ZEND_MOD},
                 {"POW", ZEND_POW},
                 {"SL", ZEND_SL},
                 {"SR", ZEND_SR},
                 {"BW_AND", ZEND_BW_AND},
                 {"BW_OR", ZEND_BW_OR},
                 {"BW_XOR", ZEND_BW_XOR},
                 {"BW_NOT", ZEND_BW_NOT},
                 {"ASSIGN_OP", ZEND_ASSIGN_OP},
                 {"ASSIGN_DIM_OP", ZEND_ASSIGN_DIM_OP},
                 {"ASSIGN_OBJ_OP", ZEND_ASSIGN_OBJ_OP},
                 {"ASSIGN_STATIC_PROP_OP", ZEND_ASSIGN_STATIC_PROP_OP}};
    size_t i;

    ZEND_PARSE_PARAMETERS_NONE();

    array_init(return_value);
    for (i = 0; i < sizeof table / sizeof table[0]; i++) {
        add_assoc_bool(return_value, table[i].name, zend_get_user_opcode_handler(table[i].opcode) != NULL);
    }
}
