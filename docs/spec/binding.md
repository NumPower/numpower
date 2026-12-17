<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: (this document)
References: php-src headers and documented Zend API; php-src at tag php-8.6.0 (BSD-3-Clause), read for
engine behaviour only (Zend/zend_operators.c, Zend/zend_observer.h, Zend/zend_alloc.h, main/main.c,
Zend/Optimizer/zend_inference.c, ext/standard/array.c), nothing adapted; C11 (ISO/IEC 9899:2011, draft N1570); PHPStan "Developing extensions" documentation;
Psalm "Plugins" documentation
-->

# PHP binding specification

This document is normative for the PHP side of NumPower: the object layout, the object-handler contracts, operator handling, compound assignment, the engine predicates for temporary reuse and statement fusion, the module lifecycle, leak checks, fiber observation, PHP version gates, the P1 spike API and the analyser extensions. Committed files cite it as `docs/spec/binding.md#<anchor>`; build and CI rules are in `docs/spec/build.md`.

The contracts here are permanent. In P1 a binding spike implements them over a throwaway one-dimensional float64 array, to prove them on every supported PHP version and JIT mode before the real core exists; the real binding reimplements them over the core. Behaviour that exists only in the spike is marked "spike (removed when the binding lands)".

General rules for all binding code:

- `src/php` is the only code that includes PHP headers, and `src/php/nd_php.h` is the only file there that includes them directly. The core (`src/core`, `src/kernels`) is Zend-free: it never includes a PHP header and never calls PHP. The binding converts PHP values to C completely before any core state exists, and converts results back after the core returns.
- **Engine internals are read, never changed.** `EX(...)`, `EX_VAR(...)`, `EG(current_execute_data)`, opline fields, `zend_get_user_opcode_handler()` and `ZEND_USER_CODE()` are read only from NumPower's own handlers, and only in `src/php/php_elide.c` (and, during P1, in `src/php/spike/`). NumPower installs no user opcode handlers, hijacks no function handlers, rewrites no source and keeps no cache keyed by an opline address. opcache and the JIT therefore behave as without NumPower, and code stays statically analysable.
- **Every Zend call can leave non-locally**: fatal errors and timeouts unwind with `longjmp`; error handlers, destructors and the garbage collector run user code; on PHP releases with the 2026 out-of-memory change, the process can exit. At any point that can reach Zend, only state the engine reclaims is live (request memory, or resources already attached to a PHP object) and nothing is half-done. The binding never uses `zend_try`.
- **No module-global "in progress" flags**: they survive bailouts and fiber suspensions. Depth counters are reset in RINIT, or the engine's own limits are used.
- **Corruption aborts, user mistakes never do.** A broken canary or magic value calls `nd_panic()`, which aborts. Bad input, user errors and allocation failures always become exceptions.

<a id="object-layout"></a>
## Object layout

Every `NumPower\NDArray` object is one allocation holding the array header, an embedded storage header, a small embedded payload and the engine's `zend_object`, which must be last:

```c
typedef struct php_ndarray {
    nd_array    a;             /* array header: 200 bytes */
    nd_storage  emb;           /* embedded storage header: 64 bytes (80 in debug builds) */
    char        emb_data[64];  /* embedded payload: 64 bytes, 8-byte aligned */
#if ND_DEBUG
    uint64_t    canary;        /* checked in free_obj */
#endif
    zend_object std;           /* MUST be last */
} php_ndarray;
```

`zend_object` is 56 bytes (checked in the 8.4 and 8.6 headers; the layout phpt checks every supported version). The object is allocated with `zend_object_alloc(sizeof(php_ndarray), ce)`, which requests `sizeof(php_ndarray) + zend_object_properties_size(ce)`. With no declared properties and without `ZEND_ACC_USE_GUARDS`, the second term is -16 (the unused one-slot property table inside `zend_object`), so the allocation is 16 bytes smaller than `sizeof`.

| Build | `sizeof(php_ndarray)` | offset of `std` | allocated | zend_mm bin | asserted |
|---|---|---|---|---|---|
| release | 384 B | 328 | 368 B | 384 B | yes, with 8 B of headroom |
| debug (`ND_DEBUG=1`) | 408 B | 352 | 392 B | 448 B | no |

These values were measured unchanged with cl 14.41 and 14.50, clang-cl 23, GCC 13 and 14 and Clang 23, on PHP 8.4, 8.5 and 8.6, NTS and ZTS, in official, debug and ASan builds (open check S9 in `docs/spec/build.md#open-checks`). An ASan build of the extension has `ND_DEBUG=0` and therefore the release layout.

**Assertions.**

- Always: `offsetof(php_ndarray, std) + sizeof(zend_object) == sizeof(php_ndarray)`: `std` is the last member and has no tail padding after it.
- Release builds: `sizeof(php_ndarray) - sizeof(zval) + 8 <= 384`: the allocation plus one reserved 8-byte word fits the 384-byte zend_mm bin.
- At MINIT, in debug builds: `ce->default_properties_count == 0 && !(ce->ce_flags & ZEND_ACC_USE_GUARDS)`, the condition under which the allocation drops the property slot.
- These assertions are never edited, loosened, reordered or deleted to make a build pass. A failure is reported with the compiler, the PHP version and the measured `sizeof` and `offsetof` values. The release assertion is permanent: the real binding keeps it in `src/php`.

**Headroom for one future field.** The 8 reserved bytes are for one pointer-sized field that a later phase adds (the autograd identity word, which makes the release allocation 376 B, still in the 384-B bin). The field is not declared before that phase. `php_ndarray` is private to `src/php`, every access goes through `offsetof`, and no C interface exposes it, so adding the field later changes nothing other code depends on. Debug builds (storage magic and owner fields, +16 B; canary, +8 B) use the 448-B bin; their size is recorded but not asserted, because performance is not measured in debug builds.

**Payload alignment.** The payload is 8-byte aligned (no `_Alignas`). Kernels use unaligned loads on embedded data. A 16-byte-aligned payload would pad the release struct to 400 B (allocation 384 B, no headroom) and break the `std`-last equality.

**Rules.**

- **Never a declared property and never a userland `__get`.** Either one adds a 16-byte property slot or property guards, which would push release builds with the future field into the 448-B bin. Every property, present and future, is virtual and served by `read_property`.
- **No dynamic properties:** the class has `ZEND_ACC_NO_DYNAMIC_PROPERTIES` (the stub uses `@strict-properties`); `write_property` throws and `get_property_ptr_ptr` returns NULL.
- **`GC_NOT_COLLECTABLE`** is set on every object: it holds no zvals, so it can never be part of a cycle, and `get_gc` reports nothing.
- **`offsetof`**: the handler table's `offset` is `offsetof(php_ndarray, std)`, and the struct is reached from a `zend_object *` by subtracting it. (`XtOffsetOf` no longer exists in PHP 8.6.)
- **Embedded storage.** Array data of at most 64 bytes lives inside the object, so a 0-d result costs a single allocation. Before the first view, export or alias of such data is created, the payload moves to heap storage (promote on first share). No view ever points into a PHP object, and the core needs no object-lifetime hooks.

**Spike stand-ins** (spike (removed when the binding lands)). `src/php/spike/spike_layout.h` uses stand-ins with the planned sizes, so the layout measurements carry over to the real binding:

- `spike_array`: exactly 200 bytes, 8-byte aligned: `double *data; int64_t size; uint32_t flags; uint32_t pad_; unsigned char reserved[176];`, with flags `SPIKE_ARR_HEAP`, `SPIKE_ARR_SHELL` and `SPIKE_ARR_INIT`;
- `spike_storage`: 64 bytes in release builds, 80 bytes in debug builds (`uint32_t magic; uintptr_t owner;` added);
- arrays of at most 8 float64 elements use the embedded payload, larger ones a heap buffer;
- the spike reports `sizeof` and the allocation size through `NumPower\Spike\engineInfo()` (`object_size`, `object_alloc_size`), and its layout phpt check the exact values of the table above.

<a id="handler-contract"></a>
## Handler contract

**Installation** (at MINIT, after class registration):

- `memcpy(&nd_handlers, &std_object_handlers, sizeof nd_handlers)`, then assign each used field **by name**. Never a positional or brace initialiser: PHP adds and changes handler fields between versions (8.5 added `clone_obj_with`; 8.6 made `offset` a `size_t`).
- Fields set: `offset`, `free_obj`, `clone_obj`, `read_dimension`, `write_dimension`, `has_dimension`, `unset_dimension`, `cast_object`, `compare`, `count_elements`, `get_properties_for`, `get_gc`, `read_property`, `write_property`, `has_property`, `unset_property`, `get_property_ptr_ptr`, `do_operation`. `dtor_obj` stays the default.
- On the class entry: `create_object`, `get_iterator`, and `ZEND_ACC_NO_DYNAMIC_PROPERTIES`.
- `NumPower\ArithmeticOperand` gets no `create_object`; its `ce->default_object_handlers` points to a copy of `std_object_handlers` with only `do_operation` replaced (see [do_operation](#do-operation)).

**Contracts.** The second column is permanent. The third column is spike behaviour (spike (removed when the binding lands)), which works on one-dimensional float64 arrays only.

| Handler | Contract | Spike behaviour |
|---|---|---|
| `create_object` | `zend_object_alloc(sizeof(php_ndarray), ce)` (zeroes everything before `std`); `zend_object_std_init`; `object_properties_init`; `std.handlers = &nd_handlers`; `GC_ADD_FLAGS(&obj->std, GC_NOT_COLLECTABLE)`; in debug builds set the canary and the embedded storage's magic value; increment the live-object counter ([leak checks](#leak-checks)). The array starts uninitialised. | — |
| `free_obj` | Unconditional and idempotent: release the array (safe on an all-zero or already released array; leaves it empty); in debug builds verify the canary and call `nd_panic()` on a mismatch; decrement the live-object counter, counting the object as swept when the engine is no longer active (`!EG(active)`; a swept object is one that was still referenced when the engine's final object sweep ran, not necessarily a leak: see [leak checks](#leak-checks)); then `zend_object_std_dtor`. Never tests `GC_REFCOUNT`; never allocates, throws, calls user code or reads other objects. | releasing frees the heap buffer when `SPIKE_ARR_HEAP` is set, then zeroes the array |
| `dtor_obj` | The default (the engine skips it after fatal errors, so it can hold no duty). | — |
| `clone_obj` | Always returns a valid object (the 8.4 VM does not check for NULL). Creates the clone through `create_object`, then `zend_objects_clone_members`, then deep-copies the array through the array API, never by copying the struct. On allocation failure: throw and return the empty clone. An uninitialised source: throw `\Error` and return the empty clone. A per-array record a later phase attaches (the autograd identity) is never shared with the clone. | deep copy of the float64 data |
| `__construct`, `__unserialize`, `__set_state` | Refuse an already initialised object (`\Error`). Validate every input before allocating anything. | `__construct(array $data)`: every element int or float, else `\TypeError` naming the index; values taken in iteration order, keys ignored; empty input allowed. `__serialize()` returns `['data' => list<float>]`. `__unserialize()` requires the key `data` holding a list of int or float (`\ValueError` / `\TypeError`). `__set_state()` is static, validates the same way and returns a new object |
| every method | First checks that the object is initialised and throws `\Error` otherwise: unserialisation and reflection can expose an uninitialised object. | message `NDArray is not initialized` |
| `read_dimension` | A NULL offset (the append fetch `$a[]`, which also arrives in read mode) throws and returns NULL. `ZVAL_DEREF(offset)`. In `BP_VAR_IS` mode an out-of-range offset returns NULL with no exception. Every other error returns NULL with an exception set. Success writes a fresh refcount-1 value into `rv` and returns `rv`. A write or read-write fetch through a basic index returns a view, so nested writes such as `$a[0][1] = 5` work; through an advanced index it throws, because the write would land in a copy. | int offsets only (negative counts from the end) give `ZVAL_DOUBLE`; out of range throws `\OutOfBoundsException` (in `BP_VAR_IS` mode: NULL); any other offset type throws `\TypeError`; write and read-write fetches behave like reads (no views exist) |
| `write_dimension` | A NULL offset (`$a[] = $x`) throws. Dereference the offset and the value; the value is borrowed. Overlap between value and target is detected; a self-write with identical geometry (same storage, offset, shape and strides) is skipped. | int offsets as in reads; the value is an int, a float or an NDArray of size 1, whose element is read first (so `$a[0] = $a` on a size-1 array is safe) |
| `has_dimension` | Returns 0 while an exception is pending. | `check_empty == 0`: the offset is in range; otherwise in range and the value is not 0.0 |
| `unset_dimension` | Throws. | — |
| `cast_object` | `_IS_BOOL`: throws `\ValueError` unless an exception is already pending, sets `ZVAL_FALSE` and returns SUCCESS (with FAILURE the engine would raise a fatal error instead). Every other type: FAILURE when an exception is pending; numeric casts produce exactly `IS_LONG` or `IS_DOUBLE`; `IS_STRING` produces an owned string. | `IS_LONG`, `IS_DOUBLE`, `_IS_NUMBER`: size-1 arrays only (`IS_LONG` through `zend_dval_to_lval` with a range check, else `\ValueError`); other sizes throw `\TypeError` and return FAILURE. `IS_STRING`: `[1.5, 2, -0]`, each value written with `smart_str_append_double(&s, v, (int)PG(serialize_precision), false)`. The bool-cast message says, in NumPower's words, that an array has no truth value and must be compared explicitly. `$a == true` throws as well, on every supported version: the engine casts the object to bool before it compares |
| `compare` | Returns `ZEND_UNCOMPARABLE` when an exception is pending, and after throwing. | NDArray against NDArray, int or float, both of size 1: numeric -1/0/1, NaN gives `ZEND_UNCOMPARABLE`. An NDArray of size other than 1 against anything throws `\ValueError` and returns `ZEND_UNCOMPARABLE`. Other operand types: `ZEND_UNCOMPARABLE` without throwing |
| `count_elements` | A 0-d array throws and returns FAILURE. | `*count = size`, SUCCESS (spike arrays are one-dimensional) |
| `get_properties_for` | For `DEBUG`, `VAR_EXPORT`, `JSON`, `ARRAY_CAST` and `GET_OBJECT_VARS`: a fresh refcount-1 table `['shape' => ..., 'dtype' => ..., 'data' => ...]`; its size is computed before allocating and capped at `HT_MAX_SIZE` (an error beyond it). NULL for every other purpose. `GET_OBJECT_VARS` is the purpose PHP 8.4 added for `get_object_vars()`; every supported version has it, so it is handled without a version check. | `['shape' => [n], 'dtype' => 'float64', 'data' => list<float>]` |
| `get_gc` | `*table = NULL; *n = 0; return NULL;` | — |
| `get_iterator` | By-reference iteration throws and returns NULL. The iterator holds the array with `ZVAL_OBJ_COPY`; its `dtor` releases only that reference and never frees the iterator itself; its `get_gc` reports the held array. `getIterator()` returns `zend_create_internal_iterator_zval(return_value, ZEND_THIS)`. | iterator allocated with `emalloc` and `zend_iterator_init`; yields float values with int keys |
| `read_property` | Virtual read-only properties, written into `rv`; names compared with `zend_string_equals_literal`. Unknown name: in `BP_VAR_IS` mode return `&EG(uninitialized_zval)`; otherwise throw `\Error` and return `&EG(uninitialized_zval)`. The final property set is `shape`, `dtype`, `ndim`, `size`, `strides`, `itemsize`, `nbytes` and `device`. | `size` (int) and `shape` (`[size]`) |
| `has_property` | True for the virtual properties (with `check_empty` semantics), false otherwise. | `size`, `shape` |
| `write_property`, `unset_property` | Throw `\Error`; `write_property` returns `&EG(error_zval)`. | — |
| `get_property_ptr_ptr` | Returns NULL, so the engine always goes through `read_property` and `write_property`. | — |
| `do_operation` | See [do_operation](#do-operation). | — |

**Binding bans** (enforced by `tools/ci/check_bans.php`, see `docs/spec/build.md#static-analysis`): no `zend_try`; no persistent `pemalloc` (it aborts or exits on failure); no `GC_REFCOUNT` in `free_obj`; no brace-initialised handler tables; no `ZVAL_COPY(result, op1)` without `if (result != op1)`; no `ZEND_ASSERT` as an extension invariant (it compiles out on release PHP; `ND_ASSERT` is used); no `GC_ADDREF` on a `zend_array *` (opcache literal arrays are immutable; `GC_TRY_ADDREF` pins arrays); no warning, notice or deprecation raised in the middle of a handler: warnings are emitted only after the result is written and the replaced old value and the borrowed operands are released (step 7 of [do_operation](#do-operation)).

<a id="do-operation"></a>
## do_operation

`zend_result do_operation(uint8_t opcode, zval *result, zval *op1, zval *op2)` is the object handler through which PHP's operators reach NumPower.

**What reaches it.**

- `+ - * / % ** << >> & | ^ ~ .` and `xor` (opcodes `ZEND_ADD`, `ZEND_SUB`, `ZEND_MUL`, `ZEND_DIV`, `ZEND_MOD`, `ZEND_POW`, `ZEND_SL`, `ZEND_SR`, `ZEND_BW_AND`, `ZEND_BW_OR`, `ZEND_BW_XOR`, `ZEND_BW_NOT`, `ZEND_CONCAT`, `ZEND_BOOL_XOR`). Comparisons never reach it (they use `compare`).
- Unary minus arrives as a multiplication by the integer -1; unary plus as a multiplication by 1.
- `++` and `--` arrive as `ZEND_ADD` / `ZEND_SUB` with `op2` the integer 1 and `result == op1`. The engine's increment and decrement functions hold that 1 in a zval on the C stack, so `op2` is never a slot of the frame, a literal of the function or the value inside a reference.
- Compound assignment arrives with `result == op1` for variables and untyped properties, but with a fresh `result` zval for typed properties, references and object dimensions.

**Operand order.** `+ - / % ** << >>` arrive in source order. For the commutative `* & | ^`, the engine swaps the operands when op1's operand type ranks lower (CONST < TMP < VAR < CV), both when compiling and in opcache: `2 * $nd` arrives as `($nd, 2)` and `($a + $b) * $x` as `($x, T)`. Results never depend on the order.

**Contract**, in this order:

1. **Entry.** `if (EG(exception)) return FAILURE;`. Copy `op1` and `op2` into locals and `ZVAL_DEREF` both (`op2` can be a reference for `% << >> .`). `ZEND_BW_NOT` is unary (`op2` is unused) and is handled before the binary steps.
2. **`ZEND_CONCAT` and `ZEND_BOOL_XOR`** return FAILURE without an exception. The engine then falls back to `cast_object`: string conversion for `.`, and the bool cast (which throws) for `xor`.
3. **Increment and decrement.** The call is a `++` or `--` of user code when all of these hold: `EG(current_execute_data)` is set and its frame is user code; the opcode is `ZEND_ADD` or `ZEND_SUB`; `op2`, dereferenced, is the integer 1; and either
   - `EX(opline)->opcode` is one of the twelve increment/decrement opcodes (`ZEND_PRE_INC`, `ZEND_PRE_DEC`, `ZEND_POST_INC`, `ZEND_POST_DEC`, the same four with `_OBJ`, and the same four with `_STATIC_PROP`), or
   - `result == op1`, and the frame holds no usable opline (`EX(opline)` is NULL or is not a line of the function's own opcodes) or the opline does not name `op2` as its right operand. "Names" means: `op2` is the `op2` slot or literal of a `ZEND_ADD`, `ZEND_SUB` or `ZEND_ASSIGN_OP` opline, or the slot or literal of the `ZEND_OP_DATA` line of `ZEND_ASSIGN_DIM_OP`, `ZEND_ASSIGN_OBJ_OP` or `ZEND_ASSIGN_STATIC_PROP_OP`, or the value inside a reference that one of those variable slots holds. Only addresses are compared; nothing a stale opline points at is followed.

   The opline alone cannot be trusted, because the function JIT of some PHP releases calls its property `++`/`--` helper without storing `EX(opline)` (see [compound assignment](#compound-assignment), condition 5); the second branch recognises those calls, because the 1 they pass lives on the C stack. The condition `result == op1` keeps out other operations whose right operand also lives on the C stack but whose result is a separate zval, such as a constant expression the engine evaluates (`const X = new NDArray([1.0]) + 1;`, or a parameter default of that form). A plain `+ 1` or `- 1` is never taken for `++`/`--`; the spike's test checks 34 such forms (CONST, CV, reference, TMP, call, property and dimension operands, all four compound assignments, parameter defaults; NDArray and ArithmeticOperand).

   For an NDArray, throw `\TypeError` (telling the user to write `+= 1`) through the error path and return FAILURE. The engine then tries `cast_object(_IS_NUMBER)`, which fails because an exception is pending, so the variable or property keeps its old value. All twelve opcodes are needed: without the property and static-property forms, `$o->p++` and `A::$p--` would silently rebind to a new array while `$a++` throws. The same classification decides the `++`/`--` result rule of an ArithmeticOperand (below).
4. **Delegation to a foreign handler, for every binary operator.** If `op2` is an object whose handler table has a `do_operation` that is not NumPower's (GMP, `BcMath\Number`, `NumPower\ArithmeticOperand`, any other extension's class), tail-call that handler with the original, non-dereferenced zvals the engine passed, and return its result. Reason: the engine tries op1's handler and op2's handler as alternatives of one else chain, so once NumPower's handler (as op1) fails, op2's handler is never tried. Delegating from NumPower's handler is the only way a foreign right operand is served.
5. **Operand check.** Any other operand type (string, bool, null, array, object without a handler) takes the error path with `\TypeError`.
5a. **Internal frames.** If the executing frame is not user code (an internal function such as `array_sum()` or `array_product()` combining values that reach this handler), throw `\TypeError` naming that function and return FAILURE. Those callers expect a PHP number back: an array object there makes a debug PHP abort on the declared return type and lets a release opcache, which trusts it, read freed memory. The message names the function as `name()`, or `Class::method()` for a method frame (a frame without a function name is called "an internal function"), and the class of the values it was asked to combine: `NumPower\NDArray` here, `NumPower\ArithmeticOperand` in that class's handler, which applies the same refusal before it calls any user code. (PHP 8.4 to 8.6 call `cast_object` for plain NDArray entries and reach this handler only for references. `array_sum()` and `array_product()` catch the exception and turn it into a warning, returning a plain number; other internal callers such as `pow()` see the `\TypeError`, so `pow($nd, 2)` throws.)
6. **In place.** If the in-place trigger of [compound assignment](#compound-assignment) holds: compute into op1's storage, then `if (result != op1) ZVAL_COPY(result, op1);` with op1 dereferenced first (the copy is also skipped when `result` is that dereferenced zval, so `result` never receives a reference), and return SUCCESS.
7. **New value: release after write.**
   1. Build the result in a local `zval tmp` (`object_init_ex(&tmp, <NDArray class>)`, allocate, compute).
   2. Read everything needed from `op1` before the next step.
   3. When `result == op1`, move op1's old value into a local: `zval old; ZVAL_COPY_VALUE(&old, op1);`. The old value is not released yet.
   4. Write the result: `ZVAL_COPY_VALUE(result, &tmp);`.
   5. Only then, when `result == op1`, release the old value: `zval_ptr_dtor(&old);`. That release can run a destructor, an error handler or the garbage collector, and all of them already see the new value in the variable or property, never a slot that still holds the value being freed. Return SUCCESS.

   Releasing op1 before the result is written is wrong: the user code that the release runs could read, rebind or free the slot while it still holds the dying value. When `result != op1`, nothing of op1 is released here; its owner releases it. Warnings the operation raises (see the binding bans in [handler contract](#handler-contract)) still come after the result is written and the old value is released.

   A non-compound operation always returns a fresh refcount-1 object, never `op1` and never a cached object (temporary reuse, [elision predicate](#elision-predicate), only donates a buffer).
8. **Error** (any failure after entry): release `tmp` if it was created; throw if no exception is set yet; `if (result != op1) ZVAL_UNDEF(result);`; return FAILURE, **except for `ZEND_BW_NOT`, which returns SUCCESS**: after a FAILURE the engine would raise its own second type error for the unary operator.

**Spike arithmetic** (spike (removed when the binding lands); not to be extended):

- Operands are NDArray, int and float; ints are converted to double.
- `+ - * /` are IEEE 754 double operations (division by zero gives infinity or NaN, no exception); `**` is C `pow`; `%` is C `fmod`.
- `<< >> & | ^` and `~` throw `\TypeError` (not supported for float64).
- Sizes must be equal, or one side must have size 1 (it is broadcast); otherwise `\ValueError`.
- Unary minus is a plain multiplication by -1. The real binding routes a multiplication by an integer -1 to `negative` as the dtype policy specifies, and keeps a multiplication by 1 an ordinary multiply.

**`NumPower\ArithmeticOperand`.** An abstract class with one abstract method, `operate(Operator $op, mixed $other, bool $reflected): object|int|float|false`, for user types that take part in NumPower operator expressions. Its `do_operation`:

- follows the same entry, error, internal-frame (step 5a) and result rules as above;
- maps the opcode to the `NumPower\Operator` case of the same operator (looked up with `zend_enum_get_case_cstr`); `ZEND_CONCAT` and `ZEND_BOOL_XOR` return FAILURE silently;
- if op1 is the ArithmeticOperand, calls `op1->operate($op, $other = op2, $reflected = false)`; otherwise (op2 is the ArithmeticOperand) calls `op2->operate($op, op1, true)`. For `~` the other operand is `null`. `++` and `--` reach it as `operate(Operator::Add, 1, false)` and `operate(Operator::Subtract, 1, false)`; whether a call is a `++`/`--` is decided by the classification of step 3, read before `operate()` runs (user code may change the opline and the operands);
- calls through `zend_call_known_instance_method`, with the method looked up per call (`zend_hash_find_ptr_lc`); nothing is cached across requests;
- **pins before calling user code:** `GC_ADDREF` on the ArithmeticOperand and on every object operand before the call, released after it, so user code that unsets an operand cannot free it under the call; no scratch state or C-stack state is kept across the call;
- if `operate()` throws, takes the error path;
- **checks the returned type per operator** before using it, because PHP's optimizer and JIT assume an overloaded operator yields only these types (a debug PHP asserts and a release JIT may miscompile otherwise). The declared return type already rejects strings, arrays, null and `true`; the handler also rejects the per-operator exclusions below with `\TypeError` (message naming the operator and the returned type), releases the value and takes the error path:

  | Operator | Allowed results |
  |---|---|
  | `+ - * / **` | object, `false`, int, float; **not int** when the other operand is a PHP float |
  | `% << >> & \| ^` | object, `false`, int |
  | `~` | object, int |
  | `++` and `--` (all twelve forms) | object only: the optimizer keeps the variable's object type after an increment or decrement |

  "The other operand is a PHP float" is read before the call, from the operand as received (`IS_DOUBLE`); the integer 1 of `++`/`--` is not a float. The messages name `++` or `--` for those calls, not `+` or `-`.

  **A returned object must be new:** its reference count, after the handler drops its own pins, must be 1. PHP's optimizer treats an overloaded operator's object result as a fresh refcount-1 object, and JIT code may destroy it without a reference-count test; returning `$this`, a property or `$other` would destroy an object that something else still holds. A shared object throws `\TypeError` ("operate() must return a new object; return a clone"), after the type check; the object itself is released, so its other holders keep it intact. Compound-assignment results need no such rule for NumPower's own handler: for `ZEND_ASSIGN_OP`, `ZEND_ASSIGN_DIM_OP` and `ZEND_ASSIGN_OBJ_OP` the optimizer already models an object result that may be shared, so returning op1's object after an in-place operation is safe.

- turns the returned value into the result through the "new value" rules (step 7, release after write): the pins taken before the call are released first, then, when `result == op1`, op1's old value is moved to a local, the returned value is written to `result`, and only then is the old value released. A compound assignment on an ArithmeticOperand rebinds the variable and is never in place.

When an NDArray is op1 and an ArithmeticOperand is op2, NumPower's handler delegates (step 4) and `operate()` sees `reflected: true`. When the ArithmeticOperand is op1, its own handler runs first and NumPower's is never called.

**Known engine limits** (documented for users):

- When a GMP or `BcMath\Number` value is op1 and its handler fails, the engine never calls NumPower's handler. (`$nd + $gmp` is delegated and GMP's handler throws its own `\TypeError`; `$gmp + $nd` gives the same error with GMP as op1; for `($a + $b) * $gmp` the compiler swaps the operands, so GMP is op1 there too.)
- With bit 16 of `opcache.optimization_level` set (the optimizer ignores operator overloading), operators on objects break; the module information table warns when that bit is set.
- opcache rewrites `$x += 1` into `++$x` when its type inference says `$x` is numeric. NDArray variables are inferred as objects and are not affected; a variable the inference wrongly takes for a number would meet the `++` refusal of step 3.
- **The JIT's property `++`/`--` helper.** The function JIT of 8.4 before 8.4.28 (seen on 8.4.26 and 8.4.27) and of 8.5 before 8.5.13 (seen on 8.5.11 and 8.5.12) calls its helper for `++`/`--` of a property without storing `EX(opline)`. The classification of step 3 still recognises the operation and throws the required `\TypeError` (an ArithmeticOperand gets the object-only rule), but the engine mishandles an exception thrown in that frame: 8.5.11 and 8.5.12 crash (an access violation inside the engine, in both JIT modes), and the tracing JIT of 8.4.26 and 8.4.27 leaks the operand (one object on a release build; a debug PHP reports the leaks). No extension-side repair is known: the fault happens inside the engine while the exception is built in a frame whose `EX(opline)` is NULL, and storing an opline from the extension would break `try`/`catch` and live-range cleanup. The extension therefore refuses to start on 8.4 before 8.4.28 and 8.5 before 8.5.13 ([version gates](#version-gates)). 8.4.28, 8.5.13 and 8.6.0 show none of this.
- **PHP 8.3, no longer supported** (the reason is in [version gates](#version-gates)). Its function JIT has the same stale opline (seen on 8.3.35 and 8.3.37), its tracing JIT leaked the operand of a failed property `++`/`--` (8.3.37), and, the reason it is not supported, its function JIT corrupts memory when an exception is thrown during a property `++`/`--`: the engine's exception handling frees the result of the previous opline although an assignment has already moved that result into a variable, which is a use-after-free and a double free on release builds and an object-store assertion on debug builds. Plain PHP code triggers it too; the `\TypeError` NumPower must throw for `$obj->nd++` is one more trigger, and no 8.3 release fixes it. The module does not run on any 8.3 release ([version gates](#version-gates)).

<a id="compound-assignment"></a>
## Compound assignment

`$a op= $b` on an NDArray mutates the array in place. This is a deliberate semantic, not an optimisation.

**In-place trigger.** The operation is computed in place only when all of these hold:

1. `EG(current_execute_data)` is set and `ZEND_USER_CODE(EX(func)->type)`: the call comes from user code. Internal frames (for example `array_sum()` and `array_product()`, which call `do_operation` from inside the engine for entries that are references, on 8.4 to 8.6) are never in place; they are refused (step 5a of [do_operation](#do-operation)).
2. `EX(opline)->opcode` is `ZEND_ASSIGN_OP`, `ZEND_ASSIGN_DIM_OP`, `ZEND_ASSIGN_OBJ_OP` or `ZEND_ASSIGN_STATIC_PROP_OP`, and `EX(opline)->extended_value` equals the operation's opcode.
3. op1 is an initialised NDArray that can hold the result: the result dtype casts to op1's dtype under the same-kind rule, and the result shape broadcasts into op1's shape without growing it. A compound assignment whose result does not fit op1 throws.
4. For `ZEND_ASSIGN_OBJ_OP`, the target property is known and may be written in place (the guard below).
5. **Operand identity** (fails closed under a stale opline): the zvals the handler received are the ones the opline names. For `ZEND_ASSIGN_OP`, op1 is the variable slot `EX_VAR(opline->op1.var)`, or the value inside the reference that slot holds, or (a VAR slot of a computed variable name, `$$name op= ...`) the zval its INDIRECT points to, or the value inside the reference at that target; for `ZEND_ASSIGN_DIM_OP`, `ZEND_ASSIGN_OBJ_OP` and `ZEND_ASSIGN_STATIC_PROP_OP`, op2 is the slot or literal named by the `ZEND_OP_DATA` line that follows, or the value inside a reference that a variable slot of that line holds (the engine dereferences the right operand of `+ - * / **` before calling the handler; for `%` it passes the raw slot). Only addresses are compared. If the check fails, the operation is computed out of place and nothing is thrown. Why it is needed: the function JIT of some PHP releases calls its property increment/decrement helper without storing `EX(opline)`. It was seen doing so on 8.4.26 and 8.4.27 and on 8.5.11 and 8.5.12 (and, before PHP 8.3 support ended, on 8.3.35 and 8.3.37), and not on 8.4.28, 8.5.13 or 8.6.0; on the releases the module accepts, the condition stays as a guard that fails closed. The handler then sees an older opline of the same function, sometimes a compound assignment with the same operator (which satisfies condition 2), or none at all (NULL, which fails condition 2). Such a call is an increment: its op2 is the 1 on the C stack and its op1 a property slot or a copy, so it does not match the operands an `ASSIGN_*_OP` opline names. The condition rejected every stale call in every run (on PHP 8.3.37, measured while 8.3 was supported, with the function JIT it turned 741 wrong in-place operations of a probe run into 0), and every legitimate compound-assignment form stays in place.

The condition `result == op1` is **not** used as the trigger: typed properties, references and object dimensions pass a fresh `result` zval although the operation is a compound assignment.

**Guard for readonly, asymmetric-visibility, hooked and magic properties.** For `ZEND_ASSIGN_OBJ_OP` the binding looks the property up with `zend_get_property_info()` for the class of the object in `opline->op1` and the property name in `opline->op2`, and computes **out of place** only when:

- the property is readonly;
- the property has asymmetric visibility and the executing scope may not set it (PHP 8.4+);
- the property has hooks (PHP 8.4+); the new array is then passed to the set hook;
- the class handles the property through `__get`/`__set`; the new array is then passed to `__set` (user code decides what is stored, so the array is not modified before it can reject the value).

Dynamic properties stay in place. A name that is not a declared property of the object's class is in place only when the object has a dynamic property of that name; otherwise it is in place only when the class has neither `__get` nor `__set` (a name that does not exist can only be served by those methods). A **static property accessed through an instance** (`$o->p op= ...` where `p` is declared `static`) is treated exactly like a dynamic one: the engine does not give the access the static property's storage (it reports a notice and goes through the object's own property table), so the operation is in place only if a dynamic property of that name exists on the object, and otherwise only when the class has neither `__get` nor `__set`. Declared static properties reached with `A::$p` are a different opcode (`ZEND_ASSIGN_STATIC_PROP_OP`) and are not affected by this rule. A non-constant name (`$o->$name op= ...`, `opline->op2_type != IS_CONST`) is read from the operand at run time and looked up the same way, so the same rules apply to it. Whatever cannot be decided (the object or the name cannot be read, the name is not a string, the property is not accessible from the executing scope) is computed out of place, which is always correct because the new array then goes through `write_property`. Any hooked property counts, a get-only one included.

For readonly and asymmetric-visibility targets the engine then throws from `write_property` after `do_operation` returns, and because the result was computed out of place, the guaranteed error has no side effect: `$obj->ro -= $g` fails atomically and leaves the array unchanged. The documented in-place idiom is `$obj->ro['...'] op= $x`: the engine fetches a readonly or non-settable property that holds an object as a copy of the handle, so the dimension compound assignment mutates the array in place with no error.

**Aliasing semantics.**

- The array object keeps its identity (`spl_object_id()` is unchanged), and everything that holds it sees the new values: other variables (`$b = $a; $a += 1;` changes what `$b` shows), references (`$r = &$a; $r += $x;`), properties and array elements holding the same object, and every array that shares its storage.
- `$a op= $a` is well defined: the operation is elementwise.
- Variables, untyped and typed properties, static properties, typed references, array elements (`$arr['k'] op= $b` where the element is an NDArray), `ArrayAccess` elements (`$aa['k'] op= $b`, whose `offsetGet()` returns the NDArray and whose `offsetSet()` stores it back) and views (`$a['...'] op= $b`) are all updated in place.
- When op1 is not an NDArray (`$s += $nd` with a scalar `$s`, `$i *= $nd`), the result is a new array and the variable is rebound (the `result == op1` new-value path). A typed property whose type does not accept the result raises the engine's `\TypeError` and keeps its value.
- An ArithmeticOperand on the left rebinds to the value `operate()` returns; it is never in place.
- `++` and `--` on an NDArray throw `\TypeError` and leave the target unchanged ([do_operation](#do-operation) step 3), for variables, array elements, properties and static properties alike, also when the JIT has not stored the opline (the releases where that happens are listed in the known engine limits of [do_operation](#do-operation); the module does not start on them).
- `write_dimension` skips the final write-back when it receives an array with the same storage, offset, shape and strides as the target, so a dimension compound assignment writes the data once.
- An in-place operation interrupted by a timeout may leave the target partly written.
- In gradient-recording mode (a later phase), an in-place write on an array that is part of a gradient graph is recorded, or refused in the cases the autograd specification lists; the autograd specification defines this.

**Spike scope** (spike (removed when the binding lands)): all values are float64, so the dtype condition always holds; the size condition is that op2's size equals op1's size or is 1.

<a id="elision-predicate"></a>
## Elision predicate

Temporary elision lets an operator reuse the buffer of an operand that is about to die (an unnamed intermediate result) as its output, instead of allocating. It never changes results or object identity: the result is still a fresh object; only the data buffer moves. The decision lives in `src/php/php_elide.c`, fails closed, and has the kill switch INI `numpower.elide=0`.

**Rule set.** Operand N may donate its buffer to the output only if all of these hold:

1. The frame is user code (this excludes internal frames such as `array_sum()` and `array_product()`).
2. `EX(opline)->opcode` is the arithmetic opcode being executed.
3. The operand type is `IS_TMP_VAR` or `IS_VAR`, and the zval the handler received is `EX_VAR(opline->opN.var)`.
4. The object's refcount is 1 and it is not weakly referenced (`IS_OBJ_WEAKLY_REFERENCED` is clear).
5. The storage's refcount is 1 and it is whole-storage, owned, writable and aligned; it is not external or read-only, and it has no pending readers.
6. The result dtype and shape equal the operand's.

For `np\` functions and methods called with a frame, conditions 4 and 5 suffice. No inline cache is used: a cache keyed by opline address can return stale data after `include` or `eval` frees op arrays without opcache. The rule is tested with the IR JIT of PHP 8.4 and later. With gradient recording on (a later phase), the recorder takes its references to saved operands before this check, so a saved operand fails condition 5 and an elided output is a new value for autograd.

**Spike version** (spike (removed when the binding lands)): conditions 1–4 as above; "the array owns its buffer" (a heap buffer) stands in for condition 5, and "the result size equals the operand's size" for condition 6. The spike evaluates the predicate for the probe ([fusion probe](#fusion-probe)) and for the move experiment:

- with `numpower.spike_move=1`, a result for which the fusion predicate holds (evaluated without the size gate, so the experiment also runs on small arrays) is marked as a shell (`SPIKE_ARR_SHELL`);
- when a later operation receives a shell operand that satisfies the elision predicate, it moves the shell's buffer into its own result (takes the data pointer and heap flag, leaves the shell's array empty) and counts `shells_moved`;
- the engine then frees the TMP shell through its own refcount-1 path, and `free_obj` handles the empty shell because it is idempotent;
- results with the move on must be bit-identical to results with it off, with no ASan report, no leak and a live-object count of 0. This is the refcount-1 move-safety question (open check S7 in `docs/spec/build.md#open-checks`). Measured: it holds in every build and mode, including ASan and debug PHP with the tracing JIT at hot counters of 1, and on the 8-op chain the move cuts the allocations eightfold (one per statement instead of one per operation).

<a id="fusion-probe"></a>
## Fusion probe

Statement-scoped fusion (a later phase) defers an operator result into the very next operator of the same expression, so that both run in one pass. P1 decides nothing about deferral; it implements the predicate that will decide it and measures, on every supported PHP version and JIT mode, whether the engine facts the predicate relies on hold. The predicate lives in `src/php/php_elide.c` in the real binding, fails closed and has the kill switch `numpower.fuse=0`.

**Statement-fusion predicate.** A result may be deferred into its consumer only if all of these hold (the size gate, output elements at or above a calibrated threshold, is evaluated first):

1. The frame is user code.
2. `EX(opline)->opcode` is the executing opcode.
3. `result == EX_VAR(opline->result.var)` and the result type is `IS_TMP_VAR`. This refuses opcache's CV results and the JIT's direct writes into call-argument slots.
4. `opline + 1` is `ZEND_ADD`, `ZEND_SUB`, `ZEND_MUL`, `ZEND_DIV` or `ZEND_POW`, or a `ZEND_ASSIGN_OP` with a CV op1 and one of those as `extended_value`; and its op1 or op2 is exactly (`IS_TMP_VAR`, `opline->result.var`). The operand type is compared too, because a CONST's `var` field is a literal offset.
5. The consumer's other operand is a numeric CONST, or a defined CV, TMP or VAR holding an NDArray, int or float. This refuses undefined variables, strings, foreign objects and ArithmeticOperand, each of which would run a diagnostic, user code or a foreign handler before NumPower's handler.
6. No user opcode handler is installed for either opcode (`zend_get_user_opcode_handler()`, read on every call).
7. The SAPI is not phpdbg.
8. No leaf is external storage or owned by a user object (always true in the spike).
9. With gradient recording on, no operand carries an autograd identity (a later phase; before it, no array carries one).

Rules 2 and 3 of this predicate, like conditions 2 and 3 of the [elision predicate](#elision-predicate), are the operand-identity condition for arithmetic opcodes: the result (or the donating operand) the handler received must be the slot the opline names, so an opline the engine did not store (see [compound assignment](#compound-assignment), condition 5) fails them.

Why adjacency is enough: arithmetic handlers continue at `opline + 1` without an interrupt check, so nothing runs between producer and consumer (no user code, `yield`, fiber switch, timeout, signal handler or debugger stop). `@`, `try`, calls, `yield` and the dimension, property and static-property compound assignments (whose value sits in an `OP_DATA` opline) are never adjacent. Fusion never changes results, warnings or object identity; opcache and the JIT can change only which operations fuse. The deferral rules themselves (forcing, warning order, replay) belong to the fusion phase's specification.

**What the spike measures** (spike (removed when the binding lands)):

- **Probe hook.** With `numpower.spike_probe=1`, `do_operation` calls the probe after the entry checks and before the increment/decrement check, so increment and decrement calls are recorded too; the unary `~` (handled before the hook) and the declined `.` and `xor` are not recorded. Each call appends one record to a per-thread ring of 4096 entries (when full, records are dropped and counted). The ring and the two probe counters live in a block of the per-thread spike state: allocated in GINIT, emptied in every RINIT, freed in GSHUTDOWN, and holding no pointer into engine memory (file and function names are copied). `NumPower\Spike\probeReset()` clears the ring within a request and `NumPower\Spike\probeLog()` returns it. A record holds:
  - `op` (the opcode name); `frame_user`, `file`, `func`;
  - the current opline: `ex_opcode`, `ex_extended_value`, `ex_lineno`, `ex_op1_type`, `ex_op2_type`, `ex_result_type`;
  - `opline_current`: `ex_opcode` equals the operation; or it is a compound-assignment opcode whose `extended_value` equals the operation; or it is one of the twelve increment/decrement opcodes with the operation `ZEND_ADD` or `ZEND_SUB`;
  - slot identity: `op1_is_slot`, `op2_is_slot` (for TMP/VAR/CV operands, whether the zval pointer received, before dereferencing, is `EX_VAR(opline->opN.var)`; for CONST, whether it is `RT_CONSTANT(opline, opline->opN)`), `result_is_slot`;
  - `swapped` (the handler's op1 is the opline's op2 slot and vice versa);
  - the next opline: `next_opcode`, `next_extended_value`, `next_op1_type`, `next_op1_var`, `next_op2_type`, `next_op2_var`, and `next_consumes` (its op1 or op2 is exactly (`IS_TMP_VAR`, this `result.var`), whatever that opline is: the test is structural, so it is also true when a `JMP_SET` (`?:`), a `COALESCE` (`??`), a `RETURN` or an `ASSIGN` reads the TMP, where `fusion_pred` is false because the consumer is not an arithmetic operator);
  - `user_handler_cur`, `user_handler_next`; `sapi_phpdbg`;
  - `fusion_pred` (the fusion predicate without the size gate, at the moment of the call), `elision_pred`; `op1_rc`, `op2_rc` (object refcounts);
  - three more keys, the pointer relations the operand-identity condition uses: `result_is_op1` (the handler received one zval for the result and op1), `op1_is_ref_target` (op1 is the value inside the reference that the opline's CV or VAR operand holds) and `op2_is_data_slot` (op2 is the slot or literal of the `ZEND_OP_DATA` line that follows).
- **Cases** (`tests/spike/cases/`), each printing its probe log: the 8-op chain `((((((((a + b) * a) - b) * 0.5) + a) * b) - 1.0) * a)` at top level and inside a function, with 1-element and 8192-element arrays; `($a+$b)*($c+$d)`; `($a+$b)*$gmp`; `($a+$b) ?: $c` and `($a+$b) ?? $c`; `@($a+$b) * $c`; `($a+$b) * yield`; `($a+$b) * Fiber::suspend($x)`; `$a += $b * $c`, `$a[0] += $b * $c`, `$o->p += $b * $c`; a four-line expression where, with `numpower.spike_warn=1`, each result is followed by `zend_error_at(E_WARNING, <file>, <producer line>, ...)`, recording the line a user error handler receives and the line `zend_get_executed_lineno()` reports; the user-handler table; compound assignment on readonly, asymmetric-visibility and hooked properties; the opline seen for `++`/`--` on a variable, an array element, untyped and typed properties and a static property; `++`/`--` on an NDArray (a property of a parameter with a class type or none, of an object in another variable, a variable, an array element, a static property) directly after a statement that leaves an opline of a known kind behind, with and without a surrounding `try`, 40 runs each (the stale-opline case); a 100,000-iteration hot loop of the chain with the move experiment on.
- **Modes.** Every case runs in a fresh process in each mode: `off` (opcache on, JIT disabled), `function` and `tracing` (JIT on, `opcache.jit_buffer_size=64M`, tracing with all hot counters at 1), `nocache` (opcache off), each with `opcache.file_update_protection=0` and with the JIT state asserted; optionally under `phpdbg -qrr`; and with Xdebug (modes develop, coverage, debug, profile, trace) and PCOV for the user-handler table.
- **Cost.** `numpower.spike_predicate_reps=R` makes `do_operation` evaluate the size gate (spike threshold: 4096 output elements) and then the fusion predicate R times into a volatile sink before computing; a negative R forces the gate open. The cost run times `$c = $a + $b;` on 1-element arrays, 2,000,000 iterations, minimum of 7 runs, for R = 0, 1, 101, -1 and -101, and reports the gate overhead `t(1) - t(0)` (budget: 2 ns or less on the 1-element add), the cost of one full evaluation `(t(-101) - t(-1)) / 100`, allocations per operation and the `memory_get_usage()` change per operation.
- **Output.** `tests/spike/run_probe.php` writes one JSON document (outside the repository) and a summary: whether every opline was current per mode, adjacency counts per case, swap observations, user handlers, move checksums and shells moved, and the cost numbers. The answers are open checks S1–S8, S15 and S16 in `docs/spec/build.md#open-checks`.

Condition 6 turns fusion off under the tools that install user opcode handlers on these opcodes (open check S5): Xdebug in mode `coverage` hooks all twelve operators and the four compound assignments, so fusion is off under it; Xdebug in mode `trace` hooks only the four compound assignments, so fusion into a compound assignment is off; Xdebug's `develop`, `debug` and `profile` modes and PCOV hook none of them.

**What was measured** (the numbers are in `docs/spec/build.md#open-checks`, S1 to S8, S15 and S16): the opline is current in every record except `++`/`--` of a property under the function JIT of the releases listed in [compound assignment](#compound-assignment), condition 5; adjacency and the result slot behave as the predicate assumes (it was never true where it must be false); the compiler, not the handler, swaps the operands of `* & | ^`; phpdbg is detected; the shell move is safe; a predicate evaluation costs about 2 ns and the closed size gate stays within the 2 ns budget (clang-cl builds come close to it); the guard of readonly, asymmetric-visibility and hooked properties behaves as specified; and a warning raised with `zend_error_at` reports the producer's line in every JIT mode.

<a id="lifecycle"></a>
## Lifecycle

| Hook | Duties |
|---|---|
| GINIT | Zero the module globals; `ZEND_TSRMLS_CACHE_UPDATE()` under ZTS. Uses `malloc` only (no request memory exists yet). Spike: allocates the per-thread spike state with `malloc`. Later phases install the allocator table here. |
| MINIT | First, refuse to start on a PHP patch release below the supported floor ([version gates](#version-gates)), before anything is registered. Register the INI entries; register the classes and functions from the generated arginfo; install the object handlers (see [handler contract](#handler-contract)); register the fiber observers (MINIT is the only time the engine accepts observer registration; see [fiber observer](#fiber-observer)); resolve the ISA tier and fill the kernel table (`docs/spec/build.md#isa-override`); look up `_femalloc` and decide whether `ZEND_HAS_OOM()` may be read (see [version gates](#version-gates)). |
| RINIT | `ZEND_TSRMLS_CACHE_UPDATE()` under ZTS. In debug builds, if the live-object counter is not 0, write one line to stderr (objects survived the previous request; a non-zero count at this point is leak evidence, see [leak checks](#leak-checks)); the counter is never reset. Spike: resets the per-request spike counters. Later phases begin the per-request core context here. |
| RSHUTDOWN | No memory work: objects are still alive at this point. |
| POST_ZEND_DEACTIVATE | In debug builds, if objects were swept, write `numpower: <n> NDArray objects were still alive at shutdown` to stderr and reset the swept count. This message is informational: a swept object is not a leak by itself ([leak checks](#leak-checks)). Never raises and never allocates (no `zend_try` protects post-deactivate hooks). Later phases sweep the request's external resources here. |
| MSHUTDOWN | In P1 nothing beyond unregistering the INI entries. Later phases join the thread pool here. |
| GSHUTDOWN | `free` only (runs once per thread; threaded SAPIs restart threads). Spike: frees the spike state. Later phases assert that persistent memory is back to zero. |

**Why this order.** PHP's request shutdown calls RSHUTDOWN before the executor frees the objects that survive the script (`free_obj` runs for them then, even after a fatal error), and calls POST_ZEND_DEACTIVATE after that and before the memory manager shuts down. Anything tied to objects is therefore cleaned in `free_obj` or POST_ZEND_DEACTIVATE, never in RSHUTDOWN. Worker SAPIs (FrankenPHP worker mode, RoadRunner, Swoole) never reach RSHUTDOWN between jobs, so request end is never relied on: every call must be leak-free on its own.

**INI entries.**

| Entry | Mode | Default | Meaning |
|---|---|---|---|
| `numpower.isa` | `INI_SYSTEM` | `auto` | ISA tier request (`docs/spec/build.md#isa-override`) |
| `numpower.spike_probe` | `INI_SYSTEM` | `0` | spike (removed when the binding lands): enables the probe hook |
| `numpower.spike_move` | `INI_SYSTEM` | `0` | spike (removed when the binding lands): enables the move experiment |
| `numpower.spike_predicate_reps` | `INI_SYSTEM` | `0` | spike (removed when the binding lands): predicate repetitions for the cost run (0: not evaluated; negative: gate forced open) |
| `numpower.spike_warn` | `INI_SYSTEM` | `0` | spike (removed when the binding lands): emits the producer warnings of the multi-line case |

Later phases add `numpower.elide`, `numpower.fuse`, `numpower.threads`, `numpower.memory_limit` and others, each specified where its feature is.

**Module information (MINFO).** A table with: version (`1.0.0-dev`), ISA tier used, tier requested, source of the request (`env`, `ini` or `auto`), compiled tiers, the `_femalloc` symbol found (or "not found"), whether the out-of-memory flag is readable, `ND_DEBUG`, `ZEND_DEBUG` and ZTS. A warning row appears when bit 16 of `opcache.optimization_level` is set (see [do_operation](#do-operation)).

<a id="leak-checks"></a>
## Leak checks

**Live-object counter.** The module keeps a per-thread count of live NumPower array objects in every build: `create_object` increments it, `free_obj` decrements it, and an object freed while the engine is no longer active (`EG(active)` is false) is also counted as swept. `NumPower\Debug\liveObjects(): int` returns the count and exists in every build, release included, so the leak epilogue works on release PHP and on Windows. Fault-injection controls (such as `NumPower\Debug\failAllocAt()`) exist only in debug builds of the extension.

**Swept objects are not leaks by themselves.** A swept object is one that was still referenced when the engine ran its final sweep of the object store, so the engine freed it after the script had finished. The usual holders are globals (also inside arrays), static variables, static properties, constants and reference cycles; a refcount bug that leaks an object produces the same picture. The count of swept objects therefore cannot tell these cases apart, and the debug-build shutdown message (`were still alive at shutdown`, see [lifecycle](#lifecycle)) is informational only. The leak evidence is the live-object epilogue of the phpt tests (below), which runs while the engine is still active and requires 0, and the check at the start of the next request (the RINIT row of [lifecycle](#lifecycle)).

**The phpt epilogue.** Every phpt under `tests/phpt` (checked by `tools/ci/check_phpt.php`):

- carries the file header inside `--DESCRIPTION--`;
- runs its body inside a function or closure, so every array is dead before the epilogue;
- ends its `--FILE--` with these two statements (before an optional `?>`):

  ```php
  gc_collect_cycles();
  var_dump(\NumPower\Debug\liveObjects());
  ```

- has an `--EXPECT--` or `--EXPECTF--` that ends with `int(0)`;
- repeats hot statements at least 200 times, so the tracing JIT compiles them;
- never sets `report_memleaks=0`, never uses `--XLEAK--` and never lowers `error_reporting`;
- does not end in an uncaught fatal error.

**Debug PHP runs.** PHP built with `ZEND_DEBUG=1` reports request-memory leaks; run-tests merges stderr, so any `memory leaks detected` line fails the test. That report cannot see leaks after a fatal error, `malloc` leaks, or objects that the engine's final sweep frees (a swept object is not a leak by itself, but a leaked one is among them), which is why the epilogue exists. The extension is built with `--enable-numpower-debug`. Debug PHP 8.4–8.6, NTS and ZTS, is built from source (`tools/ci/build-php.sh`, `tools/ci/build-php-windows.ps1`).

**ASan PHP runs.**

- Linux: PHP built with php-src CI's sanitizer flags (`--enable-debug --enable-address-sanitizer --enable-undefined-sanitizer`, `-DZEND_TRACK_ARENA_ALLOC`, and `-fno-sanitize=function` when PHP is built with Clang); the extension is built with the same flags.
- Linux sanitizer builds of PHP made with Clang put PHP's own JIT sources (`ext/opcache/jit/`) on a UBSan ignore list. Only UBSan is dropped, and only for those files; ASan still covers them, and the extension keeps full UBSan. PHP 8.3 history: the list was added because the 8.3 JIT makes a member access through a null `zend_op` pointer, which UBSan reports, and the JIT probe of the load check aborted on it; the supported releases pass with or without it, and it stays as one rule for every branch (`docs/spec/build.md#ci-matrix`).
- Windows: PHP built with `--enable-sanitizer --enable-debug-pack` (php-src rejects `--enable-debug` together with sanitizers), release CRT. This works for PHP 8.5 and later only: the 8.4 build system applies sanitizer flags only with the clang toolset, so an ASan PHP 8.4 is built on Linux instead. Its engine runs with `ZEND_DEBUG=1` while its devel pack configures extensions with `ZEND_DEBUG=0`, so the extension is built with `--enable-numpower-asan --enable-numpower-zend-debug`, and the ASan runtime directory is on `PATH`. Its suite runs twice: once without `--asan` (the memory manager's own leak report) and once with it. Windows debug-leak and ASan jobs are separate.
- **What a Windows ASan run cannot see.** With `--asan`, run-tests uses the tracked allocator (`USE_ZEND_ALLOC=0`, `USE_TRACKED_ALLOC=1`), and Windows has no LeakSanitizer, so a deliberately leaked request-memory block that a debug PHP reports passes unnoticed in a Windows ASan run with `--asan`. On Windows, evidence of request-memory leaks therefore comes from the debug PHP rows; ASan rows find address errors, and the live-object epilogue covers NumPower's objects in every row. An extension built with `--enable-numpower-asan --enable-numpower-zend-debug` alone has `ND_DEBUG=0` and the release layout, so the paths that exist only in `ND_DEBUG` builds (the RINIT and POST_ZEND_DEACTIVATE reports, the debug layout) do not run under ASan.
- run-tests with `--asan`, `ZEND_DONT_UNLOAD_MODULES=1` (stack traces keep the extension's symbols) and `--repeat 2` (the second request catches state that survives the first). `--asan` uses the tracked allocator, so `memory_limit` stays enforced; out-of-memory tests never use a bare `USE_ZEND_ALLOC=0`.
- Variants: opcache off; opcache with `opcache.protect_memory=1`; JIT tracing with all hot counters at 1 (`opcache.jit_hot_loop`, `jit_hot_func`, `jit_hot_return`, `jit_hot_side_exit`); JIT function.

**Other runtime checks.** `-DZEND_RC_DEBUG=1` on PHP and the extension; `ZEND_MM_DEBUG=poison_alloc=0xa5,poison_free=0x5a,padding=16` on release PHP 8.5 and later (not with `--asan`); Valgrind through `run-tests -m` with `VALGRIND_OPTS='--leak-check=full --errors-for-leak-kinds=definite,indirect --track-origins=yes'` on a release PHP.

**Pass criteria for a suite run** (`tools/ci/run-phpt.sh`, `tools/ci/run-phpt-windows.ps1`): the JIT assertion passed first; run-tests exits 0; no `memory leaks detected` or `LEAKED` line; no borked test; at least one test ran; every epilogue printed `int(0)`; no sanitizer report.

**P1 memory gate.** Compound assignment (variable, untyped, typed and static property, object dimension, array dimension, `ArrayAccess` element), `$s += $nd` and `$nd % $ref` are leak-free under debug and ASan PHP with the JIT off and in tracing mode.

<a id="fiber-observer"></a>
## Fiber observer

**What the spike registers** (spike (removed when the binding lands); the requirement it proves is permanent). At MINIT, the only time the engine accepts observers, the spike registers:

- `zend_observer_fiber_switch_register(spike_fiber_switch)`, handler type `void (*)(zend_fiber_context *from, zend_fiber_context *to)`;
- `zend_observer_fiber_destroy_register(spike_fiber_destroy)`, handler type `void (*)(zend_fiber_context *destroying)`.

Both registration functions are declared in `zend_observer.h` on every supported PHP version, with unchanged handler types.

**What it records.** The handlers only increment per-thread counters: `fiber_switches`, `fiber_switches_to_main` (when `to == EG(main_fiber_context)`) and `fiber_destroys`. They never allocate, throw, call user code, or touch the contexts beyond that comparison. `NumPower\Spike\counters()` reports the three counters. The fiber-observer phpt checks, on every supported version and JIT mode:

1. A fiber that starts, suspends, resumes, suspends, resumes and returns: exactly 6 switches, 3 of them into the main context, and 1 destroy.
2. A fiber that starts, suspends and is then unset while suspended (the engine resumes it once to unwind it): 1 destroy, and twice as many switches as switches into the main context.
3. Inside a fiber, an NDArray `+`, and an expression that suspends inside an operand (`$a + Fiber::suspend($x)`): the result is correct after resuming, and nothing leaks.

A measured value that differs from these expectations is reported per version and JIT mode, not absorbed into the test.

**Measured** (open check S18): both observers register at MINIT and fire on 8.4, 8.5 and 8.6, NTS and ZTS, with the JIT off, tracing and function, with the same counts everywhere, written as [switches, switches into the main context, destroys]: case 1 gives [6, 3, 1]; case 2 gives [4, 2, 1]; a fiber that is never started gives [0, 0, 0]; a fiber that throws gives [4, 2, 1]; an NDArray `+` inside a fiber gives [4, 2, 1]; a suspension inside an operand that is resumed three times gives [8, 4, 1]; and a fiber destroyed while suspended inside an operand gives one destroy and leaves no live object. The tests are `tests/phpt/spike/113-fiber-observer.phpt` (cases 1 and 2) and `113-fiber-observer-ops.phpt` (case 3).

**Why later phases need it.** Some per-request state must follow `Fiber::suspend()` and resume instead of leaking from one fiber into another:

- the autograd engine's gradient-recording mode: a context flag, reset at RINIT, changed only by a scoped call that restores it on exit, and saved and restored on every fiber switch;
- the autograd engine's marker for a backward pass in progress, which is per fiber, so a hook that suspends while another fiber runs its own backward pass behaves correctly;
- the scope of opt-in lazy evaluation, which is keyed to the current fiber.

A module-global flag cannot hold such state: it survives fiber suspensions (and bailouts). The switch observer is the hook that saves and restores per-fiber state; the destroy observer lets a fiber abandoned while suspended release what it holds. Coroutine runtimes that do not switch through Zend fibers (Swoole and OpenSwoole, as far as is known) bypass the observer, so per-coroutine state is not supported there unless a later phase finds a reliable way to detect their switches. If the observer were missing or silent on a supported version, that state would need another mechanism (open check S18 in `docs/spec/build.md#open-checks`).

<a id="version-gates"></a>
## Version gates

Since the PHP releases of October 2026 (on the supported branches 8.4.27, 8.5.12 and 8.6.0; php-src commit `3584a98bda0f`, CVE-2026-109618 and CVE-2026-109619), exceeding `memory_limit` no longer unwinds with `longjmp`: crossing the soft limit queues a delayed unwind, a non-fallible allocation past the hard limit exits the process, and an operating-system mapping failure exits or aborts it. Those releases add the fallible allocator `_femalloc` (returns NULL instead) and the flag `ZEND_HAS_OOM()`. NumPower runs its own allocation gate before every allocation and uses the fallible allocator where the running PHP has it, so it can throw a catchable exception instead of killing a worker process.

**Supported patch releases.**

| Branch | Supported | Reason for the floor |
|---|---|---|
| 8.3 and older | none | not supported: the function JIT of every 8.3 release corrupts memory (use-after-free, double free) when an exception is thrown during a property `++`/`--`, and no 8.3 release fixes it |
| 8.4 | 8.4.28 and later | the JIT of earlier 8.4 patches mishandles an exception thrown during a property `++`/`--` |
| 8.5 | 8.5.13 and later | the same defect in earlier 8.5 patches |
| 8.6 | 8.6.0 and later | not affected |

The function JIT of the excluded 8.4 and 8.5 patches calls its helper for `++`/`--` of a property without storing `EX(opline)`, and once NumPower's handler throws the required `\TypeError` there, the engine leaks the operand or crashes (see the known engine limits of [do_operation](#do-operation)). 8.4.26 and 8.4.27 (leak) and 8.5.11 and 8.5.12 (crash) were verified affected; 8.4.28, 8.5.13 and 8.6.0 are clean. Because a module built against one patch's headers loads into another patch of the same branch, the floor is checked at run time: MINIT reads the running version with `php_version_id()` (never the compile-time `PHP_VERSION_ID`). It first refuses every PHP before 8.4 with "NumPower requires PHP 8.4.28 or later, but PHP 8.3.37 is running: PHP 8.3 is not supported" (the module API number already keeps an 8.4-built module out of 8.3; this is defence in depth). Then, on 8.4 below 8.4.28 or 8.5 below 8.5.13, it reports a startup error that names the running version, the minimum for its branch and the reason ("NumPower requires PHP 8.4.28 or later on the 8.4 branch, but PHP 8.4.27 is running: its JIT mishandles errors thrown during property increments"), and returns FAILURE. The check runs first in MINIT, before any registration or allocation. The error level is `E_ERROR`, not `E_CORE_ERROR`: PHP exits at once on `E_CORE_ERROR` during startup, so the module could not return FAILURE and the engine's own "Unable to start numpower module" line would not appear. As for any module whose MINIT fails, PHP then stops starting (CLI, FPM and other SAPIs exit), so an unsupported patch release cannot run with NumPower enabled; loaded through `dl()`, the error ends the script. The `php` constraint of `composer.json` is `~8.4.28 || ~8.5.13 || >=8.6 <8.7`. Test `006-version-floor` shows the check ran on supported engines; the nightly job `version-floor-refusal` loads the module into 8.4.27 and 8.5.12 and requires the refusal, and loads a module built for 8.4 into the official PHP 8.3.37, where the engine stops it before MINIT runs (on Windows the loader rejects it first, because it imports engine functions that 8.3 does not export; otherwise the module API check would), so that check requires the module to be absent, not a message of the module.

`src/php/nd_php.h` (`#error`), `config.m4` (`php-config --vernum`) and `config.w32` (`PHP_VERSION` and `PHP_MINOR_VERSION`) stop earlier, at build time:

- `nd_php.h` includes `php_version.h` before any other PHP header and, when `PHP_VERSION_ID` is below 80400, stops with `#error "NumPower needs the headers of PHP 8.4 or later; PHP 8.3 and older are not supported"`.
- `config.m4` reads the version id with `php-config --vernum` (an in-tree build, which has no php-config, takes `PHP_VERSION_ID` from PHP's own configure script) and, below 80400, stops with "numpower needs PHP 8.4.28 or later, but this build is configured for PHP 8.3.37: PHP 8.3 and older are not supported" (the version is the `php-config --version` text). A version id it cannot read stops it as well.
- `config.w32` checks the devel pack's `PHP_VERSION` and `PHP_MINOR_VERSION` and stops below 8.4 with the same message, the version built from `PHP_VERSION`, `PHP_MINOR_VERSION` and `PHP_RELEASE_VERSION`.
- None of them checks the patch floors of 8.4 and 8.5: a build against an older patch release of those branches succeeds and is refused when the module starts.

`ZEND_MODULE_API_NO` does not change between patches: a module built against patched headers may load into an older patch, and the reverse. Both features below are therefore decided at run time:

- **`_femalloc` lookup** (MINIT; the result is a process-lifetime function pointer plus the symbol name that matched):
  - Linux and macOS: `dlsym(RTLD_DEFAULT, "_femalloc")`.
  - Windows: `GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)(void *)&_emalloc, &mod)` to find the PHP core module, then `GetProcAddress` with, in this order, `"_femalloc"`, `"_femalloc@@8"` and `"_femalloc@@40"`. `ZEND_FASTCALL` is `__vectorcall` on MSVC x64, which decorates exported names with the parameter bytes: 8 for the single `size_t` of a release build, 40 for the five 8-byte parameters of a `ZEND_DEBUG` build (size plus file, line, original file and original line).
  - The pointer type is `void *(ZEND_FASTCALL *)(size_t ZEND_FILE_LINE_DC ZEND_FILE_LINE_ORIG_DC)`.
  - When the symbol is not found, `_emalloc` is used behind NumPower's own gate. Every supported release exports `_femalloc`, so this fallback is unreachable on the supported matrix; the lookup still runs at run time.
  - Measured (open check S11): `_femalloc@@8` in every Windows release build, `_femalloc@@40` in Windows debug and ASan builds (their engine has `ZEND_DEBUG=1`), the undecorated name never; `_femalloc` through `dlsym` on Linux.
- **`ZEND_HAS_OOM()`** is read only when it is defined at compile time **and** `php_version_id()` is at least the branch's first patched release: 80427 for 8.4, 80512 for 8.5, 80600 for 8.6. The result is stored once as `oom_flag_readable`. Reading the flag on an older patch would read past the end of the executor globals, which those releases extended. Every supported release has the change, so on the supported matrix `oom_flag_readable` is true and `femalloc` is found.
- Release binaries are built against the oldest supported patch headers of each branch (8.4.28, 8.5.13, 8.6.0): a Windows DLL built against newer patch headers can import functions an older patch does not export (for example `smart_str_ferealloc`, present from 8.4.27 and 8.5.12), and the Windows loader then rejects it before MINIT runs. The module must also compile against pre-fix 8.4 and 8.5 headers (the `ZEND_HAS_OOM()` path is then compiled out). A module built against pre-fix headers and loaded into a patched PHP finds `_femalloc` but leaves the flag unreadable.

**Evidence in P1.** `NumPower\Spike\engineInfo()` reports `femalloc` (the matched name or null) and `oom_flag_readable`. The load phpt `004-femalloc` expects a non-null `femalloc` and `oom_flag_readable === true` on every supported release. The spike allocator (spike (removed when the binding lands)) uses the found `_femalloc` and falls back to `emalloc`, and its phpt checks that heap arrays allocate through it. The symbol names found per platform and build are open check S11 in `docs/spec/build.md#open-checks`.

<a id="spike-api"></a>
## Spike API

Everything in this section marked spike is spike (removed when the binding lands): the real binding deletes it. Spike code lives only in `src/php/spike/`, `tests/phpt/spike/`, `tests/spike/`, the `NumPower\Spike` namespace and the `numpower.spike_*` INI entries; engine internals are allowed there during P1 only, and nothing permanent depends on spike files (`src/php/module.c` calls only the hooks declared in `src/php/spike/spike.h`). The `add_f64` slot of the kernel table is spike too (`docs/spec/build.md#isa-tiers`).

**The P1 stub.** `stubs/numpower.stub.php` is exactly the following, preceded by its file header comment (`Spec: docs/spec/binding.md#spike-api`). If `gen_stub.php` rejects any part of it, the stub is not changed silently: the problem is reported and this section is amended first.

```php
<?php
/**
 * @generate-class-entries
 * @generate-legacy-arginfo 80400
 */

namespace NumPower {
    /**
     * Spike form of the array type: a one-dimensional float64 array
     * (spike, removed when the binding lands).
     *
     * @property-read int $size
     * @property-read list<int> $shape
     * @strict-properties
     */
    final class NDArray implements \ArrayAccess, \IteratorAggregate, \Countable, \Stringable
    {
        /** @param list<int|float> $data */
        public function __construct(array $data) {}

        /** @return list<float> */
        public function toArray(): array {}

        public function count(): int {}

        public function offsetExists(mixed $offset): bool {}

        public function offsetGet(mixed $offset): mixed {}

        public function offsetSet(mixed $offset, mixed $value): void {}

        public function offsetUnset(mixed $offset): void {}

        public function getIterator(): \Iterator {}

        public function __toString(): string {}

        /** @return array{data: list<float>} */
        public function __serialize(): array {}

        /** @param array<string, mixed> $data */
        public function __unserialize(array $data): void {}

        /** @param array<string, mixed> $properties */
        public static function __set_state(array $properties): NDArray {}
    }

    /** Operators an ArithmeticOperand can receive. */
    enum Operator: string
    {
        case Add = '+';
        case Subtract = '-';
        case Multiply = '*';
        case Divide = '/';
        case Modulo = '%';
        case Power = '**';
        case ShiftLeft = '<<';
        case ShiftRight = '>>';
        case BitwiseAnd = '&';
        case BitwiseOr = '|';
        case BitwiseXor = '^';
        case BitwiseNot = '~';
    }

    /**
     * User type that takes part in NumPower operator expressions.
     *
     * PHP's optimiser and JIT describe an overloaded operator by a short list of result types, so operate() may
     * return only those, and NumPower checks every result before it uses it:
     * - for + - * / ** an object, false, an int or a float, but never an int when the other operand is a PHP float;
     * - for % << >> & | ^ an object, false or an int;
     * - for ~ an object or an int;
     * - for ++ and -- (all twelve forms) an object only.
     * The object that operate() returns must be new (nothing else may hold it): return a clone, never $this, a
     * property or $other.
     * Any other result makes the operator throw a \TypeError that names the operator and the type returned.
     */
    abstract class ArithmeticOperand
    {
        abstract public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false;
    }
}

namespace NumPower\Debug {
    /** Number of NumPower array objects alive in this thread. */
    function liveObjects(): int {}
}

namespace NumPower\Spike {
    /** @return array<string, mixed> */
    function engineInfo(): array {}

    function probeReset(): void {}

    /** @return list<array<string, mixed>> */
    function probeLog(): array {}

    /** @return array<string, bool> */
    function userHandlers(): array {}

    /** @return array<string, int> */
    function counters(): array {}
}
```

**Permanent or spike.**

| Item | Status |
|---|---|
| `NumPower\NDArray` in this form: the constructor from `list<int\|float>`, float element reads, the one-dimensional float64 behaviour of [handler contract](#handler-contract) | spike (removed when the binding lands); the class name, `final`, the interfaces and the handler contracts are permanent |
| `NumPower\Operator`, `NumPower\ArithmeticOperand` | permanent |
| `NumPower\Debug\liveObjects()` | permanent, in every build |
| `NumPower\Spike\*`, the `numpower.spike_*` INI entries | spike (removed when the binding lands) |

**`NumPower\Spike\engineInfo()`** returns: `php_version_id` (int, the running engine's `php_version_id()`), `zts` (bool), `zend_debug` (bool), `nd_debug` (bool), `sapi` (string), `isa` (string, the tier used; `none` if no tier could be filled), `isa_requested` (string), `isa_source` (string: `env`, `ini` or `auto`), `isa_capped` (bool: capped by the CPU, or lowered because the tier is not compiled in), `isa_compiled` (list of tier names), `femalloc` (the matched symbol name, or null), `oom_flag_readable` (bool), `object_size` (`sizeof(php_ndarray)`), `object_alloc_size` (the allocation size).

**`NumPower\Spike\counters()`** returns a fresh array, in this order: `alloc_live_blocks`, `alloc_live_bytes`, `alloc_total` and `alloc_fallible` (the spike allocator; `alloc_fallible` counts the allocations `_femalloc` served, so a test can prove the fallible path), `fiber_switches`, `fiber_switches_to_main`, `fiber_destroys` ([fiber observer](#fiber-observer)), `shells_created`, `shells_moved` ([elision predicate](#elision-predicate); stored in the per-thread spike state), `probe_dropped` and `predicate_evals` ([fusion probe](#fusion-probe)). The spike counters are reset at RINIT.

**`NumPower\Spike\probeReset()` / `probeLog()`** clear and return the probe ring ([fusion probe](#fusion-probe)). **`NumPower\Spike\userHandlers()`** returns, for each of `ADD SUB MUL DIV MOD POW SL SR BW_AND BW_OR BW_XOR BW_NOT ASSIGN_OP ASSIGN_DIM_OP ASSIGN_OBJ_OP ASSIGN_STATIC_PROP_OP`, whether a user opcode handler is installed.

**Spike allocator.** `spike_alloc(nbytes)` uses the `_femalloc` found at MINIT when present (it returns NULL on failure) and `emalloc` otherwise; memory is freed with `efree`. Sizes use checked multiplication (more than `(SIZE_MAX / 2) / sizeof(double)` elements is an error), and a failed allocation throws `\Error("spike: allocation failed")`. It counts live blocks, live bytes and total allocations in the per-thread spike state, which GINIT allocates and GSHUTDOWN frees with `malloc`/`free`.

<a id="analyser-extensions"></a>
## Analyser extensions

PHP static analysers cannot know that `$a + $b` on NumPower objects is valid and produces an NDArray. NumPower ships a PHPStan extension and a Psalm plugin so that code using its operators analyses cleanly. Both are written only from the public PHPStan "Developing extensions" and Psalm "Plugins" documentation; nothing is taken from the GMP or BcMath operator support bundled with those tools, or from phpstorm-stubs.

**PHPStan extension** (`tools/phpstan`; composer package `numpower/phpstan-extension`, type `phpstan-extension`, MIT, `phpstan/phpstan` pinned to 2.4.0):

- `extra.phpstan.includes` lists `extension.neon`, which registers an operator type-specifying extension (service tag `phpstan.broker.operatorTypeSpecifyingExtension`) and lists the NumPower stub under both `scanFiles` and `stubFiles`. Both are needed: a stub file only overrides what PHPStan already knows about a class, so with `stubFiles` alone every NumPower class is unknown when the numpower extension is not loaded into the analysing PHP; `scanFiles` makes the classes known. Relative entries resolve against the directory of the `.neon` file that lists them.
- `isOperatorSupported()` is true for `+ - * / % ** << >> & | ^` when one side is `NumPower\NDArray` and the other is NDArray, int or float.
- `specifyType()` returns `NumPower\NDArray`.
- When an operand is an `ArithmeticOperand`, the result type is the return type of that class's `operate()` (its PHPDoc or native type; `object|int|float|false` for the base declaration); when both operands are ArithmeticOperands the left one decides, as in the engine.

**Psalm plugin** (`tools/psalm`; composer package `numpower/psalm-plugin`, type `psalm-plugin`, `vimeo/psalm` pinned to 6.21.5):

- The plugin entry point registers the NumPower stub and one handler that implements both the after-expression-analysis and the before-add-issue interfaces.
- For arithmetic and bitwise binary operations where either operand's type contains `NumPower\NDArray`, the after-expression hook sets the expression type to `NDArray`. Psalm raises its invalid-operand issue while it analyses the binary operation, before that hook runs, so the before-add-issue hook is what suppresses it: it drops an `InvalidOperand` or `PossiblyInvalidOperand` issue only when the issue blames `NumPower\NDArray` and nothing else (`NDArray + string` still reports). The match is on the issue text, so a change of Psalm's wording can affect it.
- Psalm 6.21.5 declares PHP up to 8.5: `composer install` refuses PHP 8.6 (it runs on 8.6, but unsupported), so Psalm runs on PHP 8.4 and 8.5. A vendor directory resolved by a newer PHP may not run on an older one (newer transitive dependencies), so each PHP resolves its own. The Psalm command line needs `vendor/autoload.php` in the working directory, or `--root=tools/psalm`.

**Limits of the P1 skeletons.** Psalm does not call the after-expression hook for a binary operation that is the operand of another binary operation, so nested forms such as `($a + $b) * 2` still report there (PHPStan handles them); `sample.php` therefore has no nested operator expression. Unary operators on an NDArray (`-$a`, `+$a`, `~$a`) are rejected by both analysers, whose operator APIs are binary-only. The stub declares `getIterator(): \Iterator` without element types, so `sample.php` annotates its `foreach` variables. The extensions find the stub through the repository layout; how the stub ships with the composer packages is decided by the real binding.

**Gate** (`tests/tools/`):

- `sample.php` uses every operator with NDArray, int and float on both sides, compound assignments, `count()`, `foreach`, `$a[0]`, `(string) $a`, `->toArray()` and `NumPower\Debug\liveObjects()`. It contains no NDArray `==` comparison: casts and comparisons of single-element arrays work at run time but are not part of the analysable API.
- PHPStan at level max with the extension (`phpstan.neon`) and Psalm at error level 1 with the plugin and the stub (`psalm.xml`) report zero errors.
- The same runs without the extension or plugin report errors on the operators, which proves the extensions are active (PHPStan: 76 `binaryOp.invalid` among 93 errors; Psalm: 105 `InvalidOperand` among 113 issues).
- CI runs PHPStan on Linux with PHP 8.4 and 8.6, and Psalm with PHP 8.4 and 8.5; locally both pass on PHP 8.4, 8.5 and 8.6.

The real binding completes both extensions. Truthiness casts throw at run time (see `cast_object` in [handler contract](#handler-contract)), which keeps analysers that assume objects are always truthy correct. Later the PHPStan extension also points users of compound assignment on a readonly property to the in-place idiom `$obj->ro['...'] op= $x`, and `sample.php` gains an example class implementing the autograd custom-operation interface.
