/* This is a generated file, edit numpower.stub.php instead.
 * Stub hash: 0b6de6f0308bb303b3a0c3a68347b791b1397501 */

#include "zend_enum.h"

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_NumPower_Debug_liveObjects, 0, 0, IS_LONG, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_NumPower_Spike_engineInfo, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_NumPower_Spike_probeReset, 0, 0, IS_VOID, 0)
ZEND_END_ARG_INFO()

#define arginfo_NumPower_Spike_probeLog arginfo_NumPower_Spike_engineInfo

#define arginfo_NumPower_Spike_userHandlers arginfo_NumPower_Spike_engineInfo

#define arginfo_NumPower_Spike_counters arginfo_NumPower_Spike_engineInfo

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_NumPower_NDArray___construct, 0, 0, 1)
	ZEND_ARG_TYPE_INFO(0, data, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_NumPower_NDArray_toArray arginfo_NumPower_Spike_engineInfo

#define arginfo_class_NumPower_NDArray_count arginfo_NumPower_Debug_liveObjects

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_NumPower_NDArray_offsetExists, 0, 1, _IS_BOOL, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_NumPower_NDArray_offsetGet, 0, 1, IS_MIXED, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_NumPower_NDArray_offsetSet, 0, 2, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
	ZEND_ARG_TYPE_INFO(0, value, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_NumPower_NDArray_offsetUnset, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_NumPower_NDArray_getIterator, 0, 0, Iterator, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_NumPower_NDArray___toString, 0, 0, IS_STRING, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_NumPower_NDArray___serialize arginfo_NumPower_Spike_engineInfo

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_NumPower_NDArray___unserialize, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, data, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_NumPower_NDArray___set_state, 0, 1, NumPower\\\116DArray, 0)
	ZEND_ARG_TYPE_INFO(0, properties, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_MASK_EX(arginfo_class_NumPower_ArithmeticOperand_operate, 0, 3, MAY_BE_OBJECT|MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_FALSE)
	ZEND_ARG_OBJ_INFO(0, op, NumPower\\Operator, 0)
	ZEND_ARG_TYPE_INFO(0, other, IS_MIXED, 0)
	ZEND_ARG_TYPE_INFO(0, reflected, _IS_BOOL, 0)
ZEND_END_ARG_INFO()

ZEND_FUNCTION(NumPower_Debug_liveObjects);
ZEND_FUNCTION(NumPower_Spike_engineInfo);
ZEND_FUNCTION(NumPower_Spike_probeReset);
ZEND_FUNCTION(NumPower_Spike_probeLog);
ZEND_FUNCTION(NumPower_Spike_userHandlers);
ZEND_FUNCTION(NumPower_Spike_counters);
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

static const zend_function_entry ext_functions[] = {
	ZEND_RAW_FENTRY(ZEND_NS_NAME("NumPower\\Debug", "liveObjects"), zif_NumPower_Debug_liveObjects, arginfo_NumPower_Debug_liveObjects, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("NumPower\\Spike", "engineInfo"), zif_NumPower_Spike_engineInfo, arginfo_NumPower_Spike_engineInfo, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("NumPower\\Spike", "probeReset"), zif_NumPower_Spike_probeReset, arginfo_NumPower_Spike_probeReset, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("NumPower\\Spike", "probeLog"), zif_NumPower_Spike_probeLog, arginfo_NumPower_Spike_probeLog, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("NumPower\\Spike", "userHandlers"), zif_NumPower_Spike_userHandlers, arginfo_NumPower_Spike_userHandlers, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("NumPower\\Spike", "counters"), zif_NumPower_Spike_counters, arginfo_NumPower_Spike_counters, 0, NULL, NULL)
	ZEND_FE_END
};

static const zend_function_entry class_NumPower_NDArray_methods[] = {
	ZEND_ME(NumPower_NDArray, __construct, arginfo_class_NumPower_NDArray___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, toArray, arginfo_class_NumPower_NDArray_toArray, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, count, arginfo_class_NumPower_NDArray_count, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, offsetExists, arginfo_class_NumPower_NDArray_offsetExists, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, offsetGet, arginfo_class_NumPower_NDArray_offsetGet, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, offsetSet, arginfo_class_NumPower_NDArray_offsetSet, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, offsetUnset, arginfo_class_NumPower_NDArray_offsetUnset, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, getIterator, arginfo_class_NumPower_NDArray_getIterator, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, __toString, arginfo_class_NumPower_NDArray___toString, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, __serialize, arginfo_class_NumPower_NDArray___serialize, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, __unserialize, arginfo_class_NumPower_NDArray___unserialize, ZEND_ACC_PUBLIC)
	ZEND_ME(NumPower_NDArray, __set_state, arginfo_class_NumPower_NDArray___set_state, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_FE_END
};

static const zend_function_entry class_NumPower_ArithmeticOperand_methods[] = {
	ZEND_RAW_FENTRY("operate", NULL, arginfo_class_NumPower_ArithmeticOperand_operate, ZEND_ACC_PUBLIC|ZEND_ACC_ABSTRACT, NULL, NULL)
	ZEND_FE_END
};

static zend_class_entry *register_class_NumPower_NDArray(zend_class_entry *class_entry_ArrayAccess, zend_class_entry *class_entry_IteratorAggregate, zend_class_entry *class_entry_Countable, zend_class_entry *class_entry_Stringable)
{
	zend_class_entry ce, *class_entry;

	INIT_NS_CLASS_ENTRY(ce, "NumPower", "NDArray", class_NumPower_NDArray_methods);
	class_entry = zend_register_internal_class_with_flags(&ce, NULL, ZEND_ACC_FINAL|ZEND_ACC_NO_DYNAMIC_PROPERTIES);
	zend_class_implements(class_entry, 4, class_entry_ArrayAccess, class_entry_IteratorAggregate, class_entry_Countable, class_entry_Stringable);

	return class_entry;
}

static zend_class_entry *register_class_NumPower_Operator(void)
{
	zend_class_entry *class_entry = zend_register_internal_enum("NumPower\\Operator", IS_STRING, NULL);

	zval enum_case_Add_value;
	zend_string *enum_case_Add_value_str = zend_string_init("+", strlen("+"), 1);
	ZVAL_STR(&enum_case_Add_value, enum_case_Add_value_str);
	zend_enum_add_case_cstr(class_entry, "Add", &enum_case_Add_value);

	zval enum_case_Subtract_value;
	zend_string *enum_case_Subtract_value_str = zend_string_init("-", strlen("-"), 1);
	ZVAL_STR(&enum_case_Subtract_value, enum_case_Subtract_value_str);
	zend_enum_add_case_cstr(class_entry, "Subtract", &enum_case_Subtract_value);

	zval enum_case_Multiply_value;
	zend_string *enum_case_Multiply_value_str = zend_string_init("*", strlen("*"), 1);
	ZVAL_STR(&enum_case_Multiply_value, enum_case_Multiply_value_str);
	zend_enum_add_case_cstr(class_entry, "Multiply", &enum_case_Multiply_value);

	zval enum_case_Divide_value;
	zend_string *enum_case_Divide_value_str = zend_string_init("/", strlen("/"), 1);
	ZVAL_STR(&enum_case_Divide_value, enum_case_Divide_value_str);
	zend_enum_add_case_cstr(class_entry, "Divide", &enum_case_Divide_value);

	zval enum_case_Modulo_value;
	zend_string *enum_case_Modulo_value_str = zend_string_init("%", strlen("%"), 1);
	ZVAL_STR(&enum_case_Modulo_value, enum_case_Modulo_value_str);
	zend_enum_add_case_cstr(class_entry, "Modulo", &enum_case_Modulo_value);

	zval enum_case_Power_value;
	zend_string *enum_case_Power_value_str = zend_string_init("**", strlen("**"), 1);
	ZVAL_STR(&enum_case_Power_value, enum_case_Power_value_str);
	zend_enum_add_case_cstr(class_entry, "Power", &enum_case_Power_value);

	zval enum_case_ShiftLeft_value;
	zend_string *enum_case_ShiftLeft_value_str = zend_string_init("<<", strlen("<<"), 1);
	ZVAL_STR(&enum_case_ShiftLeft_value, enum_case_ShiftLeft_value_str);
	zend_enum_add_case_cstr(class_entry, "ShiftLeft", &enum_case_ShiftLeft_value);

	zval enum_case_ShiftRight_value;
	zend_string *enum_case_ShiftRight_value_str = zend_string_init(">>", strlen(">>"), 1);
	ZVAL_STR(&enum_case_ShiftRight_value, enum_case_ShiftRight_value_str);
	zend_enum_add_case_cstr(class_entry, "ShiftRight", &enum_case_ShiftRight_value);

	zval enum_case_BitwiseAnd_value;
	zend_string *enum_case_BitwiseAnd_value_str = zend_string_init("&", strlen("&"), 1);
	ZVAL_STR(&enum_case_BitwiseAnd_value, enum_case_BitwiseAnd_value_str);
	zend_enum_add_case_cstr(class_entry, "BitwiseAnd", &enum_case_BitwiseAnd_value);

	zval enum_case_BitwiseOr_value;
	zend_string *enum_case_BitwiseOr_value_str = zend_string_init("|", strlen("|"), 1);
	ZVAL_STR(&enum_case_BitwiseOr_value, enum_case_BitwiseOr_value_str);
	zend_enum_add_case_cstr(class_entry, "BitwiseOr", &enum_case_BitwiseOr_value);

	zval enum_case_BitwiseXor_value;
	zend_string *enum_case_BitwiseXor_value_str = zend_string_init("^", strlen("^"), 1);
	ZVAL_STR(&enum_case_BitwiseXor_value, enum_case_BitwiseXor_value_str);
	zend_enum_add_case_cstr(class_entry, "BitwiseXor", &enum_case_BitwiseXor_value);

	zval enum_case_BitwiseNot_value;
	zend_string *enum_case_BitwiseNot_value_str = zend_string_init("~", strlen("~"), 1);
	ZVAL_STR(&enum_case_BitwiseNot_value, enum_case_BitwiseNot_value_str);
	zend_enum_add_case_cstr(class_entry, "BitwiseNot", &enum_case_BitwiseNot_value);

	return class_entry;
}

static zend_class_entry *register_class_NumPower_ArithmeticOperand(void)
{
	zend_class_entry ce, *class_entry;

	INIT_NS_CLASS_ENTRY(ce, "NumPower", "ArithmeticOperand", class_NumPower_ArithmeticOperand_methods);
	class_entry = zend_register_internal_class_with_flags(&ce, NULL, ZEND_ACC_ABSTRACT);

	return class_entry;
}
