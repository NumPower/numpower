# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#build-options
# References: CMake documentation (add_test, WILL_FAIL, RESOURCE_LOCK, OBJECT libraries)
#
# C unit tests (utest.h) and the negative compile tests. Sources are listed by hand: a later
# phase adds its test files to NUMPOWER_TEST_SOURCES in the same change that adds the code.
#
# ctest labels: "unit" (nd_tests) and "negative" (one test per negative translation unit).
#
# A negative test is an OBJECT library, left out of the default build, that must not compile.
# Its ctest test builds that target and passes when the build fails (WILL_FAIL). The tests share
# one lock because they all drive the same build directory.

set(NUMPOWER_TEST_SOURCES
  nd_test_main.c
  test_dispatch.c
  test_headers.c
  test_platform.c)

add_executable(nd_tests ${NUMPOWER_TEST_SOURCES})
target_link_libraries(nd_tests PRIVATE ndcore)
# TEST: the same warning and floating-point flags as the core, but not the analyser switches of
# ND_EXTRA_C_FLAGS, which are meant for library code (the test sources play allocator tricks).
nd_core_warnings(nd_tests TEST)
nd_hardening(nd_tests)
nd_sanitizers(nd_tests)
nd_add_test(nd_tests nd_tests LABELS unit)
# The dispatch tests again on their own, so that "ctest -R dispatch -V" shows which ISA tiers
# were checked and which were skipped (utest has no way to leave a suite out of the full run).
nd_add_test(dispatch nd_tests LABELS unit ARGS --filter=dispatch.*)

# ---------------------------------------------------------------------------------------------
# Negative compile tests.
#   nd_add_negative(<name> <source> [NO_FP] [FLAGS <flag>...] [UNDEFINE <macro>...])
# FLAGS are the offending flags; UNDEFINE removes a command-line macro the source sets itself;
# NO_FP leaves out the floating-point flags (the fast-math tests add their own).
# ---------------------------------------------------------------------------------------------
function(nd_add_negative name source)
  cmake_parse_arguments(ARG "NO_FP" "" "FLAGS;UNDEFINE" ${ARGN})

  add_library(${name} OBJECT EXCLUDE_FROM_ALL ${source})
  if(ARG_NO_FP)
    nd_core_warnings(${name} NO_FP TEST)
  else()
    nd_core_warnings(${name} TEST)
  endif()
  if(ARG_FLAGS)
    target_compile_options(${name} PRIVATE ${ARG_FLAGS})
  endif()
  foreach(macro IN LISTS ARG_UNDEFINE)
    if(ND_IS_CL_CLI)
      target_compile_options(${name} PRIVATE "/U${macro}")
    else()
      target_compile_options(${name} PRIVATE "-U${macro}")
    endif()
  endforeach()

  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${name} --config $<CONFIG>)
  set_tests_properties(${name} PROPERTIES
    WILL_FAIL TRUE
    LABELS negative
    RESOURCE_LOCK nd_build_directory)
endfunction()

# nd_fp.h refuses fast-math in every spelling.
if(ND_IS_GNU_CLI)
  nd_add_negative(neg_fastmath negative/neg_fastmath.c NO_FP FLAGS -ffast-math)
elseif(ND_IS_CLANGCL)
  nd_add_negative(neg_fastmath negative/neg_fastmath.c NO_FP FLAGS /fp:fast)
elseif(ND_IS_MSVC)
  nd_add_negative(neg_fastmath negative/neg_fastmath.c NO_FP FLAGS /fp:fast)
  # /fp:contract does not exist before cl 19.3x (the v142 toolset ignores it with warning D9002),
  # and a test built on an ignored flag would compile and fail for the wrong reason.
  check_c_compiler_flag("/fp:contract" ND_PROBE_CL_FP_CONTRACT)
  if(ND_PROBE_CL_FP_CONTRACT)
    nd_add_negative(neg_fastmath_contract negative/neg_fastmath.c NO_FP FLAGS /fp:contract)
  endif()
endif()

# nd_common.h bans the raw allocator names.
nd_add_negative(neg_raw_alloc negative/neg_raw_alloc.c)

# A feature macro other than 0 or 1 is an error. The source defines ND_DEBUG itself, so the
# command-line definition is removed for this one.
nd_add_negative(neg_macro_value negative/neg_macro_value.c UNDEFINE ND_DEBUG)

# nd_annot.h may only be included through nd_common.h.
nd_add_negative(neg_annot_direct negative/neg_annot_direct.c)
