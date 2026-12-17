# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#sanitizer-presets
# References: Clang and GCC sanitizer documentation (AddressSanitizer, UndefinedBehaviorSanitizer,
#             MemorySanitizer, -fsanitize= groups); MSVC AddressSanitizer documentation and the
#             /RTC1, /MDd and /INCREMENTAL options; Valgrind manual (memcheck options);
#             CMake documentation (test properties ENVIRONMENT and ENVIRONMENT_MODIFICATION)
#
# Sanitizer and memory-checker setup, driven by ND_SANITIZER:
#
#   none  asan-ubsan  strict-sizes  msan  macos-asan  msvc-asan  msvc-debug-crt  clangcl-ubsan
#   valgrind
#
# Functions:
#   nd_sanitizers(<target>)           compile flags for every target, link flags for programs
#   nd_sanitizers_strict(<target>)    strict-sizes only: the extra integer checks, for ndcore
#   nd_add_test(<name> <program-target> [LABELS <label>...] [ARGS <arg>...])
#                                     register a ctest test with the environment, the PATH entry
#                                     for the runtime library and the wrapper command (Valgrind,
#                                     or leaks on Apple clang) that the sanitizer kind needs
#
# Variables for the root file: ND_VALGRIND is forced to ON for the valgrind kind, and
# ND_MSVC_DEBUG_CRT is 1 for msvc-debug-crt (the test main reads it).
#
# clang-cl links through the linker directly (CMake does not call the driver), so the runtime
# libraries of the LLVM in use are put on the link line here, and their DLL directory on the
# test PATH. msvc-asan leaves /fsanitize-address-use-after-return off unless the cache option
# ND_MSVC_ASAN_UAR is ON (see the comment at that kind).
#
# Needs NdProbes.cmake (compiler family variables).

include_guard(GLOBAL)

set(ND_SANITIZER_KINDS none asan-ubsan strict-sizes msan macos-asan msvc-asan msvc-debug-crt
    clangcl-ubsan valgrind)

if(NOT ND_SANITIZER IN_LIST ND_SANITIZER_KINDS)
  string(REPLACE ";" ", " _nd_kinds "${ND_SANITIZER_KINDS}")
  message(FATAL_ERROR "NumPower: ND_SANITIZER='${ND_SANITIZER}' is not one of: ${_nd_kinds}")
endif()

set(ND_MSVC_DEBUG_CRT 0)
set(_ND_SAN_COMPILE_FLAGS "")
set(_ND_SAN_LINK_FLAGS "")
set(_ND_SAN_LINK_LIBS "")
set(_ND_SAN_STRICT_FLAGS "")
set(_ND_SAN_TEST_ENV "")
set(_ND_SAN_TEST_PATH_DIRS "")
set(_ND_SAN_TEST_WRAPPER "")

# Fail early when the kind does not fit the compiler. <families> is a list of the names behind
# the ND_IS_<name> variables (GCC, CLANG, CLANGCL, MSVC); one of them has to be ON.
function(_nd_san_require families what)
  foreach(family IN LISTS families)
    if(ND_IS_${family})
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "NumPower: ND_SANITIZER=${ND_SANITIZER} needs ${what} (this build uses ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION})")
endfunction()

# The directory with the sanitizer runtime libraries of the LLVM that clang-cl belongs to.
function(_nd_san_clang_rt_dir out)
  execute_process(COMMAND "${CMAKE_C_COMPILER}" --print-resource-dir
      OUTPUT_VARIABLE resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0 OR NOT resource_dir)
    message(FATAL_ERROR "NumPower: cannot ask ${CMAKE_C_COMPILER} for its resource directory")
  endif()
  file(TO_CMAKE_PATH "${resource_dir}" resource_dir)
  set(${out} "${resource_dir}/lib/windows" PARENT_SCOPE)
endfunction()

# Does this clang-cl or clang accept the whole group on the compile and the link line?
function(_nd_san_probe_group out flags)
  set(CMAKE_REQUIRED_FLAGS "${flags}")
  set(CMAKE_REQUIRED_QUIET ON)
  string(MAKE_C_IDENTIFIER "ND_PROBE_SAN_${flags}" probe_var)
  check_c_source_compiles("int main(void) { return 0; }" ${probe_var})
  set(${out} "${${probe_var}}" PARENT_SCOPE)
endfunction()

if(ND_SANITIZER STREQUAL "asan-ubsan" OR ND_SANITIZER STREQUAL "strict-sizes")
  _nd_san_require("GCC;CLANG;CLANGCL" "GCC, Clang or clang-cl")
  if(ND_SANITIZER STREQUAL "strict-sizes")
    _nd_san_require("CLANG" "Clang")
  endif()

  if(ND_IS_GCC)
    set(_nd_groups "address,undefined,float-cast-overflow")
  elseif(ND_IS_CLANG)
    # The function-type check is part of the clang list when this clang accepts it.
    _nd_san_probe_group(_nd_have_function "-fsanitize=address,undefined,function")
    if(_nd_have_function)
      set(_nd_groups "address,undefined,function")
    else()
      set(_nd_groups "address,undefined")
    endif()
  else()
    set(_nd_groups "address,undefined")
  endif()

  set(_nd_flags "-fsanitize=${_nd_groups}" "-fno-sanitize-recover=all")
  if(NOT ND_IS_CLANGCL)
    list(APPEND _nd_flags "-fno-omit-frame-pointer")
    set(_ND_SAN_LINK_FLAGS "-fsanitize=${_nd_groups}")
  endif()
  nd_spell_flags(_ND_SAN_COMPILE_FLAGS ${_nd_flags})
  if(ND_IS_CLANGCL)
    # CMake links through the linker directly, so the runtime of the LLVM in use goes on the link
    # line by hand: the dynamic AddressSanitizer runtime (it carries the UBSan handlers too) and
    # its thunk. The DLL has to be on PATH when the tests run.
    _nd_san_clang_rt_dir(ND_CLANG_RT_DIR)
    set(_ND_SAN_LINK_FLAGS
        "/wholearchive:${ND_CLANG_RT_DIR}/clang_rt.asan_dynamic_runtime_thunk-x86_64.lib"
        "/include:__asan_seh_interceptor")
    set(_ND_SAN_LINK_LIBS "${ND_CLANG_RT_DIR}/clang_rt.asan_dynamic-x86_64.lib")
    set(_ND_SAN_TEST_PATH_DIRS "${ND_CLANG_RT_DIR}")
  endif()

  if(ND_SANITIZER STREQUAL "strict-sizes")
    set(_ND_SAN_STRICT_FLAGS "-fsanitize=implicit-conversion,unsigned-integer-overflow,local-bounds")
  endif()

  set(_ND_SAN_TEST_ENV
      "ASAN_OPTIONS=detect_leaks=1:detect_stack_use_after_return=1:allocator_may_return_null=1:abort_on_error=1"
      "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
  if(ND_IS_CLANGCL)
    # No leak detection on Windows, and abort_on_error is meaningless there.
    set(_ND_SAN_TEST_ENV
        "ASAN_OPTIONS=detect_stack_use_after_return=1:allocator_may_return_null=1"
        "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
  endif()

elseif(ND_SANITIZER STREQUAL "msan")
  _nd_san_require("CLANG" "Clang")
  set(_ND_SAN_COMPILE_FLAGS -fsanitize=memory -fsanitize-memory-track-origins -fno-omit-frame-pointer)
  set(_ND_SAN_LINK_FLAGS -fsanitize=memory)

elseif(ND_SANITIZER STREQUAL "macos-asan")
  _nd_san_require("CLANG" "Apple clang or Homebrew LLVM clang")
  set(_ND_SAN_COMPILE_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
  set(_ND_SAN_LINK_FLAGS -fsanitize=address,undefined)
  set(_ND_SAN_TEST_ENV
      "ASAN_OPTIONS=detect_stack_use_after_return=1:allocator_may_return_null=1:abort_on_error=1"
      "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
  if(ND_IS_APPLECLANG)
    # Apple clang has no LeakSanitizer: the leaks tool checks the process at exit instead.
    set(_ND_SAN_TEST_WRAPPER leaks --atExit --)
  else()
    # LLVM from Homebrew (ND_MACOS_LLVM in the preset) has it.
    set(_ND_SAN_TEST_ENV
        "ASAN_OPTIONS=detect_leaks=1:detect_stack_use_after_return=1:allocator_may_return_null=1:abort_on_error=1"
        "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
  endif()

elseif(ND_SANITIZER STREQUAL "msvc-asan")
  _nd_san_require("MSVC" "cl")
  set(_ND_SAN_COMPILE_FLAGS /fsanitize=address /Zi)
  set(_ND_SAN_TEST_ENV "ASAN_OPTIONS=allocator_may_return_null=1")
  # /fsanitize-address-use-after-return (14.37 and newer) is off unless asked for. With cl 14.41
  # and 14.50 it makes the instrumented code of a local array that is initialised from a string
  # literal (const char name[] = "...") pass the wrong address to __asan_memcpy, which ASan then
  # reports as a stack-buffer-underflow; utest.h registers every test that way, so no test can
  # start. Set ND_MSVC_ASAN_UAR=ON on a toolset where that is fixed.
  set(ND_MSVC_ASAN_UAR OFF CACHE BOOL "msvc-asan: also compile with /fsanitize-address-use-after-return")
  if(ND_MSVC_ASAN_UAR)
    check_c_compiler_flag("/fsanitize-address-use-after-return" ND_PROBE_MSVC_ASAN_UAR)
    if(ND_PROBE_MSVC_ASAN_UAR)
      list(APPEND _ND_SAN_COMPILE_FLAGS /fsanitize-address-use-after-return)
      set(_ND_SAN_TEST_ENV "ASAN_OPTIONS=detect_stack_use_after_return=1:allocator_may_return_null=1")
    endif()
  endif()
  set(_ND_SAN_LINK_FLAGS /INCREMENTAL:NO /DEBUG)
  # The ASan runtime DLL sits next to cl.exe.
  get_filename_component(_nd_cl_dir "${CMAKE_C_COMPILER}" DIRECTORY)
  file(GLOB _nd_asan_dll "${_nd_cl_dir}/clang_rt.asan_dynamic-*.dll")
  if(_nd_asan_dll)
    set(_ND_SAN_TEST_PATH_DIRS "${_nd_cl_dir}")
  else()
    message(WARNING "NumPower: the MSVC AddressSanitizer runtime DLL was not found next to ${CMAKE_C_COMPILER}; tests will not start unless it is on PATH")
  endif()

elseif(ND_SANITIZER STREQUAL "msvc-debug-crt")
  _nd_san_require("MSVC" "cl")
  set(ND_MSVC_DEBUG_CRT 1)
  # /MDd through the runtime-library property; /RTC1 only where the configuration allows it
  # (it cannot be combined with optimisation, so the preset uses Debug).
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDebugDLL")
  set(_ND_SAN_COMPILE_FLAGS "$<$<CONFIG:Debug>:/RTC1>")

elseif(ND_SANITIZER STREQUAL "clangcl-ubsan")
  _nd_san_require("CLANGCL" "clang-cl")
  nd_spell_flags(_ND_SAN_COMPILE_FLAGS -fsanitize=undefined,implicit-conversion -fno-sanitize-recover=all)
  # CMake links through the linker directly, so the runtime library of the LLVM in use goes on
  # the link line by hand.
  _nd_san_clang_rt_dir(ND_CLANG_RT_DIR)
  set(_nd_ubsan_lib "${ND_CLANG_RT_DIR}/clang_rt.ubsan_standalone-x86_64.lib")
  if(NOT EXISTS "${_nd_ubsan_lib}")
    message(FATAL_ERROR "NumPower: UBSan runtime library not found: ${_nd_ubsan_lib}")
  endif()
  set(_ND_SAN_LINK_LIBS "${_nd_ubsan_lib}")
  set(_ND_SAN_TEST_PATH_DIRS "${ND_CLANG_RT_DIR}")
  set(_ND_SAN_TEST_ENV "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")

elseif(ND_SANITIZER STREQUAL "valgrind")
  _nd_san_require("GCC;CLANG" "GCC or Clang")
  set(ND_VALGRIND ON)
  find_program(ND_VALGRIND_EXE valgrind)
  if(NOT ND_VALGRIND_EXE)
    message(FATAL_ERROR "NumPower: ND_SANITIZER=valgrind needs the valgrind program on PATH")
  endif()
  # Each test runs under memcheck directly (ctest's own memcheck mode would nest Valgrind).
  set(_ND_SAN_TEST_WRAPPER "${ND_VALGRIND_EXE}" --leak-check=full --error-exitcode=1)
  # Valgrind does not support AVX-512 or SVE: the dispatch is pinned to a tier it can run.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_ND_SAN_TEST_ENV "NUMPOWER_ISA=aarch64")
  else()
    set(_ND_SAN_TEST_ENV "NUMPOWER_ISA=x86-64-v3")
  endif()
endif()

# ---------------------------------------------------------------------------------------------
# nd_sanitizers(<target>)
# ---------------------------------------------------------------------------------------------
function(nd_sanitizers target)
  if(_ND_SAN_COMPILE_FLAGS)
    target_compile_options(${target} PRIVATE ${_ND_SAN_COMPILE_FLAGS})
  endif()
  get_target_property(target_type ${target} TYPE)
  if(target_type MATCHES "^(EXECUTABLE|SHARED_LIBRARY|MODULE_LIBRARY)$")
    if(_ND_SAN_LINK_FLAGS)
      target_link_options(${target} PRIVATE ${_ND_SAN_LINK_FLAGS})
    endif()
    if(_ND_SAN_LINK_LIBS)
      target_link_libraries(${target} PRIVATE ${_ND_SAN_LINK_LIBS})
    endif()
  endif()
endfunction()

# ---------------------------------------------------------------------------------------------
# nd_sanitizers_strict(<target>)   strict-sizes only; ndcore, never the kernel libraries.
# ---------------------------------------------------------------------------------------------
function(nd_sanitizers_strict target)
  if(_ND_SAN_STRICT_FLAGS)
    target_compile_options(${target} PRIVATE ${_ND_SAN_STRICT_FLAGS})
  endif()
endfunction()

# ---------------------------------------------------------------------------------------------
# nd_add_test(<name> <program-target> [LABELS <label>...] [ARGS <arg>...])
# ---------------------------------------------------------------------------------------------
function(nd_add_test name program)
  cmake_parse_arguments(ARG "" "" "LABELS;ARGS" ${ARGN})
  add_test(NAME ${name} COMMAND ${_ND_SAN_TEST_WRAPPER} $<TARGET_FILE:${program}> ${ARG_ARGS})
  if(ARG_LABELS)
    set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}")
  endif()
  if(_ND_SAN_TEST_ENV)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT ${_ND_SAN_TEST_ENV})
  endif()
  foreach(dir IN LISTS _ND_SAN_TEST_PATH_DIRS)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${dir}")
  endforeach()
endfunction()
