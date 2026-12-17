# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#build-options
# References: CMake documentation (project, add_library, add_test, presets); GCC, Clang, MSVC and
#             clang-cl command-line documentation
#
# CMake build of the Zend-free core: the static library ndcore, the C unit tests (nd_tests), the
# negative compile tests, the fuzz and analysis targets, and the analysis-only nd_php_check
# object library over the PHP binding. The PHP extension itself is built by config.m4 and
# config.w32 with the same sources and flag sets.
#
# Use the presets (CMakePresets.json):
#   cmake --preset <name> && cmake --build --preset <name> && ctest --preset <name>
# The binary directory is out/<preset>.
#
# Options (all off or "none" by default; the defaults are the shipped configuration):
#   ND_DEV             -Werror (/WX) on NumPower translation units
#   ND_DEBUG           ND_DEBUG=1: assertions, debug canary, owner-thread token
#   ND_HARDENING       ND_HARDENED=1 and the flags of cmake/NdHardening.cmake
#   ND_ANALYSIS        ND_ANALYSIS=1 and the tools/analysis subdirectory (when it exists)
#   ND_SANITIZER       none, asan-ubsan, strict-sizes, msan, macos-asan, msvc-asan,
#                      msvc-debug-crt, clangcl-ubsan or valgrind (cmake/NdSanitizers.cmake)
#   ND_VALGRIND        ND_VALGRIND=1: Valgrind client requests (forced on by the valgrind kind)
#   ND_FUZZ_ENGINE     none, libfuzzer or oss-fuzz
#   ND_PHP_INCLUDE_DIRS  semicolon list of PHP header directories; when set, the object library
#                      nd_php_check compiles src/php against them (analysis only, never linked)
#   ND_PHP_TS, ND_PHP_ZEND_DEBUG  Windows only, for nd_php_check: ZTS=1 and ZEND_DEBUG=0|1
#
# Settings that are not options:
#   ND_EXTRA_C_FLAGS   CMake list appended to every NumPower translation unit (presets use it
#                      for analyser switches; it never reaches the compiler probes)
#   ND_EXPECT_COMPILER compiler family a preset needs: any, gcc, clang, appleclang, msvc or
#                      clangcl. Configure stops when the compiler found is another one. The
#                      gcc and clang presets leave the choice to the CC environment variable.
#
# Environment variables read by presets (no machine paths live in CMakePresets.json):
#   ND_LLVM_BIN        directory with clang-cl.exe (the clangcl-* presets put it first on PATH)
#   ND_MACOS_LLVM      root of a Homebrew LLVM (the macos-asan preset puts its bin first on PATH)

cmake_minimum_required(VERSION 3.25)

project(numpower C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------------------------
# Options.
# ---------------------------------------------------------------------------------------------

option(ND_DEV "Warnings become errors on NumPower translation units" OFF)
option(ND_DEBUG "Debug build of the core: assertions, canary, owner-thread token" OFF)
option(ND_HARDENING "Compiler hardening flags (ND_HARDENED=1)" OFF)
option(ND_ANALYSIS "Analysis build (ND_ANALYSIS=1)" OFF)
option(ND_VALGRIND "Valgrind client requests (ND_VALGRIND=1)" OFF)
option(ND_PHP_TS "nd_php_check on Windows: thread-safe PHP headers (ZTS=1)" OFF)

set(ND_SANITIZER "none" CACHE STRING "Sanitizer or checker kind")
set_property(CACHE ND_SANITIZER PROPERTY STRINGS none asan-ubsan strict-sizes msan macos-asan
    msvc-asan msvc-debug-crt clangcl-ubsan valgrind)

set(ND_FUZZ_ENGINE "none" CACHE STRING "Fuzz engine: none, libfuzzer or oss-fuzz")
set_property(CACHE ND_FUZZ_ENGINE PROPERTY STRINGS none libfuzzer oss-fuzz)

set(ND_PHP_INCLUDE_DIRS "" CACHE STRING "PHP header directories (semicolon list) for nd_php_check")
set(ND_PHP_ZEND_DEBUG "0" CACHE STRING "nd_php_check on Windows: ZEND_DEBUG value (0 or 1)")
set(ND_EXTRA_C_FLAGS "" CACHE STRING "Extra flags (list) for every NumPower translation unit")
set(ND_EXPECT_COMPILER "any" CACHE STRING "Compiler family a preset expects")

if(NOT ND_FUZZ_ENGINE MATCHES "^(none|libfuzzer|oss-fuzz)$")
  message(FATAL_ERROR "NumPower: ND_FUZZ_ENGINE must be none, libfuzzer or oss-fuzz (got '${ND_FUZZ_ENGINE}')")
endif()
if(NOT ND_PHP_ZEND_DEBUG MATCHES "^[01]$")
  message(FATAL_ERROR "NumPower: ND_PHP_ZEND_DEBUG must be 0 or 1 (got '${ND_PHP_ZEND_DEBUG}')")
endif()

# ---------------------------------------------------------------------------------------------
# Compiler checks, probes and flag sets.
# ---------------------------------------------------------------------------------------------

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(NdProbes)

# A preset can insist on a compiler family; the gcc and clang presets read CC.
if(NOT ND_EXPECT_COMPILER STREQUAL "any")
  set(_nd_found "unknown")
  if(ND_IS_MSVC)
    set(_nd_found "msvc")
  elseif(ND_IS_CLANGCL)
    set(_nd_found "clangcl")
  elseif(ND_IS_APPLECLANG)
    set(_nd_found "appleclang")
  elseif(ND_IS_CLANG)
    set(_nd_found "clang")
  elseif(ND_IS_GCC)
    set(_nd_found "gcc")
  endif()
  set(_nd_ok OFF)
  if(_nd_found STREQUAL ND_EXPECT_COMPILER)
    set(_nd_ok ON)
  elseif(ND_EXPECT_COMPILER STREQUAL "clang" AND _nd_found STREQUAL "appleclang")
    set(_nd_ok ON)
  endif()
  if(NOT _nd_ok)
    message(FATAL_ERROR "NumPower: this preset needs ${ND_EXPECT_COMPILER}, but the C compiler is ${_nd_found} (${CMAKE_C_COMPILER}). Set the CC environment variable (or ND_LLVM_BIN for clang-cl) and configure into an empty binary directory.")
  endif()
endif()

include(NdSanitizers)
include(NdWarnings)
include(NdHardening)
include(NdIsa)

nd_probe_malloc_dealloc()
message(STATUS "ND_HAVE_ATTR_MALLOC_DEALLOC = ${ND_HAVE_ATTR_MALLOC_DEALLOC}")

# ---------------------------------------------------------------------------------------------
# Build macros: every translation unit gets each of them as 0 or 1 (docs/spec/build.md).
# The ND_HAVE_ISA_* values come from the tier flag probes of cmake/NdIsa.cmake.
# ---------------------------------------------------------------------------------------------

foreach(_nd_macro DEBUG ANALYSIS HARDENING VALGRIND)
  if(ND_${_nd_macro})
    set(_ND_VALUE_${_nd_macro} 1)
  else()
    set(_ND_VALUE_${_nd_macro} 0)
  endif()
endforeach()

add_compile_definitions(
  ND_DEBUG=${_ND_VALUE_DEBUG}
  ND_ANALYSIS=${_ND_VALUE_ANALYSIS}
  ND_HARDENED=${_ND_VALUE_HARDENING}
  ND_VALGRIND=${_ND_VALUE_VALGRIND}
  ND_HAVE_ISA_X86_64_V2=${ND_HAVE_ISA_X86_64_V2}
  ND_HAVE_ISA_X86_64_V3=${ND_HAVE_ISA_X86_64_V3}
  ND_HAVE_ISA_X86_64_V4=${ND_HAVE_ISA_X86_64_V4}
  ND_HAVE_ISA_AARCH64=${ND_HAVE_ISA_AARCH64}
  ND_HAVE_ATTR_MALLOC_DEALLOC=${ND_HAVE_ATTR_MALLOC_DEALLOC}
  ND_MSVC_DEBUG_CRT=${ND_MSVC_DEBUG_CRT})

# ---------------------------------------------------------------------------------------------
# The core library. Sources are listed by hand; nothing is globbed.
# ---------------------------------------------------------------------------------------------

add_library(ndcore STATIC
  src/core/nd_platform.c
  src/core/dispatch.c)
# One object library per ISA tier (src/kernels/*), with the flags of its tier; their objects are
# part of ndcore. Only kernel translation units carry ISA flags.
nd_isa_add_kernels(ndcore)
if(NOT WIN32)
  find_package(Threads REQUIRED)
  target_link_libraries(ndcore PUBLIC Threads::Threads)
endif()
nd_core_warnings(ndcore)
nd_hardening(ndcore)
nd_sanitizers(ndcore)
nd_sanitizers_strict(ndcore)

# ---------------------------------------------------------------------------------------------
# Tests, fuzz targets and analysis targets.
# ---------------------------------------------------------------------------------------------

enable_testing()

add_subdirectory(tests/c)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/CMakeLists.txt")
  add_subdirectory(tests/fuzz)
endif()

if(ND_ANALYSIS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/analysis/CMakeLists.txt")
  add_subdirectory(tools/analysis)
endif()

# ---------------------------------------------------------------------------------------------
# nd_php_check: the binding compiled against the PHP headers, for warnings, clang-tidy and
# /analyze without phpize. Never linked. The one glob in the build: the target exists for
# analysis only, so a missed source costs nothing but a stale check.
# ---------------------------------------------------------------------------------------------

if(ND_PHP_INCLUDE_DIRS)
  file(GLOB_RECURSE ND_PHP_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/php/*.c")
  if(ND_PHP_SOURCES)
    add_library(nd_php_check OBJECT ${ND_PHP_SOURCES})
    target_include_directories(nd_php_check SYSTEM PRIVATE ${ND_PHP_INCLUDE_DIRS})
    target_compile_definitions(nd_php_check PRIVATE
      ZEND_ENABLE_STATIC_TSRMLS_CACHE=1 COMPILE_DL_NUMPOWER ZEND_COMPILE_DL_EXT=1)
    if(ND_IS_CL_CLI)
      # The official devel packs define none of these; phpize passes them on the command line.
      target_compile_definitions(nd_php_check PRIVATE
        ZEND_WIN32=1 PHP_WIN32=1 WIN32 _WINDOWS WINDOWS=1 _MBCS _USE_MATH_DEFINES
        ENABLE_INTSAFE_SIGNED_FUNCTIONS ZEND_DEBUG=${ND_PHP_ZEND_DEBUG})
      if(ND_PHP_TS)
        target_compile_definitions(nd_php_check PRIVATE ZTS=1)
      endif()
      if(ND_PHP_ZEND_DEBUG STREQUAL "0")
        # A release PHP is built with NDEBUG (docs/spec/build.md#warnings).
        target_compile_definitions(nd_php_check PRIVATE NDEBUG)
      endif()
    endif()
    nd_binding_warnings(nd_php_check)
    nd_hardening(nd_php_check BINDING)
    nd_sanitizers(nd_php_check)
  else()
    message(WARNING "NumPower: ND_PHP_INCLUDE_DIRS is set, but src/php has no C sources yet; nd_php_check was not created")
  endif()
endif()
