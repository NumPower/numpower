# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#warnings
# References: GCC, Clang, MSVC and clang-cl warning and floating-point option documentation;
#             CMake documentation (target_compile_options, SYSTEM include directories)
#
# Warning sets, floating-point flags and automatic-variable initialisation.
#
#   nd_core_warnings(<target> [NO_FP] [TEST])     core, kernel, test and fuzz translation units
#   nd_binding_warnings(<target> [NO_FP] [TEST])  binding translation units (src/php): the core
#                                                 lists minus -Wpedantic and minus /sdl
#
# NO_FP leaves out the floating-point flags; only the negative fast-math tests use it, because
# they add the forbidden flag themselves. TEST marks test and fuzz-harness code (see below).
#
# The floating-point flags go on every translation unit of every set (never -ffast-math, -Ofast,
# /fp:fast or /fp:contract). -Werror and /WX are added only for ND_DEV=ON. The variable
# ND_EXTRA_C_FLAGS (a CMake list) is appended to every translation unit that is not marked TEST:
# presets use it for analyser switches (-fanalyzer, /analyze), which are meant for the library
# code and would only report the deliberate allocator tricks of the test sources. It never
# reaches the compiler probes.
#
# Needs NdProbes.cmake (compiler family variables and nd_probe_flags).

include_guard(GLOBAL)

# The compiler must honour -ffp-contract=off (GCC, clang) before anything else is decided.
if(ND_IS_GNU_CLI)
  check_c_compiler_flag("-ffp-contract=off" ND_PROBE_FP_CONTRACT_OFF)
  if(NOT ND_PROBE_FP_CONTRACT_OFF)
    message(FATAL_ERROR "NumPower: the C compiler rejects -ffp-contract=off, which the floating-point policy requires")
  endif()
elseif(ND_IS_CLANGCL)
  nd_probe_flags(_nd_fp_contract "-ffp-contract=off")
  if(NOT _nd_fp_contract)
    message(FATAL_ERROR "NumPower: clang-cl rejects /clang:-ffp-contract=off, which the floating-point policy requires")
  endif()
endif()

# Optional flags, probed once. Results are lists of spelled, accepted flags.
if(ND_IS_GNU_CLI OR ND_IS_CLANGCL)
  nd_probe_flags(ND_FLAGS_JUMP_MISSES_INIT "-Werror=jump-misses-init")
  nd_probe_flags(ND_FLAGS_FRAME_LARGER "-Wframe-larger-than=16384")
  if(ND_IS_GCC)
    nd_probe_flags(ND_FLAGS_COMPILER_EXTRA "-Wlogical-op" "-Wduplicated-cond" "-Wnull-dereference")
  else()
    nd_probe_flags(ND_FLAGS_COMPILER_EXTRA "-Wthread-safety" "-Wconditional-uninitialized" "-Wcast-function-type-strict")
  endif()
  nd_probe_flags(ND_FLAGS_VAR_INIT_PATTERN "-ftrivial-auto-var-init=pattern")
endif()

# Automatic variables are never filled when a tool is looking for reads of uninitialised memory:
# the fill would hide exactly what MemorySanitizer says (the spec names it) and Valgrind reports.
set(ND_VAR_INIT_ALLOWED ON)
if(ND_SANITIZER STREQUAL "msan" OR ND_SANITIZER STREQUAL "valgrind")
  set(ND_VAR_INIT_ALLOWED OFF)
endif()

# Whether automatic variables get the pattern fill: debug and dev builds.
set(ND_USE_VAR_INIT_PATTERN OFF)
if((ND_DEBUG OR ND_DEV) AND ND_VAR_INIT_ALLOWED)
  set(ND_USE_VAR_INIT_PATTERN ON)
endif()

# ---------------------------------------------------------------------------------------------
# Internal: floating-point flags.
# ---------------------------------------------------------------------------------------------
function(_nd_fp_flags target)
  if(ND_IS_MSVC)
    target_compile_options(${target} PRIVATE /fp:precise)
  elseif(ND_IS_CLANGCL)
    # clang-cl reports "overriding '-ffp-model=precise' option with '-ffp-contract=off'"
    # (-Woverriding-option) for exactly this pair, and /WX would turn it into an error. The
    # override is the point, so that one diagnostic is switched off. The driver raises it, so it
    # must be given as a plain option: the /clang: spelling reaches only the compiler proper.
    target_compile_options(${target} PRIVATE /fp:precise /clang:-ffp-contract=off
        -Wno-overriding-option)
  else()
    target_compile_options(${target} PRIVATE -ffp-contract=off)
  endif()
endfunction()

# ---------------------------------------------------------------------------------------------
# Internal: the warning list for one kind (CORE or BINDING).
# ---------------------------------------------------------------------------------------------
function(_nd_warning_flags target kind)
  if(ND_IS_MSVC)
    set(flags /W4 /Zc:preprocessor /utf-8
        /we4013 /we4020 /we4047 /we4090 /we4133 /we4533 /we4700 /we4701 /we4703 /we4995)
    if(kind STREQUAL "CORE")
      # /GF keeps string literals in read-only memory also in unoptimised builds; without it cl
      # puts them in a writable section there, and the core must define no writable object.
      list(APPEND flags /sdl /GF)
    endif()
    if(ND_DEV)
      list(APPEND flags /WX)
    endif()
    target_compile_options(${target} PRIVATE ${flags})
    return()
  endif()

  set(gnu_flags
      -Wall -Wextra -Wconversion -Wsign-conversion -Wdouble-promotion -Wshadow -Wundef -Wvla
      -Wcast-qual -Wstrict-prototypes -Wmissing-prototypes -Wformat=2 -Wimplicit-fallthrough
      -Werror=implicit -Werror=incompatible-pointer-types -Werror=int-conversion
      -Werror=return-type)
  if(kind STREQUAL "CORE")
    list(APPEND gnu_flags -Wpedantic)
  endif()

  if(ND_IS_CLANGCL)
    # cl-style flags first, then the clang list through /clang:.
    nd_spell_flags(clang_list ${gnu_flags})
    set(flags /W4 /we4995 ${clang_list} ${ND_FLAGS_JUMP_MISSES_INIT} ${ND_FLAGS_FRAME_LARGER}
        ${ND_FLAGS_COMPILER_EXTRA})
    if(ND_DEV)
      list(APPEND flags /WX)
    endif()
    target_compile_options(${target} PRIVATE ${flags})
    return()
  endif()

  set(flags ${gnu_flags} ${ND_FLAGS_JUMP_MISSES_INIT} ${ND_FLAGS_FRAME_LARGER}
      ${ND_FLAGS_COMPILER_EXTRA})
  if(ND_DEV)
    list(APPEND flags -Werror)
  endif()
  target_compile_options(${target} PRIVATE ${flags})
endfunction()

# ---------------------------------------------------------------------------------------------
# Internal: everything shared by both sets.
# ---------------------------------------------------------------------------------------------
function(_nd_apply_warning_set target kind)
  cmake_parse_arguments(ARG "NO_FP;TEST" "" "" ${ARGN})
  _nd_warning_flags(${target} ${kind})
  if(NOT ARG_NO_FP)
    _nd_fp_flags(${target})
  endif()
  if(ND_USE_VAR_INIT_PATTERN AND ND_FLAGS_VAR_INIT_PATTERN)
    target_compile_options(${target} PRIVATE ${ND_FLAGS_VAR_INIT_PATTERN})
  endif()
  if(ND_EXTRA_C_FLAGS AND NOT ARG_TEST)
    target_compile_options(${target} PRIVATE ${ND_EXTRA_C_FLAGS})
  endif()
endfunction()

function(nd_core_warnings target)
  _nd_apply_warning_set(${target} CORE ${ARGN})
endfunction()

function(nd_binding_warnings target)
  _nd_apply_warning_set(${target} BINDING ${ARGN})
endfunction()
