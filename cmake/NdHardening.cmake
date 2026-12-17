# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#hardening
# References: GCC and Clang option documentation (-D_FORTIFY_SOURCE, -fstack-protector-strong,
#             -fstack-clash-protection, -fcf-protection, -mbranch-protection,
#             -ftrivial-auto-var-init, -fstrict-flex-arrays, -fvisibility); GNU ld documentation
#             (-z relro, -z now, -z noexecstack)
#
# Compiler hardening, a build option that is off by default (ND_HARDENING=ON, which also makes
# ND_HARDENED=1 in the sources).
#
#   nd_hardening(<target> [BINDING])
#
# Every flag is probed and added only when the compiler accepts it. BINDING leaves out
# -fstrict-flex-arrays=3, which the Zend headers (one-element trailing arrays) would trip over.
# Link flags apply to executables, shared libraries and modules only, and only on ELF targets.
# On Windows nothing is added here: /sdl is part of the core warning set, and everything else
# comes from the PHP build.
#
# -fwrapv and -fno-strict-aliasing are never used (they would hide the bugs that checked
# arithmetic and the undefined-behaviour sanitizer exist to find).
#
# Needs NdProbes.cmake and NdWarnings.cmake (for ND_USE_VAR_INIT_PATTERN).

include_guard(GLOBAL)

set(ND_HARDEN_COMPILE_FLAGS "")
set(ND_HARDEN_CORE_ONLY_FLAGS "")
set(ND_HARDEN_LINK_FLAGS "")

if(ND_HARDENING AND ND_IS_GNU_CLI)
  nd_probe_flags(ND_HARDEN_COMPILE_FLAGS
      "-fstack-protector-strong" "-fstack-clash-protection"
      "-fno-delete-null-pointer-checks" "-fvisibility=hidden" "-fno-common")

  # Control-flow protection: the flag differs per architecture.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    nd_probe_flags(_nd_cf "-fcf-protection=full")
    list(APPEND ND_HARDEN_COMPILE_FLAGS ${_nd_cf})
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    nd_probe_flags(_nd_cf "-mbranch-protection=standard")
    list(APPEND ND_HARDEN_COMPILE_FLAGS ${_nd_cf})
  endif()

  # Zero fill of automatic variables, unless the pattern fill of debug and dev builds applies
  # (it wins) or a tool that looks for uninitialised reads is on (MSan, Valgrind).
  if(NOT ND_USE_VAR_INIT_PATTERN AND ND_VAR_INIT_ALLOWED)
    nd_probe_flags(_nd_zero "-ftrivial-auto-var-init=zero")
    list(APPEND ND_HARDEN_COMPILE_FLAGS ${_nd_zero})
  endif()

  nd_probe_flags(ND_HARDEN_CORE_ONLY_FLAGS "-fstrict-flex-arrays=3")

  # Fortification needs optimisation; it is switched per configuration below.
  nd_probe_flags(_nd_fortify "-D_FORTIFY_SOURCE=3")
  set(ND_HARDEN_FORTIFY "${_nd_fortify}")

  if(CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF")
    nd_probe_link_flag(_nd_relro "-Wl,-z,relro,-z,now,-z,noexecstack")
    if(_nd_relro)
      set(ND_HARDEN_LINK_FLAGS "-Wl,-z,relro,-z,now,-z,noexecstack")
    endif()
  endif()
else()
  set(ND_HARDEN_FORTIFY "")
endif()

function(nd_hardening target)
  cmake_parse_arguments(ARG "BINDING" "" "" ${ARGN})
  if(NOT ND_HARDENING OR NOT ND_IS_GNU_CLI)
    return()
  endif()

  target_compile_options(${target} PRIVATE ${ND_HARDEN_COMPILE_FLAGS})
  if(NOT ARG_BINDING)
    target_compile_options(${target} PRIVATE ${ND_HARDEN_CORE_ONLY_FLAGS})
  endif()

  # _FORTIFY_SOURCE only works (and only without a warning) when optimising.
  if(ND_HARDEN_FORTIFY)
    target_compile_options(${target} PRIVATE
        "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-U_FORTIFY_SOURCE>"
        "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:${ND_HARDEN_FORTIFY}>")
  endif()

  get_target_property(target_type ${target} TYPE)
  if(ND_HARDEN_LINK_FLAGS AND target_type MATCHES "^(EXECUTABLE|SHARED_LIBRARY|MODULE_LIBRARY)$")
    target_link_options(${target} PRIVATE ${ND_HARDEN_LINK_FLAGS})
  endif()
endfunction()
