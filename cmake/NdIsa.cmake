# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#isa-tiers
# References: CMake documentation (add_library OBJECT, target_sources with $<TARGET_OBJECTS:>,
#             CMAKE_SYSTEM_PROCESSOR, CMAKE_C_COMPILER_ARCHITECTURE_ID); GCC, Clang, MSVC and
#             clang-cl option documentation (-march, /arch:); System V x86-64 psABI
#
# ISA tiers of the kernel translation units: one OBJECT library per tier, each with the flags of
# its tier, added to the core library. Nothing else gets an ISA flag.
#
#   include(NdIsa)       probes the tier flags and sets, as plain variables (0 or 1):
#                        ND_HAVE_ISA_X86_64_V2, ND_HAVE_ISA_X86_64_V3, ND_HAVE_ISA_X86_64_V4,
#                        ND_HAVE_ISA_AARCH64
#   nd_isa_add_kernels(<core-target>)
#                        creates one OBJECT library per compiled tier (nd_kern_x86_64,
#                        nd_kern_x86_64_v2, ..., nd_kern_aarch64) and adds their objects to the
#                        static library <core-target>
#
# The root file includes this module before it defines the ND_HAVE_ISA_* compile definitions.
#
# Tier flags (docs/spec/build.md#isa-tiers):
#   tier       GCC / Clang                      cl             clang-cl
#   x86-64     -march=x86-64 -mtune=generic     none           none
#   x86-64-v2  -march=x86-64-v2                 /arch:SSE4.2   /clang:-march=x86-64-v2
#   x86-64-v3  -march=x86-64-v3                 /arch:AVX2     /clang:-march=x86-64-v3
#   x86-64-v4  -march=x86-64-v4                 /arch:AVX512   /clang:-march=x86-64-v4
#   aarch64    none (the target default)        none           none
#
# A tier whose flag the compiler rejects is not built and its ND_HAVE_ISA_* stays 0 (cl 14.29
# has no /arch:SSE4.2, for example). The baseline of the target architecture is always built. The
# baseline gets explicit -march=x86-64 -mtune=generic on the GNU command line because a
# distribution compiler may default to a higher level.
#
# Needs NdProbes.cmake (compiler family variables and nd_probe_flags), NdWarnings.cmake,
# NdHardening.cmake and NdSanitizers.cmake.

include_guard(GLOBAL)

# ---------------------------------------------------------------------------------------------
# Target architecture: x86_64 or aarch64.
# ---------------------------------------------------------------------------------------------
set(_nd_arch_name "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_C_COMPILER_ARCHITECTURE_ID)
  # cl and clang-cl know their target (x64, ARM64, ARM64EC, X86); the host processor may differ.
  set(_nd_arch_name "${CMAKE_C_COMPILER_ARCHITECTURE_ID}")
elseif(APPLE AND CMAKE_OSX_ARCHITECTURES)
  list(LENGTH CMAKE_OSX_ARCHITECTURES _nd_osx_count)
  if(_nd_osx_count EQUAL 1)
    set(_nd_arch_name "${CMAKE_OSX_ARCHITECTURES}")
  endif()
endif()
string(TOLOWER "${_nd_arch_name}" _nd_arch_name)

if(_nd_arch_name MATCHES "^(x86_64|amd64|x64)$")
  set(ND_TARGET_ARCH "x86_64")
elseif(_nd_arch_name MATCHES "^(aarch64|arm64|arm64ec)$")
  set(ND_TARGET_ARCH "aarch64")
else()
  message(FATAL_ERROR "NumPower: no kernel tier for the target processor '${_nd_arch_name}' (x86_64 and aarch64 are supported)")
endif()

set(ND_HAVE_ISA_X86_64_V2 0)
set(ND_HAVE_ISA_X86_64_V3 0)
set(ND_HAVE_ISA_X86_64_V4 0)
set(ND_HAVE_ISA_AARCH64 0)

# Flags of each tier; the *_FLAGS variables hold the spelled, accepted flags.
set(ND_ISA_FLAGS_X86_64 "")
set(ND_ISA_FLAGS_X86_64_V2 "")
set(ND_ISA_FLAGS_X86_64_V3 "")
set(ND_ISA_FLAGS_X86_64_V4 "")

if(ND_TARGET_ARCH STREQUAL "x86_64")
  if(ND_IS_MSVC)
    # cl: the default code generation is the x86-64 baseline, so the baseline needs no flag.
    nd_probe_flags(ND_ISA_FLAGS_X86_64_V2 "/arch:SSE4.2")
    nd_probe_flags(ND_ISA_FLAGS_X86_64_V3 "/arch:AVX2")
    nd_probe_flags(ND_ISA_FLAGS_X86_64_V4 "/arch:AVX512")
  else()
    # GCC, Clang and clang-cl (nd_probe_flags spells the option as /clang:<option> for clang-cl).
    if(NOT ND_IS_CLANGCL)
      nd_probe_flags(ND_ISA_FLAGS_X86_64 "-march=x86-64" "-mtune=generic")
    endif()
    nd_probe_flags(ND_ISA_FLAGS_X86_64_V2 "-march=x86-64-v2")
    nd_probe_flags(ND_ISA_FLAGS_X86_64_V3 "-march=x86-64-v3")
    nd_probe_flags(ND_ISA_FLAGS_X86_64_V4 "-march=x86-64-v4")
  endif()
  if(ND_ISA_FLAGS_X86_64_V2)
    set(ND_HAVE_ISA_X86_64_V2 1)
  endif()
  if(ND_ISA_FLAGS_X86_64_V3)
    set(ND_HAVE_ISA_X86_64_V3 1)
  endif()
  if(ND_ISA_FLAGS_X86_64_V4)
    set(ND_HAVE_ISA_X86_64_V4 1)
  endif()
  message(STATUS "ND ISA tiers: x86-64 v2=${ND_HAVE_ISA_X86_64_V2} v3=${ND_HAVE_ISA_X86_64_V3} v4=${ND_HAVE_ISA_X86_64_V4}")
else()
  set(ND_HAVE_ISA_AARCH64 1)
  message(STATUS "ND ISA tiers: aarch64")
endif()

# ---------------------------------------------------------------------------------------------
# Internal: one OBJECT library for one tier.
#   _nd_isa_kernel_library(<name> <source relative to the repository> [<flag>...])
# ---------------------------------------------------------------------------------------------
function(_nd_isa_kernel_library name source)
  get_filename_component(source_path "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../${source}" ABSOLUTE)
  add_library(${name} OBJECT "${source_path}")
  # The same sets as the core library; only the kernel libraries carry ISA flags.
  nd_core_warnings(${name})
  nd_hardening(${name})
  nd_sanitizers(${name})
  if(ARGN)
    target_compile_options(${name} PRIVATE ${ARGN})
  endif()
endfunction()

# ---------------------------------------------------------------------------------------------
# nd_isa_add_kernels(<core-target>)
# ---------------------------------------------------------------------------------------------
function(nd_isa_add_kernels core_target)
  set(libraries "")

  if(ND_TARGET_ARCH STREQUAL "x86_64")
    _nd_isa_kernel_library(nd_kern_x86_64 src/kernels/x86_64/nd_kern_x86_64.c ${ND_ISA_FLAGS_X86_64})
    list(APPEND libraries nd_kern_x86_64)
    if(ND_HAVE_ISA_X86_64_V2)
      _nd_isa_kernel_library(nd_kern_x86_64_v2 src/kernels/x86_64_v2/nd_kern_x86_64_v2.c ${ND_ISA_FLAGS_X86_64_V2})
      list(APPEND libraries nd_kern_x86_64_v2)
    endif()
    if(ND_HAVE_ISA_X86_64_V3)
      _nd_isa_kernel_library(nd_kern_x86_64_v3 src/kernels/x86_64_v3/nd_kern_x86_64_v3.c ${ND_ISA_FLAGS_X86_64_V3})
      list(APPEND libraries nd_kern_x86_64_v3)
    endif()
    if(ND_HAVE_ISA_X86_64_V4)
      _nd_isa_kernel_library(nd_kern_x86_64_v4 src/kernels/x86_64_v4/nd_kern_x86_64_v4.c ${ND_ISA_FLAGS_X86_64_V4})
      list(APPEND libraries nd_kern_x86_64_v4)
    endif()
  else()
    _nd_isa_kernel_library(nd_kern_aarch64 src/kernels/aarch64/nd_kern_aarch64.c)
    list(APPEND libraries nd_kern_aarch64)
  endif()

  foreach(library IN LISTS libraries)
    target_sources(${core_target} PRIVATE $<TARGET_OBJECTS:${library}>)
  endforeach()
endfunction()
