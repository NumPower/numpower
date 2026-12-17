# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#static-analysis
# References: CMake documentation (add_library OBJECT, target_compile_options); Clang Static
#             Analyzer, GCC -fanalyzer and MSVC /analyze documentation
#
# Analysis targets. The root CMakeLists.txt adds this directory only when ND_ANALYSIS is on.
#
#   nd_core_all   OBJECT library over nd_core_all.c, the amalgamation of src/core/*.c and of every
#                 kernel translation unit. It is built with the core warning set, so it carries the
#                 analyser switches of ND_EXTRA_C_FLAGS (-fanalyzer, /analyze, ...) and the
#                 ND_ANALYSIS=1 definition of the root file. It is never linked.
#
# The kernel translation units of the higher x86-64 tiers refuse to compile without the flags of
# their tier. The amalgamation includes a tier only when the compiler runs with those flags, so
# the target takes the flags of the highest tier the compiler accepts: v4 includes v3, v2 and
# the baseline. The code is analysed, never run, so a machine without AVX-512 is no obstacle.
# (nd_core_all.c explains the include rules.)

set(_nd_all_isa_flags "")
if(ND_TARGET_ARCH STREQUAL "x86_64")
  foreach(_nd_all_tier V4 V3 V2)
    if(NOT _nd_all_isa_flags AND ND_ISA_FLAGS_X86_64_${_nd_all_tier})
      set(_nd_all_isa_flags ${ND_ISA_FLAGS_X86_64_${_nd_all_tier}})
    endif()
  endforeach()
endif()

add_library(nd_core_all OBJECT nd_core_all.c)
nd_core_warnings(nd_core_all)
if(_nd_all_isa_flags)
  target_compile_options(nd_core_all PRIVATE ${_nd_all_isa_flags})
endif()
