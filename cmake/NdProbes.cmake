# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#build-options
# References: CMake documentation (CheckCCompilerFlag, CheckCSourceCompiles, CheckLinkerFlag);
#             GCC manual (malloc attribute with a deallocator); Clang attribute reference;
#             Clang thread safety analysis documentation
#
# Compiler identification and configure-time probes shared by the other cmake/Nd*.cmake modules.
#
# Variables set here (all ON/OFF):
#   ND_IS_MSVC       cl
#   ND_IS_CLANGCL    clang-cl, or clang driving the MSVC ABI through the cl command line
#   ND_IS_CLANG      clang with the GNU command line (Linux, macOS, Apple clang)
#   ND_IS_APPLECLANG Apple clang (also ND_IS_CLANG)
#   ND_IS_GCC        GCC
#   ND_IS_GNU_CLI    GCC or clang with the GNU command line
#   ND_IS_CL_CLI     cl or clang-cl (the cl command line)
#
# Every optional compiler flag goes through nd_probe_flags(): it is spelled for the driver
# (clang-cl takes clang options as /clang:<option>), checked once with check_c_compiler_flag, and
# only the accepted ones come back. The probe results live in the cache as ND_PROBE_<flag>.
#
# ND_HAVE_ATTR_MALLOC_DEALLOC (0 or 1) comes from a -Werror compile probe of the two-argument
# malloc attribute: GCC 11 and newer accept it; clang 18 rejects it and clang 23 ignores it with
# -Wignored-attributes (an error under -Werror); cl does not know the syntax.
#
# ND_HAVE_TSA_C_MEMBERS (0 or 1) comes from a -Werror -Wthread-safety compile and link probe of
# guarded_by on a C struct member (see nd_probe_tsa_c_members below); it is 0 for GCC and cl.

include_guard(GLOBAL)

include(CheckCCompilerFlag)
include(CheckCSourceCompiles)
include(CheckLinkerFlag)

# ---------------------------------------------------------------------------------------------
# Compiler family.
# ---------------------------------------------------------------------------------------------

set(ND_IS_MSVC OFF)
set(ND_IS_CLANGCL OFF)
set(ND_IS_CLANG OFF)
set(ND_IS_APPLECLANG OFF)
set(ND_IS_GCC OFF)

if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  set(ND_IS_MSVC ON)
elseif(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(ND_IS_CLANGCL ON)
elseif(CMAKE_C_COMPILER_ID STREQUAL "AppleClang")
  set(ND_IS_CLANG ON)
  set(ND_IS_APPLECLANG ON)
elseif(CMAKE_C_COMPILER_ID STREQUAL "Clang")
  set(ND_IS_CLANG ON)
elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  set(ND_IS_GCC ON)
else()
  message(FATAL_ERROR "NumPower: unsupported C compiler '${CMAKE_C_COMPILER_ID}' (need GCC, Clang, Apple clang, cl or clang-cl)")
endif()

if(ND_IS_GCC OR ND_IS_CLANG)
  set(ND_IS_GNU_CLI ON)
else()
  set(ND_IS_GNU_CLI OFF)
endif()

if(ND_IS_MSVC OR ND_IS_CLANGCL)
  set(ND_IS_CL_CLI ON)
else()
  set(ND_IS_CL_CLI OFF)
endif()

# ---------------------------------------------------------------------------------------------
# nd_spell_flags(<out> <flag>...)
#   Spell clang-style options for the compiler in use: unchanged for the GNU command line,
#   /clang:<flag> for clang-cl.
# ---------------------------------------------------------------------------------------------
function(nd_spell_flags out)
  set(spelled "")
  foreach(flag IN LISTS ARGN)
    if(ND_IS_CLANGCL)
      list(APPEND spelled "/clang:${flag}")
    else()
      list(APPEND spelled "${flag}")
    endif()
  endforeach()
  set(${out} "${spelled}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------------------------
# nd_probe_flags(<out> <flag>...)
#   Spell each flag for the compiler, probe it, and return the accepted ones in <out>.
# ---------------------------------------------------------------------------------------------
function(nd_probe_flags out)
  set(accepted "")
  foreach(flag IN LISTS ARGN)
    nd_spell_flags(spelled "${flag}")
    string(MAKE_C_IDENTIFIER "ND_PROBE_${flag}" probe_var)
    check_c_compiler_flag("${spelled}" ${probe_var})
    if(${probe_var})
      list(APPEND accepted "${spelled}")
    endif()
  endforeach()
  set(${out} "${accepted}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------------------------
# nd_probe_link_flag(<out> <flag>)
#   <out> is ON when the linker driver accepts <flag> (check_linker_flag, cached).
# ---------------------------------------------------------------------------------------------
function(nd_probe_link_flag out flag)
  string(MAKE_C_IDENTIFIER "ND_PROBE_LINK_${flag}" probe_var)
  check_linker_flag(C "${flag}" ${probe_var})
  if(${probe_var})
    set(${out} ON PARENT_SCOPE)
  else()
    set(${out} OFF PARENT_SCOPE)
  endif()
endfunction()

# ---------------------------------------------------------------------------------------------
# nd_probe_malloc_dealloc()
#   Sets ND_HAVE_ATTR_MALLOC_DEALLOC to 1 only if a declaration with the two-argument malloc
#   attribute compiles cleanly under -Werror (/WX for the cl command line).
# ---------------------------------------------------------------------------------------------
function(nd_probe_malloc_dealloc)
  set(have 0)
  if(ND_IS_GNU_CLI OR ND_IS_CLANGCL)
    if(ND_IS_CLANGCL)
      set(CMAKE_REQUIRED_FLAGS "/WX")
    else()
      set(CMAKE_REQUIRED_FLAGS "-Werror")
    endif()
    set(CMAKE_REQUIRED_QUIET ON)
    check_c_source_compiles("
void nd_probe_dealloc(void *p);
__attribute__((malloc(nd_probe_dealloc, 1))) void *nd_probe_alloc(unsigned long n);
int main(void) { return 0; }
" ND_PROBE_ATTR_MALLOC_DEALLOC)
    if(ND_PROBE_ATTR_MALLOC_DEALLOC)
      set(have 1)
    endif()
  endif()
  set(ND_HAVE_ATTR_MALLOC_DEALLOC ${have} PARENT_SCOPE)
endfunction()

# nd_probe_tsa_c_members() sets ND_HAVE_TSA_C_MEMBERS to 1 only if the compiler resolves a
# guarded_by attribute on a C struct member against the object the member is reached through.
# The probe compiles and links (clang: -Werror -Wthread-safety; clang-cl: /WX /clang:-Wthread-safety)
# a locked write to such a member. Measured: Clang 23.1.7 passes; Clang 21.1.6 reads the member
# name as a free-standing capability and fails. Apple clang 17 fails the same way (test_platform.c
# in CI; probe value pending CI). GCC and cl have no such attributes: 0.
function(nd_probe_tsa_c_members)
  set(have 0)
  if(ND_IS_CLANG OR ND_IS_CLANGCL)
    if(ND_IS_CLANGCL)
      set(CMAKE_REQUIRED_FLAGS "/WX /clang:-Wthread-safety")
    else()
      set(CMAKE_REQUIRED_FLAGS "-Werror -Wthread-safety")
    endif()
    set(CMAKE_REQUIRED_QUIET ON)
    check_c_source_compiles("
struct __attribute__((capability(\"mutex\"))) nd_probe_mtx { int x; };
void nd_probe_lock(struct nd_probe_mtx *m) __attribute__((acquire_capability(m)));
void nd_probe_unlock(struct nd_probe_mtx *m) __attribute__((release_capability(m)));
__attribute__((no_thread_safety_analysis)) void nd_probe_lock(struct nd_probe_mtx *m) { (void)m; }
__attribute__((no_thread_safety_analysis)) void nd_probe_unlock(struct nd_probe_mtx *m) { (void)m; }
struct nd_probe_locked { struct nd_probe_mtx lock; int n __attribute__((guarded_by(lock))); };
int main(void) {
  struct nd_probe_locked s = {{0}, 0};
  int v;
  nd_probe_lock(&s.lock);
  v = ++s.n;
  nd_probe_unlock(&s.lock);
  return v - 1;
}
" ND_PROBE_TSA_C_MEMBERS)
    if(ND_PROBE_TSA_C_MEMBERS)
      set(have 1)
    endif()
  endif()
  set(ND_HAVE_TSA_C_MEMBERS ${have} PARENT_SCOPE)
endfunction()
