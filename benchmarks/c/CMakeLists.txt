# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: benchmarks/README.md
# References: none
#
# Standalone build of the P0 measurement harness (not part of the extension build).
#
#   cmake -S benchmarks/c -B benchmarks/c/build/<compiler> -G Ninja -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_C_COMPILER=<clang|gcc|cl>
#   cmake --build benchmarks/c/build/<compiler>
#
# Works with GCC, Clang (including clang on Windows targeting the MSVC ABI), Apple Clang, MSVC
# (cl) and clang-cl. Kernels are compiled for the compiler's default target ("base") and, on
# x86-64, a second time with AVX2 enabled ("avx2"); the program picks the variants the CPU runs.

cmake_minimum_required(VERSION 3.16)
project(numpower_bench LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# x86-64 detection (CMAKE_SYSTEM_PROCESSOR is AMD64 on Windows, x86_64 elsewhere)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" ND_BENCH_PROC)
if(ND_BENCH_PROC MATCHES "^(amd64|x86_64|x64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  set(ND_BENCH_X86_64 ON)
else()
  set(ND_BENCH_X86_64 OFF)
endif()

# Floating-point flags follow the project rule: no implicit FMA contraction, never fast-math.
if(MSVC)
  # cl and clang-cl
  set(ND_BENCH_WARN /W4)
  set(ND_BENCH_FP /fp:precise)
  if(CMAKE_C_COMPILER_ID STREQUAL "Clang")
    # clang-cl maps /fp:precise to -ffp-model=precise, which allows contraction, and /arch:AVX2
    # enables FMA; turn contraction off explicitly
    list(APPEND ND_BENCH_FP /clang:-ffp-contract=off)
  endif()
  set(ND_BENCH_AVX2_FLAGS /arch:AVX2)
else()
  set(ND_BENCH_WARN -Wall -Wextra)
  set(ND_BENCH_FP -ffp-contract=off)
  set(ND_BENCH_AVX2_FLAGS -mavx2)
endif()

if(WIN32)
  # the UCRT marks fopen/gmtime/strncat as deprecated; the harness uses them deliberately
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# ---------------------------------------------------------------------------------------------
# Harness library: timer, pinning, measurement loop, JSON writer, machine probe
# ---------------------------------------------------------------------------------------------
add_library(nd_bench STATIC nd_bench.c nd_bench_machine.c)
target_include_directories(nd_bench PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(nd_bench PRIVATE ${ND_BENCH_WARN} ${ND_BENCH_FP})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  target_link_libraries(nd_bench PUBLIC Threads::Threads)
endif()

# ---------------------------------------------------------------------------------------------
# Calibration kernels, one object library per ISA variant (same source, different flags)
# ---------------------------------------------------------------------------------------------
add_library(nd_calib_base OBJECT nd_calib_kernels.c)
target_include_directories(nd_calib_base PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(nd_calib_base PRIVATE ND_CALIB_SUFFIX=base)
target_compile_options(nd_calib_base PRIVATE ${ND_BENCH_WARN} ${ND_BENCH_FP})
set(ND_CALIB_OBJECTS $<TARGET_OBJECTS:nd_calib_base>)

if(ND_BENCH_X86_64)
  add_library(nd_calib_avx2 OBJECT nd_calib_kernels.c)
  target_include_directories(nd_calib_avx2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(nd_calib_avx2 PRIVATE ND_CALIB_SUFFIX=avx2 ND_CALIB_HAVE_AVX2=1)
  target_compile_options(nd_calib_avx2 PRIVATE ${ND_BENCH_WARN} ${ND_BENCH_FP} ${ND_BENCH_AVX2_FLAGS})
  list(APPEND ND_CALIB_OBJECTS $<TARGET_OBJECTS:nd_calib_avx2>)
endif()

# ---------------------------------------------------------------------------------------------
# nd_calibrate executable
# ---------------------------------------------------------------------------------------------
add_executable(nd_calibrate calibrate.c ${ND_CALIB_OBJECTS})
target_link_libraries(nd_calibrate PRIVATE nd_bench)
target_compile_options(nd_calibrate PRIVATE ${ND_BENCH_WARN} ${ND_BENCH_FP})
if(CMAKE_CONFIGURATION_TYPES)
  target_compile_definitions(nd_calibrate PRIVATE ND_BENCH_BUILD_TYPE="$<CONFIG>")
else()
  target_compile_definitions(nd_calibrate PRIVATE ND_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
endif()
if(ND_BENCH_X86_64)
  target_compile_definitions(nd_calibrate PRIVATE ND_CALIB_HAVE_AVX2=1)
endif()
