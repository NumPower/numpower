# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#fuzzing
# References: CMake documentation (file(GLOB), add_test, OBJECT libraries, separate_arguments);
#             LLVM libFuzzer documentation; Clang and clang-cl command-line documentation
#             (-fsanitize=fuzzer, -fsanitize=fuzzer-no-link); ClusterFuzzLite build integration
#             documentation (LIB_FUZZING_ENGINE)
#
# Fuzz targets. Every target <t> is the file tests/fuzz/<t>.c (LLVMFuzzerTestOneInput), its seed
# inputs in corpus/<t>/ and the reproducers of fixed crashes in regressions/<t>/.
#
#   <t>_replay   in EVERY configuration: replay_main.c + <t>.c + ndcore. It runs the files of the
#                two directories through the target, with no fuzzing engine, so the corpus and the
#                regressions are checked under every compiler (cl has no libFuzzer). The file list
#                is written at configure time to <binary dir>/<t>.rsp (one path per line) and given
#                to the program as @<t>.rsp, which stays clear of the command-line length limit.
#                ctest: fuzz-replay-<t>, label fuzz-replay.
#   <t>_fuzz     only with ND_FUZZ_ENGINE=libfuzzer (clang, clang-cl; libFuzzer links its own
#                main) or ND_FUZZ_ENGINE=oss-fuzz (links $LIB_FUZZING_ENGINE, as ClusterFuzzLite
#                and OSS-Fuzz want it).
#
# With libfuzzer, ndcore is compiled with the coverage instrumentation of -fsanitize=fuzzer-no-link
# (the engine needs it to steer); with oss-fuzz the instrumentation comes in through CFLAGS. The
# sanitizers come from ND_SANITIZER (the clang-fuzz and clangcl-fuzz presets use asan-ubsan).
# New inputs found by a local run go to a copy of the corpus, never into the repository.
#
# To add a target: put <t>.c here, add seeds to corpus/<t>/, append <t> to ND_FUZZ_TARGETS.

set(ND_FUZZ_TARGETS fuzz_isa_parse)

# ---------------------------------------------------------------------------------------------
# Engine setup (once).
# ---------------------------------------------------------------------------------------------

set(_ND_FUZZ_ENGINE_LINK_OPTIONS "")
set(_ND_FUZZ_ENGINE_LINK_LIBS "")
set(_ND_FUZZ_ENGINE_COMPILE_OPTIONS "")

if(ND_FUZZ_ENGINE STREQUAL "libfuzzer")
  if(NOT (ND_IS_CLANG OR ND_IS_CLANGCL) OR ND_IS_APPLECLANG)
    message(FATAL_ERROR "NumPower: ND_FUZZ_ENGINE=libfuzzer needs Clang or clang-cl with libFuzzer (this build uses ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION})")
  endif()

  # The library under test gets the coverage instrumentation, without the engine's main.
  target_compile_options(ndcore PRIVATE -fsanitize=fuzzer-no-link)

  set(_ND_FUZZ_ENGINE_COMPILE_OPTIONS -fsanitize=fuzzer)
  if(ND_IS_CLANGCL)
    # clang-cl accepts -fsanitize=fuzzer but not /fsanitize=fuzzer (only /fsanitize=address has a
    # cl spelling). CMake links through the linker directly, so the driver's job is done here:
    # the whole libFuzzer archive of the LLVM in use goes on the link line (it holds main).
    execute_process(COMMAND "${CMAKE_C_COMPILER}" --print-resource-dir
        OUTPUT_VARIABLE _nd_fuzz_resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _nd_fuzz_rc)
    file(TO_CMAKE_PATH "${_nd_fuzz_resource_dir}" _nd_fuzz_resource_dir)
    set(_nd_fuzz_lib "${_nd_fuzz_resource_dir}/lib/windows/clang_rt.fuzzer-x86_64.lib")
    if(NOT _nd_fuzz_rc EQUAL 0 OR NOT EXISTS "${_nd_fuzz_lib}")
      message(FATAL_ERROR "NumPower: libFuzzer runtime library not found: ${_nd_fuzz_lib}")
    endif()
    set(_ND_FUZZ_ENGINE_LINK_OPTIONS "/wholearchive:${_nd_fuzz_lib}")
  else()
    set(_ND_FUZZ_ENGINE_LINK_OPTIONS -fsanitize=fuzzer)
  endif()
elseif(ND_FUZZ_ENGINE STREQUAL "oss-fuzz")
  if("$ENV{LIB_FUZZING_ENGINE}" STREQUAL "")
    message(FATAL_ERROR "NumPower: ND_FUZZ_ENGINE=oss-fuzz needs the environment variable LIB_FUZZING_ENGINE (the OSS-Fuzz and ClusterFuzzLite build image sets it)")
  endif()
  # A library path, or one or more linker options such as -fsanitize=fuzzer.
  separate_arguments(_nd_fuzz_engine_items UNIX_COMMAND "$ENV{LIB_FUZZING_ENGINE}")
  set(_ND_FUZZ_ENGINE_LINK_LIBS ${_nd_fuzz_engine_items})
endif()

# One copy of the replay driver for every target: an OBJECT library with the settings of the test
# sources (the same warnings, sanitizer and hardening flags as the targets use).
add_library(nd_fuzz_replay_main OBJECT replay_main.c)
target_compile_definitions(nd_fuzz_replay_main PRIVATE FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION)
nd_core_warnings(nd_fuzz_replay_main TEST)
nd_hardening(nd_fuzz_replay_main)
nd_sanitizers(nd_fuzz_replay_main)

# ---------------------------------------------------------------------------------------------
# nd_add_fuzz_target(<name>)
# ---------------------------------------------------------------------------------------------
function(nd_add_fuzz_target name)
  # The file lists are data: globbing them is fine (CONFIGURE_DEPENDS makes the next build notice
  # a new seed or regression input and rewrite the response file).
  file(GLOB nd_inputs LIST_DIRECTORIES false CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/corpus/${name}/*"
      "${CMAKE_CURRENT_SOURCE_DIR}/regressions/${name}/*")
  if(NOT nd_inputs)
    message(FATAL_ERROR "NumPower: fuzz target ${name} has no corpus/${name}/ or regressions/${name}/ input files; a replay of nothing proves nothing")
  endif()
  set(nd_rsp "${CMAKE_CURRENT_BINARY_DIR}/${name}.rsp")
  string(REPLACE ";" "\n" nd_rsp_text "${nd_inputs}")
  file(WRITE "${nd_rsp}" "${nd_rsp_text}\n")

  # Replay: in every configuration.
  add_executable(${name}_replay ${name}.c $<TARGET_OBJECTS:nd_fuzz_replay_main>)
  target_link_libraries(${name}_replay PRIVATE ndcore)
  target_compile_definitions(${name}_replay PRIVATE FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION)
  nd_core_warnings(${name}_replay TEST)
  nd_hardening(${name}_replay)
  nd_sanitizers(${name}_replay)
  nd_add_test(fuzz-replay-${name} ${name}_replay LABELS fuzz-replay ARGS "@${nd_rsp}")

  # Fuzzing executable.
  if(NOT ND_FUZZ_ENGINE STREQUAL "none")
    add_executable(${name}_fuzz ${name}.c)
    target_link_libraries(${name}_fuzz PRIVATE ndcore)
    target_compile_definitions(${name}_fuzz PRIVATE FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION)
    nd_core_warnings(${name}_fuzz TEST)
    nd_hardening(${name}_fuzz)
    nd_sanitizers(${name}_fuzz)
    if(_ND_FUZZ_ENGINE_COMPILE_OPTIONS)
      target_compile_options(${name}_fuzz PRIVATE ${_ND_FUZZ_ENGINE_COMPILE_OPTIONS})
    endif()
    if(_ND_FUZZ_ENGINE_LINK_OPTIONS)
      target_link_options(${name}_fuzz PRIVATE ${_ND_FUZZ_ENGINE_LINK_OPTIONS})
    endif()
    if(_ND_FUZZ_ENGINE_LINK_LIBS)
      target_link_libraries(${name}_fuzz PRIVATE ${_ND_FUZZ_ENGINE_LINK_LIBS})
    endif()
  endif()
endfunction()

foreach(nd_fuzz_target IN LISTS ND_FUZZ_TARGETS)
  nd_add_fuzz_target(${nd_fuzz_target})
endforeach()
