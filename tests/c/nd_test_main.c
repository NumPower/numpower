/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#sanitizer-presets
 * References: utest.h unit-test framework (tests/c/third_party/utest); Microsoft documentation of
 *             the C runtime (_set_abort_behavior) and of its debug heap (_CrtSetDbgFlag,
 *             _CrtSetReportMode, _CrtSetReportFile, _CrtDumpMemoryLeaks)
 */

/*
 * Entry point of the C test program. Every other test source only registers its tests.
 *
 * On Windows the program first makes sure that a failed check ends it instead of opening a
 * dialog that waits for a click (abort() in the debug C runtime shows one, and so does the
 * error-report prompt of a crash). Messages go to stderr.
 *
 * With ND_MSVC_DEBUG_CRT set to 1 (the msvc-debug-crt preset) the program also checks the C
 * runtime's debug heap: all blocks are tracked, the heap is validated on every allocation and
 * free, and every report goes to stderr. A block that is still allocated when the tests are
 * done fails the run with a non-zero exit code, after the leaks have been listed.
 */

#ifndef ND_MSVC_DEBUG_CRT
#define ND_MSVC_DEBUG_CRT 0
#endif

#if ND_MSVC_DEBUG_CRT != 0 && ND_MSVC_DEBUG_CRT != 1
#error "ND_MSVC_DEBUG_CRT must be 0 or 1"
#endif

#if defined(_WIN32)
#include <crtdbg.h>
#include <stdio.h>
#include <stdlib.h>
#endif

#if ND_MSVC_DEBUG_CRT && !defined(_DEBUG)
#error "ND_MSVC_DEBUG_CRT needs the debug C runtime (/MDd)"
#endif

#include "third_party/utest/utest.h"

#if defined(_WIN32)

UTEST_STATE();

int main(int argc, const char *const argv[]) {
    int status;

    /* No "abort() has been called" box and no crash-report prompt: the process just ends. */
    (void)_set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#if defined(_DEBUG)
    _CrtSetReportMode(_CRT_WARN, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_WARN, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
#if ND_MSVC_DEBUG_CRT
    _CrtSetDbgFlag(_CRTDBG_ALLOC_MEM_DF | _CRTDBG_LEAK_CHECK_DF | _CRTDBG_CHECK_ALWAYS_DF);
#endif

    status = utest_main(argc, argv);

#if ND_MSVC_DEBUG_CRT
    /* The exit-time dump cannot change the exit code, so look for leaks here, once. */
    if (_CrtDumpMemoryLeaks()) {
        (void)fputs("nd_tests: the CRT debug heap reports leaked blocks\n", stderr);
        if (status == 0) {
            status = 1;
        }
        /* They are listed already: skip the second listing at exit. */
        _CrtSetDbgFlag(_CrtSetDbgFlag(_CRTDBG_REPORT_FLAG) & ~_CRTDBG_LEAK_CHECK_DF);
    }
#endif
    return status;
}

#else

/* The macro expands to a complete function definition, so no semicolon follows (-Wpedantic). */
UTEST_MAIN()

#endif
