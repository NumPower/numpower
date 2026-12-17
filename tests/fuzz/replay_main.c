/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fuzzing
 * References: LLVM libFuzzer documentation (LLVMFuzzerTestOneInput); ISO/IEC 9899:2011 (N1570)
 *             7.21 (input/output); Microsoft documentation (response files, _set_abort_behavior)
 */

/*
 * Replay driver: runs the fuzz target over files, with no fuzzing engine. It is linked into
 * <target>_replay in every build configuration, so the corpus and the regression inputs run under
 * every compiler, including the ones without libFuzzer (cl).
 *
 *   <target>_replay <path | @response-file>...
 *
 * A response file lists one path per line (an empty line is skipped, a trailing CR is dropped); it
 * is the way around the 32,767 character command-line limit of Windows. A path that really starts
 * with "@" is written with a directory in front of it (for example "./@name").
 *
 * Each input is read into a heap block of exactly its size, so that AddressSanitizer reports a
 * read past the end, handed to LLVMFuzzerTestOneInput, and freed. A target that finds a problem
 * aborts, which fails the run. Output: "replayed N inputs" on stdout; one "Running:" line per
 * input on stderr (the last one names the input that crashed). The exit status is 0 when every
 * input could be read and the target returned for each of them, 1 otherwise.
 */

/* Test code: the C allocator is allowed here. */
#define ND_ALLOW_RAW_ALLOC 1
/* fopen is used as plain C11; the CRT's own "secure" variants are not portable. */
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS 1
#endif

#include "../../src/core/nd_common.h"

#include <stdio.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

/* A file larger than this is refused: no corpus input comes anywhere near it. */
#define ND_REPLAY_MAX_BYTES ((size_t)256 * 1024 * 1024)

typedef struct nd_replay {
    size_t replayed; /* inputs given to the target */
    size_t failed;   /* files that could not be read */
} nd_replay;

/*
 * Read the whole file into a block of exactly its size. On success *data is that block (NULL when
 * the file is empty and malloc(0) answers NULL), to be released with free(), and true is returned.
 */
static bool nd_replay_read(const char *path, uint8_t **data, size_t *size) {
    FILE *f = fopen(path, "rb");
    long end = -1;
    size_t n;
    uint8_t *buf;

    *data = NULL;
    *size = 0;
    if (f == NULL) {
        return false;
    }
    if (fseek(f, 0, SEEK_END) == 0) {
        end = ftell(f);
    }
    if (end < 0 || fseek(f, 0, SEEK_SET) != 0 ||
        (unsigned long)end > (unsigned long)ND_REPLAY_MAX_BYTES) {
        (void)fclose(f);
        return false;
    }
    n = (size_t)end;
    buf = (uint8_t *)malloc(n);
    if (buf == NULL && n != 0) {
        (void)fclose(f);
        return false;
    }
    if (n != 0 && fread(buf, 1, n, f) != n) {
        free(buf);
        (void)fclose(f);
        return false;
    }
    (void)fclose(f);
    *data = buf;
    *size = n;
    return true;
}

static void nd_replay_file(nd_replay *r, const char *path) {
    uint8_t *data;
    size_t size;

    (void)fprintf(stderr, "Running: %s\n", path);
    if (!nd_replay_read(path, &data, &size)) {
        (void)fprintf(stderr, "replay: cannot read \"%s\"\n", path);
        r->failed++;
        return;
    }
    (void)LLVMFuzzerTestOneInput(data, size);
    free(data);
    r->replayed++;
}

/* One path per line; a leading UTF-8 byte order mark is ignored. */
static void nd_replay_response(nd_replay *r, const char *rsp) {
    uint8_t *text;
    size_t size;
    size_t pos = 0;

    if (!nd_replay_read(rsp, &text, &size)) {
        (void)fprintf(stderr, "replay: cannot read response file \"%s\"\n", rsp);
        r->failed++;
        return;
    }
    if (size >= 3 && text[0] == 0xEFu && text[1] == 0xBBu && text[2] == 0xBFu) {
        pos = 3;
    }
    while (pos < size) {
        size_t end = pos;
        size_t len;

        while (end < size && text[end] != (uint8_t)'\n') {
            end++;
        }
        len = end - pos;
        if (len != 0 && text[pos + len - 1] == (uint8_t)'\r') {
            len--;
        }
        if (len != 0) {
            char *path = (char *)malloc(len + 1);

            if (path == NULL) {
                (void)fprintf(stderr, "replay: out of memory\n");
                r->failed++;
                break;
            }
            memcpy(path, text + pos, len);
            path[len] = '\0';
            nd_replay_file(r, path);
            free(path);
        }
        pos = end + 1;
    }
    free(text);
}

int main(int argc, char **argv) {
    nd_replay r = {0, 0};
    int i;

#if ND_OS_WINDOWS
    /* A failed check aborts: no crash-report or message-box dialog may wait for a person. */
    (void)_set_abort_behavior(0, _CALL_REPORTFAULT);
    (void)_set_error_mode(_OUT_TO_STDERR);
#endif

    for (i = 1; i < argc; i++) {
        if (argv[i][0] == '@') {
            nd_replay_response(&r, argv[i] + 1);
        } else {
            nd_replay_file(&r, argv[i]);
        }
    }

    (void)printf("replayed %zu inputs\n", r.replayed);
    (void)fflush(stdout);
    if (r.failed != 0) {
        (void)fprintf(stderr, "replay: %zu unreadable file(s)\n", r.failed);
        return 1;
    }
    return 0;
}
