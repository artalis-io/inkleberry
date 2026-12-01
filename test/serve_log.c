/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "../apps/serve/serve_log.h"
#include <assert.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <stdio.h>

static uint64_t ifn_log_test_now(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}

static void ifn_log_test_admit(ifn_serve_log *log, const ifn_http_observation *record) {
    const struct timespec pause = {0, 1000000};
    for (unsigned i = 0; i < 1000; i++) {
        if (!ifn_serve_log_observe(log, record))
            return;
        nanosleep(&pause, NULL);
    }
    assert(!"logger admission timed out");
}

int main(void) {
    ifn_http_observation r = {0};
    strcpy(r.request_id, "req-test-1");
    strcpy(r.build_id, "test-build");
    strcpy(r.model_id, "test-model");
    r.event = IFN_HTTP_FINISHED;
    r.outcome = IFN_HTTP_COMPLETED;
    r.cleanup_complete = 1;
    r.native_called = r.usage_valid = 1;
    r.input_tokens = 12;
    r.generated_tokens = 3;
    char line[2048];
    assert(ifn_serve_log_format(&r, line, sizeof line));
    assert(strstr(line, "\"input_tokens\":12") && strstr(line, "\"first_response_ns\":null"));
    assert(!ifn_serve_log_format(&r, line, 8));
    strcpy(r.build_id, "bad\nlog-injection");
    assert(!ifn_serve_log_format(&r, line, sizeof line));
    memset(r.build_id, 'x', sizeof r.build_id);
    assert(!ifn_serve_log_format(&r, line, sizeof line));
    strcpy(r.build_id, "test-build");
    char a[33], b[33];
    assert(!ifn_serve_log_namespace(a) && !ifn_serve_log_namespace(b));
    assert(strlen(a) == 32 && strlen(b) == 32 && strcmp(a, b));
    int pipes[2];
    assert(!pipe(pipes));
    ifn_serve_log *log = ifn_serve_log_start(pipes[1]);
    assert(log);
    for (unsigned i = 0; i < 3; i++)
        ifn_log_test_admit(log, &r);
    int read_flags = fcntl(pipes[0], F_GETFL);
    assert(read_flags >= 0 && !fcntl(pipes[0], F_SETFL, read_flags | O_NONBLOCK));
    char output[8192];
    size_t used = 0;
    unsigned lines = 0;
    uint64_t deadline = ifn_log_test_now() + UINT64_C(2000000000);
    while (lines < 3 && ifn_log_test_now() < deadline) {
        ssize_t n = read(pipes[0], output + used, sizeof output - used);
        if (n > 0) {
            for (ssize_t i = 0; i < n; i++)
                lines += output[used + (size_t)i] == '\n';
            used += (size_t)n;
        } else {
            assert(n < 0 && (errno == EAGAIN || errno == EINTR));
            const struct timespec pause = {0, 1000000};
            nanosleep(&pause, NULL);
        }
    }
    assert(lines == 3 && ifn_serve_log_stop(&log) && !log);
    close(pipes[1]);
    close(pipes[0]);
    /* A completely full borrowed pipe must never block producer or shutdown. */
    assert(!pipe(pipes));
    int flags = fcntl(pipes[1], F_GETFL);
    assert(flags >= 0);
    assert(!fcntl(pipes[1], F_SETFL, flags | O_NONBLOCK));
    char fill[4096];
    memset(fill, 'x', sizeof fill);
    while (write(pipes[1], fill, sizeof fill) > 0) {
    }
    assert(errno == EAGAIN);
    assert(!fcntl(pipes[1], F_SETFL, flags));
    log = ifn_serve_log_start(pipes[1]);
    assert(log);
    ifn_log_test_admit(log, &r);
    unsigned drops = 0;
    uint64_t start = ifn_log_test_now();
    for (unsigned i = 0; i < 1000; i++)
        drops += ifn_serve_log_observe(log, &r) != 0;
    assert(drops && ifn_log_test_now() - start < UINT64_C(1000000000));
    start = ifn_log_test_now();
    assert(!ifn_serve_log_stop(&log) && !log);
    assert(ifn_log_test_now() - start < UINT64_C(1000000000));
    close(pipes[0]);
    close(pipes[1]);
    puts("logging: bounded JSON, label privacy, flush, pressure drops and blocked-writer shutdown "
         "passed");
    return 0;
}
