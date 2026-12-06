/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* White-box scheduling fixture: hold the diagnostics wait mutex so admission
 * cannot accidentally pass just because the writer happened to be asleep.
 * Include the canonical implementation once; no test hook enters production. */
#include "../apps/serve/serve_log.c"
#include <assert.h>
#include <limits.h>

static void ifn_log_test_contention(unsigned initial) {
    FILE *sink = tmpfile();
    assert(sink);
    ifn_serve_log *log = ifn_serve_log_start(fileno(sink));
    assert(log);
    ifn_http_observation record = {0};
    strcpy(record.request_id, "req-contention");
    strcpy(record.build_id, "test-build");
    strcpy(record.model_id, "test-model");
    record.event = IFN_HTTP_FINISHED;
    record.outcome = IFN_HTTP_COMPLETED;
    assert(!pthread_mutex_lock(&log->gate));
    atomic_store(&log->read, initial);
    atomic_store(&log->written, initial);
    for (unsigned i = 0; i < 64; i++) {
        snprintf(record.request_id, sizeof record.request_id, "req-contention-%u", i);
        assert(!ifn_serve_log_observe(log, &record));
    }
    /* Genuine capacity exhaustion still rejects promptly. Reusing the caller's
     * record must not mutate any of the already published copies. */
    strcpy(record.request_id, "req-overflow");
    assert(ifn_serve_log_observe(log, &record));
    assert(!pthread_mutex_unlock(&log->gate));
    assert(ifn_serve_log_stop(&log) && !log);
    rewind(sink);
    char line[2048], expected[64];
    for (unsigned i = 0; i < 64; i++) {
        assert(fgets(line, sizeof line, sink));
        snprintf(expected, sizeof expected, "\"request_id\":\"req-contention-%u\"", i);
        assert(strstr(line, expected));
    }
    assert(fgetc(sink) == EOF);
    fclose(sink);
}

int main(void) {
    ifn_log_test_contention(0);
    ifn_log_test_contention(UINT_MAX - 31);
    puts("logging: contention, bounded capacity, FIFO copies and counter wrap passed");
    return 0;
}
