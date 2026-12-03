/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Native-only task adapter. Prompts enter here; expected answers never do. */
#ifndef IFN_TEST_BATCH2_TASKS_H
#define IFN_TEST_BATCH2_TASKS_H

static int ifn_batch2_task_clock(void *context, int32_t token) {
    (void)token;
    ifn_batch2_lane *lane = context;
    if (lane->time_count == IFN_BATCH2_OUTPUT)
        return 0;
    lane->token_times[lane->time_count++] = ifn_host_now_ns();
    return 1;
}

static int ifn_batch2_task_path(char *path, size_t capacity, const char *role, unsigned pair,
                                unsigned lane, const char *suffix) {
    const char *root = getenv("INKLEBERRY_TEST_BATCH2_TASK_OUT");
    if (!root || strlen(root) > 1500)
        return 1;
    int n = snprintf(path, capacity, "%s/%s-%u-%u.%s", root, role, pair, lane, suffix);
    return n < 0 || (size_t)n >= capacity;
}

static int ifn_batch2_task_write(const char *role, unsigned pair, unsigned lane,
                                 ifn_tokenizer *tokenizer, const int32_t *tokens, size_t count,
                                 const uint64_t *times) {
    char path[2048];
    if (!count || count > IFN_BATCH2_OUTPUT ||
        ifn_batch2_task_path(path, sizeof path, role, pair, lane, "txt"))
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int failed = 0;
    for (size_t i = 0; i < count && !failed; i++) {
        const void *bytes = NULL;
        size_t length = 0;
        failed = ifn_tokenizer_decode(tokenizer, tokens[i], 0, &bytes, &length) != IFN_OK;
        if (!failed && length)
            failed = fwrite(bytes, 1, length, f) != length;
    }
    if (fclose(f))
        failed = 1;
    if (failed || ifn_batch2_task_path(path, sizeof path, role, pair, lane, "json"))
        return 1;
    f = fopen(path, "wbx");
    if (!f)
        return 1;
    failed = fprintf(f,
                     "{\"semantic_version\":1,\"finish_reason\":%d,\"max_output_tokens\":2048,"
                     "\"generated_tokens\":%zu,\"times\":[",
                     tokens[count - 1] == 200006 ? IFN_FINISH_EOS : IFN_FINISH_LENGTH, count) < 0;
    for (size_t i = 0; i < count && !failed; i++)
        failed = fprintf(f, "%s%llu", i ? "," : "", (unsigned long long)times[i]) < 0;
    if (fprintf(f, "]}\n") < 0)
        failed = 1;
    if (fclose(f))
        failed = 1;
    return failed;
}

static int ifn_batch2_task_prompt(unsigned case_id, char *out, size_t capacity) {
    const char *root = getenv("INKLEBERRY_TEST_BATCH2_TASK_PROMPTS");
    char path[2048];
    if (!root || strlen(root) > 1500)
        return 1;
    int n = snprintf(path, sizeof path, "%s/%u.txt", root, case_id);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    size_t length = fread(out, 1, capacity, f);
    int failed = ferror(f) || !length || length == capacity || memchr(out, 0, length);
    if (fclose(f) || failed)
        return 1;
    out[length] = 0;
    return 0;
}
#endif
