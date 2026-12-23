/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "../apps/serve/serve_tokenizer.h"
#include <ifn_chat.h>
#include <ifn_infer_inkling.h>
#include <serving/ifn_tools_inkling.h>
#include <assert.h>
#include <stdio.h>
#include <pthread.h>
#include <string.h>

typedef struct {
    ifn_tool_codec codec;
    int32_t expected[64];
    size_t count;
} ifn_count_worker;

static void *ifn_count_encode_worker(void *context) {
    ifn_count_worker *worker = context;
    for (unsigned i = 0; i < 1000; i++) {
        int32_t tokens[64];
        size_t needed = 0;
        assert(worker->codec.encode(worker->codec.context, "hello concurrent", 16, 0, tokens, 64,
                                    &needed) == IFN_OK);
        assert(needed == worker->count &&
               !memcmp(tokens, worker->expected, needed * sizeof *tokens));
    }
    return NULL;
}

int main(int argc, char **argv) {
    assert(argc == 4);
    ifn_serve_options opts;
    ifn_serve_options_defaults(&opts);
    opts.model = argv[1];
    const ifn_serve_adapter *adapter = opts.profile->model->adapter;
    assert(adapter && adapter->max_top_k == 200058 &&
           !strcmp(adapter->format_id, "inkling-safetensors"));
    ifn_serve_io io;
    opts.tools = 1;
    assert(adapter->open(&opts, argv[3], &io) == IFN_OK);
    assert(io.tools == ifn_inkling_tools_api() && !io.images && !io.request_extensions.count);
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    assert(ifn_tokenizer_open(argv[2], NULL, &tokenizer) == IFN_OK);
    assert(ifn_tokenizer_scratch_create(NULL, &scratch) == IFN_OK);
    ifn_count_worker worker = {0};
    worker.codec = io.worker;
    assert(worker.codec.context != io.loop.context);
    assert(worker.codec.encode(worker.codec.context, "hello concurrent", 16, 0, worker.expected, 64,
                               &worker.count) == IFN_OK);
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, ifn_count_encode_worker, &worker));
    const char *texts[] = {"hello", "", "Árvíztűrő tükörfúrógép", "<|message_system|>abc"};
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++) {
        ifn_infer_message_v1 message = {0};
        IFN_INFER_INIT(message);
        message.role = IFN_ROLE_USER;
        message.content_present = 1;
        message.content = (ifn_infer_bytes){texts[i], strlen(texts[i])};
        ifn_infer_input_v1 input = {0};
        IFN_INFER_INIT(input);
        input.kind = IFN_INPUT_CHAT;
        input.messages = (ifn_infer_array){&message, 1, sizeof message, 0};
        ifn_infer_request_config_v1 config = {0};
        IFN_INFER_INIT(config);
        uint64_t count = 0;
        assert(io.count(io.context, &input, &config, &count) == IFN_OK);
        ifn_chat_message chat = {IFN_CHAT_USER, 0, texts[i], strlen(texts[i]), NULL, 0, NULL, 0};
        ifn_chat_options options = IFN_CHAT_OPTIONS_INIT;
        size_t needed = 0;
        uint32_t prefix = 0;
        assert(ifn_chat_encode(tokenizer, &chat, 1, &options, scratch, NULL, 0, &needed, &prefix) ==
               IFN_BUFFER_TOO_SMALL);
        assert(count == needed);
        input.kind = IFN_INPUT_RAW_TEXT;
        input.text = message.content;
        assert(io.count(io.context, &input, &config, &count) == IFN_OK);
        ifn_status status = ifn_tokenizer_encode(tokenizer, texts[i], strlen(texts[i]), 0, scratch,
                                                 NULL, 0, &needed);
        assert(status == IFN_BUFFER_TOO_SMALL || status == IFN_OK);
        assert(count == needed);
    }
    assert(!pthread_join(thread, NULL));
    char wrong[65];
    memset(wrong, '0', 64);
    wrong[64] = 0;
    io.close(io.context);
    assert(adapter->open(&opts, wrong, &io) != IFN_OK && !io.context && !io.count && !io.tools);
    opts.tools = 0;
    opts.vision = 1;
    opts.compare_images = 1;
    assert(adapter->open(&opts, argv[3], &io) == IFN_OK);
    assert(io.images == ifn_inkling_compare_images_api() && io.tools == ifn_inkling_tools_api());
    io.close(io.context);
    opts.vision = opts.compare_images = 0;
    const char *profiles[] = {"fixed", "adaptive", "mtp1", "small"};
    for (size_t i = 0; i < 4; ++i) {
        opts.profile = ifn_serve_profile_find(profiles[i]);
        adapter = opts.profile->model->adapter;
        assert(adapter->open(&opts, argv[3], &io) == IFN_OK);
        assert(!io.tools && !io.images && !io.worker.context && io.loop.context);
        if (i < 2) {
            assert(io.request_extensions.count == 1);
            const ifn_infer_extension_v1 *ext = io.request_extensions.data;
            assert(ext->id == IFN_INFER_EXT_INKLING_REQUEST && ext->version == 1);
            const ifn_infer_inkling_request_v1 *tuning = ext->payload;
            assert(tuning->draft_tokens == (i ? 7u : 4u) && tuning->adaptive == i &&
                   tuning->prompt_lookup == i && tuning->spec_threshold == .8f);
        } else
            assert(!io.request_extensions.count);
        io.close(io.context);
    }
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(tokenizer);
    puts("serve tokenizer: canonical parity, private scratch concurrency and checksum refusal "
         "passed");
    return 0;
}
