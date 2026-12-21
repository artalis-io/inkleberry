/* SPDX-License-Identifier: Apache-2.0 */
/* Included by the installed C and C++ consumers. */
#include <ifn_infer_batch.h>

typedef struct {
    int32_t ids[8192], want[512];
    unsigned seen, cancel_at;
    ifn_infer_request *incoming;
    double previous, max_gap;
} ifn_oracle;

static uint32_t ifn_check_id(void *ctx, const ifn_infer_event_v1 *ev) {
    ifn_oracle *o = (ifn_oracle *)ctx;
    IFN_CHECK(ev->sequence == o->seen && o->seen < 512 && ev->token_count == 1 &&
              ev->tokens[0] == o->want[o->seen]);
    double now = ifn_now();
    if (o->previous && now - o->previous > o->max_gap)
        o->max_gap = now - o->previous;
    o->previous = now;
    if (++o->seen == o->cancel_at) {
        if (!o->incoming)
            return IFN_CALLBACK_CANCEL;
        uint32_t reply;
        IFN_CHECK(!api->request_cancel(o->incoming, &reply, NULL) && reply == IFN_CANCEL_ACCEPTED);
        o->incoming = NULL;
    }
    return IFN_CALLBACK_CONTINUE;
}

static void ifn_make_member(ifn_infer_batch_member_v1 *m, ifn_oracle *o, unsigned count) {
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = o->ids;
    in.token_count = 8192;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL));
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    cfg.max_output_tokens = count;
    IFN_INFER_INIT(*m);
    o->seen = o->cancel_at = 0;
    o->incoming = NULL;
    o->previous = o->max_gap = 0;
    m->context = o;
    m->emit = ifn_check_id;
    IFN_CHECK(!api->request_create(session, &in, &cfg, &m->request, NULL));
}

static void ifn_result_check(ifn_infer_batch_member_v1 *m, unsigned n, ifn_status rc) {
    ifn_infer_result_v1 res;
    IFN_INFER_INIT(res);
    IFN_CHECK(!api->request_result(m->request, &res, NULL) && res.status == rc &&
              res.generated_tokens == n && ((ifn_oracle *)m->context)->seen == n);
}

static void ifn_pair_check(const char *path, unsigned stride) {
    static ifn_oracle rows[3];
    FILE *f = fopen(path, "r");
    IFN_CHECK(f);
    for (unsigned i = 0; i < 3; i++) {
        for (unsigned j = 0; j < 8192; j++)
            IFN_CHECK(fscanf(f, "%d", &rows[i].ids[j]) == 1);
        for (unsigned j = 0; j < 512; j++)
            IFN_CHECK(fscanf(f, "%d", &rows[i].want[j]) == 1);
        char digest[65];
        IFN_CHECK(fscanf(f, "%64s", digest) == 1 && strlen(digest) == 64);
    }
    fclose(f);
    const void *table = NULL;
    IFN_CHECK(!api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &table, NULL));
    const ifn_infer_batch_api_v1 *batch = (const ifn_infer_batch_api_v1 *)table;
    IFN_CHECK(!api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &table, NULL));
    const ifn_infer_batch_refill_api_v1 *refill = (const ifn_infer_batch_refill_api_v1 *)table;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 1, &table, NULL) ==
                  IFN_UNSUPPORTED &&
              !table);
    ifn_infer_batch_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    IFN_CHECK(!batch->defaults(&cfg, NULL));
    ifn_infer_batch_capabilities_v1 cap;
    IFN_INFER_INIT(cap);
    IFN_CHECK(!batch->capabilities(session, &cap, NULL) && cap.physical_width == 2);
    ifn_infer_batch_member_v1 m[2];
    ifn_infer_array members = {m, 2, sizeof *m, 0};
    printf("panel=%s stride=%u\n", path, stride);
    for (unsigned slot = 0; slot < 2; slot++) {
        unsigned peer = 1 - slot;
        ifn_make_member(m + slot, rows, 512);
        ifn_make_member(m + peer, rows + 1, 265);
        ifn_infer_batch *b = NULL;
        IFN_CHECK(!batch->create(session, &cfg, members, &b, NULL));
        ifn_infer_batch_memory_plan_v1 plan;
        IFN_INFER_INIT(plan);
        IFN_CHECK(!batch->plan(b, &plan, NULL) && !plan.additional_owned_device_bytes);
        IFN_CHECK(!batch->prepare(b, NULL));
        ifn_infer_batch_ticket_v1 tickets[2], fresh;
        double wall = ifn_now();
        IFN_CHECK(!refill->begin(b, tickets, 2, NULL));
        double start = ifn_now();
        for (unsigned j = 0; j < 129; j++)
            IFN_CHECK(!refill->step(b, NULL));
        double rate = 258 / (ifn_now() - start);
        uint32_t reply;
        IFN_CHECK(!api->request_cancel(m[slot].request, &reply, NULL) &&
                  reply == IFN_CANCEL_ACCEPTED);
        IFN_CHECK(!refill->step(b, NULL));
        ifn_result_check(m + slot, 130, IFN_CANCELLED);
        IFN_CHECK(api->request_close(&m[slot].request, NULL) == IFN_BUSY);
        IFN_CHECK(!refill->retire(b, tickets[slot], NULL));
        IFN_CHECK(!api->request_close(&m[slot].request, NULL));
        ifn_make_member(m + slot, rows + 2, 135);
        IFN_CHECK(rows[1].seen == 131);
        rows[1].max_gap = 0;
        start = ifn_now();
        IFN_CHECK(!refill->admit(b, slot, m + slot, &fresh, NULL));
        double delay = ifn_now() - start;
        unsigned advanced = rows[1].seen - 131;
        const unsigned expected_steps[] = {0, 47, 24, 17};
        IFN_CHECK(advanced == expected_steps[stride]);
        IFN_CHECK(fresh.generation > tickets[slot].generation);
        IFN_CHECK(refill->retire(b, tickets[slot], NULL) == IFN_INFER_INVALID_STATE);
        IFN_CHECK(!refill->step(b, NULL));
        double gap = rows[1].max_gap;
        for (unsigned j = 1; j < 134; j++)
            IFN_CHECK(!refill->step(b, NULL));
        ifn_result_check(m + peer, 265, IFN_OK);
        ifn_result_check(m + slot, 135, IFN_OK);
        IFN_CHECK(refill->retire(b, tickets[slot], NULL) == IFN_INFER_INVALID_STATE);
        IFN_CHECK(!refill->retire(b, fresh, NULL) && !refill->retire(b, tickets[peer], NULL));
        IFN_CHECK(!api->request_close(&m[0].request, NULL) &&
                  !api->request_close(&m[1].request, NULL));
        IFN_CHECK(api->session_close(&session, NULL) == IFN_BUSY);
        IFN_CHECK(!batch->close(&b, NULL));
        printf(
            "slot=%u tokens=530 initial_pair_rate=%.3f refill_s=%.3f progress=%u max_gap_ms=%.3f wall_s=%.3f\n",
            slot, rate, delay, advanced, gap * 1000, ifn_now()-wall);
    }
    ifn_make_member(m, rows, 7);
    ifn_make_member(m + 1, rows + 1, 3);
    ifn_infer_batch *b = NULL;
    IFN_CHECK(!batch->create(session, &cfg, members, &b, NULL));
    IFN_CHECK(!batch->prepare(b, NULL) && !batch->run(b, NULL));
    ifn_result_check(m, 7, IFN_OK);
    ifn_result_check(m + 1, 3, IFN_OK);
    IFN_CHECK(!batch->close(&b, NULL));
    IFN_CHECK(!api->request_close(&m[0].request, NULL) && !api->request_close(&m[1].request, NULL));
    if (stride) {
        /* Cancel the incoming prompt from a survivor callback after layer
         * 1 or 25. The next layer must abort before another borrowed step. */
        for (unsigned slot = 0; slot < 2; ++slot) {
            unsigned peer = 1 - slot;
            members.count = 2;
            ifn_make_member(m + peer, rows, 96);
            ifn_make_member(m + slot, rows + 1, 1);
            IFN_CHECK(!batch->create(session, &cfg, members, &b, NULL));
            IFN_CHECK(!batch->prepare(b, NULL));
            ifn_infer_batch_ticket_v1 t[2], cancelled, next;
            IFN_CHECK(!refill->begin(b, t, 2, NULL));
            ifn_result_check(m + slot, 1, IFN_OK);
            IFN_CHECK(!refill->retire(b, t[slot], NULL));
            IFN_CHECK(!api->request_close(&m[slot].request, NULL));

            ifn_make_member(m + slot, rows + 2, 8);
            rows->incoming = m[slot].request;
            rows->cancel_at = 2 + slot * (24 / stride);
            IFN_CHECK(!refill->admit(b, slot, m + slot, &cancelled, NULL));
            IFN_CHECK(!rows->incoming && rows->seen == rows->cancel_at);
            ifn_result_check(m + slot, 0, IFN_CANCELLED);
            ifn_infer_progress_v1 progress;
            IFN_INFER_INIT(progress);
            IFN_CHECK(!api->request_progress(m[slot].request, &progress, NULL) &&
                      progress.cancel_requested && !progress.prompt_tokens_processed);
            IFN_CHECK(!refill->retire(b, cancelled, NULL));
            IFN_CHECK(!api->request_close(&m[slot].request, NULL));

            ifn_make_member(m + slot, rows + 2, 8);
            IFN_CHECK(!refill->admit(b, slot, m + slot, &next, NULL));
            IFN_CHECK(next.generation > cancelled.generation);
            IFN_CHECK(refill->retire(b, cancelled, NULL) == IFN_INFER_INVALID_STATE);
            for (unsigned j = rows->seen; j < 96; ++j)
                IFN_CHECK(!refill->step(b, NULL));
            ifn_result_check(m + slot, 8, IFN_OK);
            ifn_result_check(m + peer, 96, IFN_OK);
            IFN_CHECK(!refill->retire(b, next, NULL) && !refill->retire(b, t[peer], NULL));
            IFN_CHECK(!batch->close(&b, NULL));
            IFN_CHECK(!api->request_close(&m[0].request, NULL) &&
                      !api->request_close(&m[1].request, NULL));
        }
        puts("P4 incoming prefill cancellation and reuse passed");
        /* Seal a cancelled or exhausted peer inside admission. Both retain
         * their tickets until the outer prompt returns. */
        for (unsigned cancel = 0; cancel < 2; ++cancel) {
            ifn_make_member(m, rows, cancel ? 64 : 4);
            rows[0].cancel_at = cancel ? 4 : 0;
            members.count = 1;
            IFN_CHECK(!batch->create(session, &cfg, members, &b, NULL));
            IFN_CHECK(!batch->prepare(b, NULL));
            ifn_infer_batch_ticket_v1 t[2];
            IFN_CHECK(!refill->begin(b, t, 1, NULL));
            ifn_make_member(m + 1, rows + 1, 2);
            IFN_CHECK(!refill->admit(b, 1, m + 1, t + 1, NULL));
            ifn_result_check(m, 4, cancel ? IFN_CANCELLED : IFN_OK);
            IFN_CHECK(!refill->retire(b, t[0], NULL));
            IFN_CHECK(!refill->step(b, NULL));
            ifn_result_check(m + 1, 2, IFN_OK);
            IFN_CHECK(!batch->close(&b, NULL));
            IFN_CHECK(!api->request_close(&m[0].request, NULL) &&
                      !api->request_close(&m[1].request, NULL));
        }
        puts("P4 peer cancellation and completion passed");
    }
    puts("P4 refill passed");
}
