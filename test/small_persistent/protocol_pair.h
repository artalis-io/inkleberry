/* SPDX-License-Identifier: Apache-2.0 */
/* CPU-only failure schedules through the provider's installed tables. */
static bool fail_admission;
static ifn_infer_request *cancel_admission;
static unsigned attached, peer_calls;

ifn_status ifn_small_worker_admit(ifn_small_worker *w, unsigned i, const int32_t *ids, size_t n,
                                  size_t count, int32_t *id, const ifn_small_peer_sink *sink,
                                  bool (*cancelled)(void *), void *context) {
    IFN_CHECK(w == &worker && i < 2 && !(attached & (1u << i)) && n == 1 && ids[0] == 42 &&
              count == 2);
    IFN_CHECK(cancelled && !cancelled(context));
    if (cancel_admission) {
        uint32_t reply;
        IFN_CHECK(!api->request_cancel(cancel_admission, &reply, NULL));
        IFN_CHECK(reply == IFN_CANCEL_ACCEPTED && cancelled(context));
        return IFN_CANCELLED;
    }
    if (sink) {
        ++peer_calls;
        IFN_CHECK(sink->ready(sink->context));
        sink->emit(sink->context, 200006);
        IFN_CHECK(!sink->ready(sink->context));
    }
    if (fail_admission)
        return IFN_GPU_ERROR;
    attached |= 1u << i;
    *id = 42;
    return IFN_OK;
}

ifn_status ifn_small_worker_tick(ifn_small_worker *w, unsigned mask, int32_t ids[2]) {
    IFN_CHECK(w == &worker && mask && (mask & attached) == mask);
    ids[0] = ids[1] = 200006;
    return IFN_OK;
}

ifn_status ifn_small_worker_drop(ifn_small_worker *w, unsigned i) {
    IFN_CHECK(w == &worker && i < 2 && (attached & (1u << i)));
    attached &= ~(1u << i);
    return IFN_OK;
}

static void ifn_check_refill(ifn_infer_session *s, ifn_infer_input_v1 *in,
                             ifn_infer_request_config_v1 cfg, bool fail) {
    const void *t = NULL;
    IFN_CHECK(!api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &t, NULL));
    const ifn_infer_batch_api_v1 *a = t;
    IFN_CHECK(!api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &t, NULL));
    const ifn_infer_batch_refill_api_v1 *f = t;
    cfg.output_kind = IFN_OUTPUT_DISCARD;
    ifn_infer_batch_config_v1 c;
    IFN_INFER_INIT(c);
    IFN_CHECK(!a->defaults(&c, NULL));
    ifn_infer_batch_member_v1 m[2];
    for (unsigned i = 0; i < 2; ++i) {
        IFN_INFER_INIT(m[i]);
        IFN_CHECK(!api->request_create(s, in, &cfg, &m[i].request, NULL));
    }
    ifn_infer_array list = {m, 2, sizeof *m, 0};
    ifn_infer_batch *b = NULL;
    c.max_additional_owned_host_bytes = 1;
    IFN_CHECK(a->create(s, &c, list, &b, NULL) == IFN_LIMIT && !b);
    c.max_additional_owned_host_bytes = UINT64_MAX;
    IFN_CHECK(!a->create(s, &c, list, &b, NULL));
    IFN_CHECK(api->request_run(m[0].request, NULL, NULL, NULL) == IFN_BUSY);
    IFN_CHECK(!a->prepare(b, NULL));
    uint32_t reply;
    IFN_CHECK(!api->request_cancel(m[1].request, &reply, NULL));
    ifn_infer_batch_ticket_v1 tickets[2], fresh;
    IFN_CHECK(f->begin(b, tickets, 1, NULL) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(!f->begin(b, tickets, 2, NULL) && attached == 1);
    IFN_CHECK(a->run(b, NULL) == IFN_INFER_INVALID_STATE);
    if (!fail)
        IFN_CHECK(!f->step(b, NULL));
    IFN_CHECK(!f->retire(b, tickets[1], NULL));
    IFN_CHECK(!api->request_close(&m[1].request, NULL));
    IFN_CHECK(!api->request_create(s, in, &cfg, &m[1].request, NULL));
    /* Cancellation after admission starts consumes the public generation but
     * leaves the destination vacant for the next native admission. */
    cancel_admission = m[1].request;
    IFN_CHECK(!f->admit(b, 1, m + 1, &fresh, NULL) && fresh.generation == 2 && attached == 1);
    cancel_admission = NULL;
    ifn_infer_result_v1 cancelled;
    IFN_INFER_INIT(cancelled);
    IFN_CHECK(!api->request_result(m[1].request, &cancelled, NULL) &&
              cancelled.status == IFN_CANCELLED && !cancelled.generated_tokens);
    IFN_CHECK(api->request_close(&m[1].request, NULL) == IFN_BUSY);
    IFN_CHECK(!f->retire(b, fresh, NULL) && attached == 1);
    tickets[1] = fresh;
    IFN_CHECK(!api->request_close(&m[1].request, NULL));
    IFN_CHECK(!api->request_create(s, in, &cfg, &m[1].request, NULL));
    fail_admission = fail;
    IFN_CHECK(f->admit(b, 0, m + 1, &fresh, NULL) == IFN_BUSY && !fresh.generation);
    IFN_CHECK(f->admit(b, 1, m + 1, &fresh, NULL) == (fail ? IFN_GPU_ERROR : IFN_OK));
    IFN_CHECK(fresh.generation == 3 && fresh.slot == 1);
    IFN_CHECK(f->retire(b, tickets[1], NULL) == IFN_INFER_INVALID_STATE);
    if (fail) {
        fail_close = true;
        IFN_CHECK(a->close(&b, NULL) == IFN_GPU_ERROR && b);
        IFN_CHECK(api->request_close(&m[1].request, NULL) == IFN_BUSY);
        fail_close = false;
    }
    IFN_CHECK(!a->close(&b, NULL) && !b);
    ifn_infer_result_v1 res;
    IFN_INFER_INIT(res);
    IFN_CHECK(!api->request_result(m[0].request, &res, NULL) && !res.status &&
              res.generated_tokens == 2);
    IFN_CHECK(!api->request_result(m[1].request, &res, NULL) &&
              res.status == (fail ? IFN_GPU_ERROR : IFN_CANCELLED));
    IFN_CHECK(!api->request_close(&m[0].request, NULL) && !api->request_close(&m[1].request, NULL));
    IFN_CHECK(fail || !attached);
    if (fail)
        return;

    /* Only the opt-in ticketed begin may advance the first member during
     * second admission. One-shot execution keeps its immutable schedule. */
    for (unsigned ticketed = 0; ticketed < 2; ++ticketed) {
        for (unsigned i = 0; i < 2; ++i)
            IFN_CHECK(!api->request_create(s, in, &cfg, &m[i].request, NULL));
        IFN_CHECK(!a->create(s, &c, list, &b, NULL) && !a->prepare(b, NULL));
        peer_calls = 0;
        if (ticketed) {
            IFN_CHECK(!f->begin(b, tickets, 2, NULL));
#ifdef IFN_SMALL_INTERLEAVE_START
            IFN_CHECK(peer_calls == 1);
#else
            IFN_CHECK(!peer_calls);
#endif
            IFN_CHECK(!f->step(b, NULL));
        } else {
            IFN_CHECK(!a->run(b, NULL) && !peer_calls);
        }
        IFN_CHECK(!a->close(&b, NULL) && !attached);
        for (unsigned i = 0; i < 2; ++i) {
            IFN_INFER_INIT(res);
            IFN_CHECK(!api->request_result(m[i].request, &res, NULL) && !res.status &&
                      res.generated_tokens == 2);
            IFN_CHECK(!api->request_close(&m[i].request, NULL));
        }
    }
}
