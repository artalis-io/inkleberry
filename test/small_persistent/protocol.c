/* SPDX-License-Identifier: Apache-2.0 */
/* CPU schedules through the real v1 table. Only checkpoint and GPU calls
 * are doubled. No numerical or physical retirement claim for this test. */
#include "infer_internal.h"
#include "small/worker.h"
#include <stdio.h>
#include <stdlib.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "%d %s\n", __LINE__, #x);                                              \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

static const ifn_infer_api_v1 *api;
static ifn_infer_request *current, *old;
static size_t steps, retired, emissions, plans;
static size_t extra_device;
static bool fail_drain, interrupt, fail_close, capacity_lost;

typedef struct {
    size_t live;
    bool fail;
    size_t reject;
} ifn_test_allocator;

static void *ifn_test_allocate(void *context, size_t bytes) {
    ifn_test_allocator *a = context;
    if (a->fail || (a->reject && bytes >= a->reject))
        return NULL;
    void *p = malloc(bytes);
    if (p)
        ++a->live;
    return p;
}

static void ifn_test_release(void *context, void *p) {
    ifn_test_allocator *a = context;
    IFN_CHECK(p && a->live);
    --a->live;
    free(p);
}

struct ifn_small_worker {
    int stub;
};

static ifn_small_worker worker;

ifn_status ifn_small_worker_devices(char names[IFN_SMALL_DEVICE_NAMES]) {
    strcpy(names, "mock0,mock1");
    return IFN_OK;
}

ifn_status ifn_small_worker_plan(ifn_small_plan *p) {
    memset(p, 0, sizeof *p);
    ++plans;
    p->peak.device[0] = 10;
    p->peak.device[1] = 12;
    return IFN_OK;
}

ifn_status ifn_small_worker_open(ifn_small_worker **p, const ifn_small_mapped *m,
                                 const ifn_small_plan *plan, const ifn_options *a) {
    IFN_CHECK(plan && plan->peak.device[0] == 10 + extra_device && plan->peak.device[1] == 12);
    (void)m;
    (void)a;
    *p = &worker;
    return capacity_lost ? IFN_LIMIT : IFN_OK;
}

ifn_status ifn_small_worker_close(ifn_small_worker **p) {
    if (!*p)
        return IFN_OK;
    IFN_CHECK(*p == &worker);
    if (fail_close)
        return IFN_GPU_ERROR;
    *p = NULL;
    return IFN_OK;
}

ifn_status ifn_small_worker_step(ifn_small_worker *w, const int32_t *ids, size_t n, int32_t *out,
                                 bool (*cancelled)(void *), void *ctx) {
    IFN_CHECK(w == &worker && n == 1 && ids[0] == 42);
    steps++;
    if (interrupt) {
        uint32_t reply;
        IFN_CHECK(!api->request_cancel(current, &reply, NULL) && reply == IFN_CANCEL_ACCEPTED);
        IFN_CHECK(cancelled(ctx));
        return IFN_CANCELLED;
    }
    *out = 200006;
    return IFN_OK;
}

ifn_status ifn_small_worker_retire(ifn_small_worker *w) {
    IFN_CHECK(w == &worker);
    retired++;
    return fail_drain ? IFN_GPU_ERROR : IFN_OK;
}

static uint32_t ifn_emit(void *ctx, const ifn_infer_event_v1 *ev) {
    (void)ctx;
    IFN_CHECK(!ev->sequence && ev->token_count == 1 && ev->tokens[0] == 200006);
    emissions++;
    uint32_t reply;
    IFN_CHECK(!api->request_cancel(old, &reply, NULL) && reply == IFN_CANCEL_TOO_LATE);
    ifn_infer_progress_v1 p;
    IFN_INFER_INIT(p);
    IFN_CHECK(!api->request_progress(current, &p, NULL) && p.generated_tokens == 1 &&
              !p.cancel_requested);
    return fail_drain ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

#ifdef IFN_SMALL_PAIR_ROWS
#include "protocol_pair.h"
#endif

#ifdef IFN_SMALL_VISION
#include "protocol_vision.h"
#endif

int main(void) {
    const void *t = NULL;
    IFN_CHECK(!ifn_infer_get_api(1, 1, &t));
    api = t;
    ifn_infer_backend_info_v1 b;
    IFN_INFER_INIT(b);
    IFN_CHECK(!api->backend_info(&b, NULL) && b.max_prepared_sessions == 1 &&
              b.max_active_runs == 1);
    IFN_CHECK(!(b.compiled_features & (IFN_INFER_CAP_SPECULATION | IFN_INFER_CAP_PREFIX_CACHE)));
#ifdef IFN_SMALL_VISION
    IFN_CHECK(b.compiled_features & IFN_INFER_CAP_IMAGE_INPUT);
    ifn_check_images();
#else
    IFN_CHECK(!(b.compiled_features & IFN_INFER_CAP_IMAGE_INPUT));
    const void *images = t;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_VISION_API, 1, &images, NULL) == IFN_UNSUPPORTED &&
              !images);
#endif
#ifndef IFN_SMALL_PAIR_ROWS
    const void *ext = t;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &ext, NULL) == IFN_UNSUPPORTED &&
              !ext);
#endif
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    ifn_infer_model *m = NULL;
    mc.required_features = IFN_INFER_CAP_SPECULATION;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_UNSUPPORTED && !m);
    mc.required_features = 0;
    ifn_test_allocator allocator = {.fail = true};
    mc.allocator = (ifn_infer_allocator){&allocator, ifn_test_allocate, ifn_test_release};
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_OUT_OF_MEMORY && !m && !allocator.live);
    allocator.fail = false;
    IFN_CHECK(!api->model_create(&mc, &m, NULL) && allocator.live == 1);
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    ifn_infer_session *s = NULL;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_INFER_NOT_READY && !s);
    m->state = IFN_HANDLE_READY;
    allocator.fail = true;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_OUT_OF_MEMORY && !s);
    IFN_CHECK(allocator.live == 1 && !atomic_load(&m->budget.live));
    allocator.fail = false;
    sc.max_owned_device_bytes = 21;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_LIMIT && !s);
    sc.max_owned_device_bytes = 22;
    IFN_CHECK(!api->session_create(m, &sc, &s, NULL));
    ifn_infer_session *second = NULL;
    IFN_CHECK(api->session_create(m, &sc, &second, NULL) == IFN_BUSY && !second);
    IFN_CHECK(allocator.live == 2 && api->model_close(&m, NULL) == IFN_BUSY && m);
    /* A capacity change after admission fails this session. Closing the
     * partial worker returns ownership for a fresh admission. */
    capacity_lost = true;
    IFN_CHECK(api->session_prepare(s, NULL) == IFN_LIMIT);
    IFN_CHECK(api->session_prepare(s, NULL) == IFN_INFER_INVALID_STATE);
    IFN_CHECK(!api->session_close(&s, NULL) && !s);
    IFN_CHECK(!api->session_close(&s, NULL) && allocator.live == 1 &&
              !atomic_load(&m->budget.live));
    capacity_lost = false;
    IFN_CHECK(!api->session_create(m, &sc, &s, NULL));
    size_t admitted = plans;
    ifn_infer_memory_plan_v1 report;
    IFN_INFER_INIT(report);
    IFN_CHECK(!api->session_plan(s, &report, NULL) && report.peak_owned_device_bytes == 22);
    IFN_CHECK(!api->session_prepare(s, NULL) && plans == admitted);
    IFN_CHECK(!api->session_plan(s, &report, NULL) && report.peak_owned_device_bytes == 22 &&
              plans == admitted);
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    int32_t id = 42;
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = &id;
    in.token_count = 1;
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(c);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.max_output_tokens = 513;
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_INFER_CONTEXT_LIMIT &&
              !current);
    c.max_output_tokens = 2;
    c.top_k = 200059;
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_INVALID_ARGUMENT && !current);
    c.top_k = 200058;
    id = 200058;
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_INVALID_ARGUMENT && !current);
    id = 200057;
    IFN_CHECK(!api->request_create(s, &in, &c, &current, NULL));
    IFN_CHECK(!api->request_close(&current, NULL) && !s->children);
    id = 42;
    c.top_k = 0;
    static int32_t long_prompt[8193];
    in.tokens = long_prompt;
    in.token_count = 8193;
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_INFER_CONTEXT_LIMIT &&
              !current && !s->children);
    in.token_count = 8192;
    IFN_CHECK(!api->request_create(s, &in, &c, &current, NULL));
    IFN_CHECK(!api->request_close(&current, NULL) && !s->children);
    in.tokens = &id;
    in.token_count = 1;
    c.cache_scope = ifn_infer_text("other");
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_UNSUPPORTED && !current);
    c.cache_scope = (ifn_infer_bytes){0};
    c.temperature = 1;
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_UNSUPPORTED && !current);
    c.temperature = 0;
#ifdef IFN_SMALL_PAIR_ROWS
    ifn_check_refill(s, &in, c, false);
    ifn_check_refill(s, &in, c, true);
    IFN_CHECK(!api->session_close(&s, NULL));
    IFN_CHECK(!api->model_close(&m, NULL) && !m && !allocator.live);
    puts("P4 provider protocol passed");
    return 0;
#endif
    IFN_CHECK(!api->request_create(s, &in, &c, &old, NULL));
    uint32_t reply;
    IFN_CHECK(!api->request_cancel(old, &reply, NULL) && reply == IFN_CANCEL_ACCEPTED);
    IFN_CHECK(api->request_run(old, ifn_emit, NULL, NULL) == IFN_CANCELLED && !steps && !retired);
    IFN_CHECK(api->request_run(old, ifn_emit, NULL, NULL) == IFN_INFER_INVALID_STATE && !steps &&
              !retired);
    interrupt = true;
    IFN_CHECK(!api->request_create(s, &in, &c, &current, NULL));
    IFN_CHECK(api->request_run(current, ifn_emit, NULL, NULL) == IFN_CANCELLED && steps == 1 &&
              !retired && !emissions);
    IFN_CHECK(!api->request_close(&current, NULL));
    interrupt = false;
    IFN_CHECK(!api->request_create(s, &in, &c, &current, NULL));
    id = -1;
    IFN_CHECK(!api->request_run(current, ifn_emit, NULL, NULL) && emissions == 1 && retired == 1);
    ifn_infer_result_v1 res;
    IFN_INFER_INIT(res);
    IFN_CHECK(!api->request_result(current, &res, NULL) && res.finish_reason == IFN_FINISH_EOS_V1);
    IFN_CHECK(!api->request_close(&current, NULL));
    id = 42;
    /* Keep a sealed success and an unstarted sibling across a fatal drain. */
    ifn_infer_request *sealed = NULL, *pending = NULL;
    IFN_CHECK(!api->request_create(s, &in, &c, &pending, NULL));
    IFN_CHECK(!api->request_create(s, &in, &c, &sealed, NULL));
    current = sealed;
    IFN_CHECK(!api->request_run(sealed, ifn_emit, NULL, NULL));
    current = NULL;
    fail_drain = true;
    id = 42;
    IFN_CHECK(!api->request_create(s, &in, &c, &current, NULL));
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    IFN_CHECK(api->request_run(current, ifn_emit, NULL, &error) == IFN_GPU_ERROR);
    IFN_CHECK((error.flags & IFN_INFER_ERR_SESSION_POISONED) &&
              (error.flags & IFN_INFER_ERR_OUTPUT_STARTED));
    IFN_CHECK(!api->request_result(current, &res, NULL) &&
              res.finish_reason == IFN_FINISH_ERROR_V1 && res.cancel_requested);
    IFN_CHECK(!api->request_close(&current, NULL));
    IFN_CHECK(api->request_create(s, &in, &c, &current, NULL) == IFN_INFER_NOT_READY);
    size_t before = steps, delivered = emissions;
    IFN_CHECK(api->request_run(pending, ifn_emit, NULL, &error) == IFN_GPU_ERROR);
    IFN_CHECK(!api->request_result(pending, &res, NULL) && res.status == IFN_GPU_ERROR &&
              !res.generated_tokens);
    IFN_CHECK((error.flags & IFN_INFER_ERR_SESSION_POISONED) &&
              !(error.flags & IFN_INFER_ERR_OUTPUT_STARTED));
    IFN_CHECK(api->request_run(pending, ifn_emit, NULL, NULL) == IFN_INFER_NOT_READY);
    IFN_CHECK(!api->request_cancel(pending, &reply, NULL) && reply == IFN_CANCEL_TOO_LATE);
    IFN_CHECK(!api->request_result(sealed, &res, NULL) && res.status == IFN_OK &&
              res.generated_tokens == 1);
    IFN_CHECK(steps == before && emissions == delivered);
    IFN_CHECK(!api->request_close(&pending, NULL));
    IFN_CHECK(!api->request_close(&sealed, NULL));
    IFN_CHECK(!api->request_close(&old, NULL));
    IFN_CHECK(allocator.live == 2);
    uint64_t charge = atomic_load(&m->budget.live);
    fail_close = true;
    IFN_CHECK(api->session_close(&s, &error) == IFN_GPU_ERROR && s &&
              (error.flags & IFN_INFER_ERR_CLEANUP_PENDING));
    IFN_CHECK(api->model_close(&m, NULL) == IFN_BUSY);
    IFN_CHECK(allocator.live == 2 && charge && atomic_load(&m->budget.live) == charge);
    IFN_CHECK(api->session_create(m, &sc, &second, NULL) == IFN_BUSY && !second);
    fail_close = false;
    IFN_CHECK(!api->session_close(&s, NULL));
    IFN_CHECK(!api->session_create(m, &sc, &s, NULL));
    IFN_CHECK(api->session_prepare(s, NULL) == IFN_BUSY);
    IFN_CHECK(!api->session_close(&s, NULL));
    IFN_CHECK(!api->model_close(&m, NULL) && !m && !allocator.live);
    puts("P2 host schedules passed");
}
