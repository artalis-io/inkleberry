/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mini_vision.h"
#include "vision_model.h"
#include "ifn_infer_vision.h"
#include <stdio.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision model:%d: %s\n", __LINE__, #x);                                \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct {
    size_t count, bytes;
    bool dump;
} ifn_vision_test_schema;

static ifn_status ifn_vision_test_spec(void *context, const ifn_inkling_spec *s) {
    ifn_vision_test_schema *p = context;
    if (s->dtype != IFN_BF16 || s->source || !s->rank || s->rank > 2)
        return IFN_FORMAT;
    size_t bytes = 2;
    for (uint32_t i = 0; i < s->rank; ++i)
        bytes *= (size_t)s->shape[i];
    if (p->dump) {
        printf("%s{\"name\":\"%s\",\"shape\":[%llu", p->count ? "," : "[", s->name,
               (unsigned long long)s->shape[0]);
        if (s->rank == 2)
            printf(",%llu", (unsigned long long)s->shape[1]);
        fputs("]}", stdout);
    }
    ++p->count;
    p->bytes += bytes;
    return IFN_OK;
}

static ifn_status ifn_vision_test_stop(void *context, const ifn_inkling_spec *s) {
    (void)context;
    (void)s;
    return IFN_CANCELLED;
}

int main(int argc, char **argv) {
    size_t uhd_host = 0, uhd_device = 0;
    IFN_CHECK(ifn_vision_plan_encoder(IFN_MINI_VISION_GEOMETRY, IFN_INFER_VISION_MAX_CELLS,
                                      &uhd_host, &uhd_device) == IFN_OK &&
              uhd_host && uhd_device);
    IFN_CHECK(ifn_vision_plan_encoder(IFN_MINI_VISION_GEOMETRY, IFN_INFER_VISION_MAX_CELLS + 1,
                                      &uhd_host, &uhd_device) == IFN_INVALID_ARGUMENT);
    const ifn_vision_geometry wide = {4608}, zero = {0}, huge = {SIZE_MAX};
    ifn_vision_test_schema alternate = {0};
    IFN_CHECK(ifn_vision_visit_specs(wide, ifn_vision_test_spec, &alternate) == IFN_OK &&
              alternate.count == 422 && alternate.bytes == 655386624);
    size_t host = 0, device = 0;
    IFN_CHECK(ifn_vision_plan_encoder(wide, IFN_INFER_VISION_MAX_CELLS, &host, &device) == IFN_OK);
    IFN_CHECK(host - uhd_host == 2304u * 4096 * 4);
    IFN_CHECK(device - uhd_device == 2304u * (4096 + IFN_INFER_VISION_MAX_CELLS) * 4);
    IFN_CHECK(ifn_vision_plan_encoder(zero, 1, &host, &device) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_vision_plan_encoder(huge, 1, &host, &device) == IFN_LIMIT);
    IFN_CHECK(host - uhd_host == 2304u * 4096 * 4 &&
              device - uhd_device == 2304u * (4096 + IFN_INFER_VISION_MAX_CELLS) * 4);
    ifn_vision_workspace workspace;
    IFN_CHECK(ifn_vision_plan_workspace(wide, 4, 16, &workspace) == IFN_OK &&
              workspace.feature_bytes == 36864);
    IFN_CHECK(ifn_vision_plan_workspace(huge, 4, 16, &workspace) == IFN_LIMIT &&
              workspace.feature_bytes == 36864);
    bool small = argc > 1 && !strcmp(argv[1], "--small");
    if (small) {
        IFN_CHECK(argc >= 3);
        ++argv;
        --argc;
    }
    const ifn_vision_geometry selected = small ? wide : IFN_MINI_VISION_GEOMETRY;
    const ifn_vision_geometry other = small ? IFN_MINI_VISION_GEOMETRY : wide;
    const size_t expected = small ? 655386624 : 636512256;
    if (argc > 1 && strcmp(argv[1], "--schema")) {
        bool invalid = argc == 3 && !strcmp(argv[1], "--invalid");
        const char *path = argv[invalid ? 2 : 1];
        ifn_safetensors *file = NULL;
        IFN_CHECK(ifn_safetensors_open(path, NULL, &file) == IFN_OK);
        ifn_vision_weights weights, before;
        memset(&weights, 0x5a, sizeof weights);
        before = weights;
        ifn_status status = ifn_vision_bind_weights(selected, file, &weights);
        if (invalid) {
            IFN_CHECK(status == IFN_FORMAT);
            IFN_CHECK(!memcmp(&before, &weights, sizeof weights));
        } else {
            IFN_CHECK(status == IFN_OK && weights.bytes == expected);
            before = weights;
            IFN_CHECK(ifn_vision_bind_weights(other, file, &weights) == IFN_FORMAT &&
                      !memcmp(&before, &weights, sizeof weights));
            for (size_t i = 0; i < IFN_VISION_TENSORS; ++i)
                IFN_CHECK(weights.tensors[i] != NULL);
        }
        ifn_safetensors_close(file);
        return 0;
    }
    ifn_vision_test_schema schema = {0, 0, argc == 2};
    IFN_CHECK(ifn_vision_visit_specs(selected, ifn_vision_test_spec, &schema) == IFN_OK);
    IFN_CHECK(schema.count == 422 && schema.bytes == expected);
    if (schema.dump) {
        puts("]");
        return 0;
    }
    IFN_CHECK(ifn_vision_visit_specs(IFN_MINI_VISION_GEOMETRY, NULL, NULL) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_vision_visit_specs(IFN_MINI_VISION_GEOMETRY, ifn_vision_test_stop, NULL) ==
              IFN_CANCELLED);
    IFN_CHECK(ifn_vision_bind_weights(IFN_MINI_VISION_GEOMETRY, NULL, NULL) ==
              IFN_INVALID_ARGUMENT);
    ifn_vision_workspace p, before;
    memset(&p, 0x5a, sizeof p);
    before = p;
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, 0, 16, &p) ==
              IFN_INVALID_ARGUMENT);
    IFN_CHECK(!memcmp(&before, &p, sizeof p));
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, 4, 0, &p) ==
              IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, SIZE_MAX, 16, &p) == IFN_LIMIT);
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, SIZE_MAX / 4 - 1, 16, &p) ==
              IFN_LIMIT);
    IFN_CHECK(!memcmp(&before, &p, sizeof p));
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, 4, 16, &p) == IFN_OK);
    IFN_CHECK(p.positions == 17 && p.query_rows == 16);
    IFN_CHECK(p.hidden_bytes == 139264 && p.qkv_bytes == 104448);
    IFN_CHECK(p.mlp_bytes == 139264 && p.score_bytes == 1088);
    IFN_CHECK(p.merged_bytes == 32768 && p.projector_bytes == 32768 && p.feature_bytes == 18432);
    IFN_CHECK(p.total_bytes == 468224);
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, 4, SIZE_MAX, &p) == IFN_OK);
    IFN_CHECK(p.query_rows == 17 && p.score_bytes == 1156);
    IFN_CHECK(ifn_vision_plan_workspace(IFN_MINI_VISION_GEOMETRY, 2048, 64, &p) == IFN_OK);
    IFN_CHECK(p.positions == 8193 && p.score_bytes == 64 * 8193 * sizeof(float));
    puts("vision: 422-role schema, transactional binding and bounded scratch planning passed");
    return 0;
}
