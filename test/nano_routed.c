/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/routed.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int ifn_trial(ifn_safetensors *file, ifn_nano_routed *work) {
    float logits[512] = {0}, x[768] = {0};
    ifn_tensor_binding bias;
    uint64_t width = 512;
    if (ifn_tensor_bind(&file, 1, "layers.5.router_biases", IFN_F32, 1, &width, &bias))
        return 1;
    logits[0] = NAN;
    if (ifn_nano_route(logits, bias.data, work) != IFN_FORMAT)
        return 1;
    logits[0] = 1;
    logits[511] = -1;
    if (ifn_nano_route(logits, bias.data, work))
        return 1;
    ifn_nano_expert views[10];
    if (ifn_nano_bind_expert(&file, 1, 6, 0, views) != IFN_INVALID_ARGUMENT ||
        ifn_nano_bind_expert(&file, 1, 5, 512, views) != IFN_INVALID_ARGUMENT)
        return 1;
    for (size_t j = 0; j < 10; j++)
        if (ifn_nano_bind_expert(&file, 1, 5, work->chosen[j], views + j))
            return 1;
    x[0] = 1;
    x[33] = 0.5f;
    size_t id = views[0].id;
    views[0].id = views[1].id;
    if (ifn_nano_reduce(views, x, work) != IFN_FORMAT)
        return 1;
    views[0].id = id;
    if (ifn_nano_reduce(views, x, work))
        return 1;
    for (size_t j = 0; j < 10; j++)
        printf("%zu %.9g %.9g\n", work->chosen[j], work->weights[j], work->individual[j][0]);
    printf("%.9g\n", work->sum[0]);
    return 0;
}

int main(int argc, char **argv) {
    ifn_safetensors *file = NULL;
    ifn_nano_routed *work = malloc(sizeof *work);
    int failed =
        argc != 2 || !work || ifn_safetensors_open(argv[1], NULL, &file) || ifn_trial(file, work);
    ifn_safetensors_close(file);
    free(work);
    return failed;
}
