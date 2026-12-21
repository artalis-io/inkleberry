/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "../apps/serve/serve_options.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc == 3) {
        const ifn_serve_profile *p = ifn_serve_profile_find(argv[2]);
        if (!p)
            return 2;
        printf("%s %s %s %u %d\n", p->model->alias, p->batch_profile ? p->batch_profile : "-",
               p->mtp_weight_profile ? p->mtp_weight_profile : "-", p->draft_tokens, p->adaptive);
        return 0;
    }
    if (argc != 2)
        return 2;
    ifn_serve_options options;
    ifn_serve_options_defaults(&options);
    if (ifn_serve_options_environment(&options, argv[1]))
        return 2;
    if (ifn_serve_notify("READY=1"))
        return 3;
    printf("valid %u %u %u %u %u %u\n", options.port, options.retained, options.shutdown_ms,
           options.throughput, options.refill, options.prefill_slices);
    return 0;
}
