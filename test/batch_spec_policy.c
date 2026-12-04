/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "batch_spec_policy.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    const int32_t cases[][2] = {{10, 11}, {200006, 11}, {10, 200006}};
    for (unsigned c = 0; c < 3; c++)
        for (unsigned temporal = 1; temporal <= 2; temporal++)
            for (unsigned accept = 0; accept < 2; accept++)
                for (unsigned budget = 1; budget <= 3; budget++)
                    for (unsigned cancel = 0; cancel < 2; cancel++) {
                        ifn_spec_result r;
                        assert(ifn_spec_result_plan(200058, 200006, cases[c],
                                                    accept ? cases[c][0] : 42, temporal, budget,
                                                    cancel != 0, &r));
                        unsigned expected = temporal == 2 && accept ? 2 : 1;
                        assert(r.verified == expected);
                        if (!cancel && cases[c][0] == 200006)
                            expected = 1;
                        if (expected > budget)
                            expected = budget;
                        assert(r.emitted == (cancel ? 0 : expected));
                        for (unsigned i = 0; i < r.emitted; i++)
                            assert(r.tokens[i] == cases[c][i]);
                    }
    ifn_spec_result r = {99, 99, {99, 99}};
    const int32_t invalid[] = {-1, 200058}, valid[] = {7, 8};
    assert(!ifn_spec_result_plan(200058, 200006, invalid, 7, 2, 1, false, &r));
    assert(!ifn_spec_result_plan(200058, 200006, valid, 7, 3, 1, false, &r));
    assert(!ifn_spec_result_plan(200058, 200006, valid, 7, 2, 0, false, &r));
    assert(r.verified == 99 && r.emitted == 99);
    const int32_t other_model[] = {18, 3};
    assert(ifn_spec_result_plan(19, 18, other_model, 18, 2, 2, false, &r));
    assert(r.verified == 2 && r.emitted == 1 && r.tokens[0] == 18);
    assert(!ifn_spec_result_plan(0, 0, valid, 7, 2, 1, false, &r));
    puts("speculative publication: accept/reject, EOS, budgets, cancellation and invalid inputs "
         "passed");
    return 0;
}
