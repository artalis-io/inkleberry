/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_SCALED_STEP_H
#define IFN_NANO_SCALED_STEP_H
#include "history.h"
#include "model/nemochonk/text.h"

/* Reusable single-matrix device staging for the admitted text profile.
 * The largest projection has 12288 x 3072 elements, in either orientation.
 * Allocate once via the session backend. Never instantiate on the stack. */
typedef struct {
    uint16_t source[12288 * 3072];
    float divisors[12288 * 3072 / 32];
    uint8_t packed[12288 * 3072], scales[12288 * 3072 / 32];
    float input[12288];
    uint8_t activation_scales[12288 / 32];
    unsigned invalid;
    float curve[0x7f80];
} ifn_nano_scaled_scratch;

#ifdef IFN_NANO_ALL_WEIGHTS
/* Pinned row-major shape. The scale bytes immediately follow packed data. */
ifn_status ifn_nano_prepare_scaled(ifn_nano_device_history *, const ifn_nano_scaled *, size_t cols,
                                   size_t rows, ifn_nano_scaled_scratch *, uint8_t *,
                                   size_t capacity, unsigned *);
ifn_status ifn_nano_apply_scaled(ifn_nano_device_history *, const uint8_t *, size_t capacity,
                                 const float *, size_t cols, float *, size_t rows,
                                 ifn_nano_scaled_scratch *);
#endif

/* Borrow the admitted matrix, disjoint device spans and a host status
 * word until sync. Caller checks numerical results before publication. */
ifn_status ifn_nano_device_scaled(ifn_nano_device_history *, const ifn_nano_scaled *,
                                  const float *x, size_t cols, float *y, size_t rows,
                                  ifn_nano_scaled_scratch *, unsigned *host_invalid);

typedef struct {
    float hidden[12288], shared[3072];
} ifn_nano_dense_scratch;

/* Call once before dense/shared execution. The curve matches the host
 * libm profile at every representable nonnegative BF16 W1 output. */
ifn_status ifn_nano_prepare_curve(const ifn_device_backend *, void *stream,
                                  ifn_nano_scaled_scratch *);

#ifdef IFN_NANO_RESIDENT_FEED
/* Device offsets are assigned from validated W1/W2 sizes in block order. */
#define IFN_NANO_FEED_BYTES ((size_t)2 * (4 * 3 + 28) * 4096 * 3072 / 32 * 33)

typedef struct {
    const uint8_t *pair[72];
} ifn_nano_feed_bank;

ifn_status ifn_nano_prepare_feed(ifn_nano_device_history *, const ifn_nano_text *,
                                 ifn_nano_scaled_scratch *, uint8_t *, size_t, ifn_nano_feed_bank *,
                                 unsigned *);
#ifdef IFN_MX8_WRITE_CONTROL
/* Borrow the prepared down projection until the joined residual write. */
typedef struct {
    const uint8_t *weights;
    unsigned width;
} ifn_nano_output_matrix;

ifn_status ifn_nano_feed_up(ifn_nano_device_history *, const ifn_nano_block *, const float *,
                            ifn_nano_dense_scratch *, ifn_nano_scaled_scratch *,
                            const ifn_nano_feed_bank *, ifn_nano_output_matrix *);
ifn_status ifn_nano_project_write(ifn_nano_device_history *, const ifn_nano_output_matrix *,
                                  const float *, float *, ifn_nano_scaled_scratch *, const float *,
                                  const float *, const float *,
#ifdef IFN_FINITE_WRITE_CONTROL
                                  unsigned *invalid,
#endif
                                  float *);
#else
ifn_status ifn_nano_device_feed_pair(ifn_nano_device_history *, const ifn_nano_block *,
                                     const float *, ifn_nano_dense_scratch *,
                                     ifn_nano_scaled_scratch *, const ifn_nano_feed_bank *);
#endif
#else
ifn_status ifn_nano_device_dense(ifn_nano_device_history *, const ifn_nano_block *,
                                 const float *input, ifn_nano_dense_scratch *,
                                 ifn_nano_scaled_scratch *, unsigned *host_invalid);
#endif
#endif
