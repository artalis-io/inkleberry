/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_GDP_WEIGHTS_H
#define IFN_NANO_GDP_WEIGHTS_H
#include "device_backend.h"
#include "core/ordered/gdp_types.h"
#include "model/nemochonk/gdp.h"

#ifdef IFN_BAND_GDP_CONTROL
#if !defined(IFN_NANO_RESIDENT_GDP) || !defined(IFN_GDP_JOIN_CONTROL) ||                           \
    defined(IFN_MX8_GDP_CONTROL)
#error "Band storage requires the joined resident BF16 image"
#endif
/* Every input group needs 96 words and a raw exception adds 32.
 * Pinned maxima per layer are 6694 for inputs and 4244 for outputs. */
enum {
    IFN_NANO_OUT_GROUPS = 3072 * (1536 / 256),
    IFN_NANO_OUT_WORDS = 96 * IFN_NANO_OUT_GROUPS + 32 * 4352,
    IFN_NANO_GDP_GROUPS = 18528 * (3072 / 256),
    IFN_NANO_GDP_WORDS = 96 * IFN_NANO_GDP_GROUPS + 32 * 8192
};
#endif

/* One immutable device span per mixer, owned by the caller. Only the MXFP8 trial
 * converts the first four projections. Never instantiate this payload on the stack. */
typedef struct {
#ifdef IFN_BAND_GDP_CONTROL
    unsigned index[IFN_NANO_GDP_GROUPS], words[IFN_NANO_GDP_WORDS];
#else
#ifdef IFN_MX8_GDP_CONTROL
    uint8_t packed[18432 * 3072], scales[18432 * (3072 / 32)];
#else
    uint16_t q[3072][3072], k[9216][3072], v[4608][3072];
    uint16_t gate[1536][3072];
#endif
    uint16_t decay[24][3072], beta[72][3072];
#endif
#ifdef IFN_BAND_1536_CONTROL
    unsigned out_index[IFN_NANO_OUT_GROUPS], out_words[IFN_NANO_OUT_WORDS];
#else
    uint16_t out[3072][1536];
#endif
} ifn_nano_gdp_matrices;

#if !defined(IFN_MX8_GDP_CONTROL) && !defined(IFN_BAND_GDP_CONTROL)
/* Source must be an admitted binding. On failure discard the entire destination. */
ifn_status ifn_nano_upload_gdp_matrices(const ifn_device_backend *, void *stream,
                                        const ifn_nano_gdp *, ifn_nano_gdp_matrices *,
                                        size_t bytes);
#endif
/* Stage one vector at a time into borrowed BF16 device storage. */
ifn_status ifn_nano_upload_gdp_coefficients(const ifn_device_backend *, void *stream,
                                            const ifn_nano_gdp *, uint16_t *scratch,
                                            size_t elements, ifn_gdp_coefficients *);
#endif
