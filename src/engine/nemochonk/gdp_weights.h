/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_GDP_WEIGHTS_H
#define IFN_NANO_GDP_WEIGHTS_H
#include "device_backend.h"
#include "core/ordered/gdp_types.h"
#include "model/nemochonk/gdp.h"

/* One immutable device span per mixer, owned by the caller. All matrices
 * retain the admitted BF16 bytes. Never instantiate this payload on the stack. */
typedef struct {
    uint16_t q[3072][3072], k[9216][3072], v[4608][3072];
    uint16_t gate[1536][3072], decay[24][3072], beta[72][3072];
    uint16_t out[3072][1536];
} ifn_nano_gdp_matrices;

/* Source must be an admitted binding. On failure discard the entire destination. */
ifn_status ifn_nano_upload_gdp_matrices(const ifn_device_backend *, void *stream,
                                        const ifn_nano_gdp *, ifn_nano_gdp_matrices *,
                                        size_t bytes);
/* Stage one vector at a time into borrowed BF16 device storage. */
ifn_status ifn_nano_upload_gdp_coefficients(const ifn_device_backend *, void *stream,
                                            const ifn_nano_gdp *, uint16_t *scratch,
                                            size_t elements, ifn_gdp_coefficients *);
#endif
