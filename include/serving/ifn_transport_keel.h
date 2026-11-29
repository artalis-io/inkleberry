/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TRANSPORT_KEEL_H
#define IFN_TRANSPORT_KEEL_H
#include <serving/ifn_transport.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Composition-root factory only. All runtime interactions use the generic table. */
const ifn_transport_api_v1 *ifn_transport_keel_api(void);
#ifdef __cplusplus
}
#endif
#endif
