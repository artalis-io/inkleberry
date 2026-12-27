/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_ROUTE_TYPES_H
#define IFN_ORDERED_ROUTE_TYPES_H

typedef struct {
    float scores[512], ranks[512], weights[10];
    unsigned ids[10], invalid;
} ifn_route_work;
#endif
