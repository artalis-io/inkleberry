/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_DEVICE_CUDA_H
#define IFN_DEVICE_CUDA_H
#include "device_backend.h"
#ifdef __cplusplus
extern "C" {
#endif
ifn_device_backend ifn_cuda_device_backend(void);
ifn_completion_backend ifn_cuda_completion_backend(void);
int ifn_cuda_enter(int, ifn_device_scope *);
int ifn_cuda_leave(const ifn_device_scope *);
int ifn_cuda_available(size_t *);
#ifdef __cplusplus
}
#endif
#endif
