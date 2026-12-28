/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_EXTENSION_H
#define IFN_NANO_EXTENSION_H
#include "infer_handles.h"

/* One required private V1 record. Copy only its known prefix, including
 * when the payload or outer element is not naturally aligned. */
static inline ifn_status ifn_nano_extension(ifn_infer_array a, uint64_t id, void *out,
                                            size_t bytes) {
    if (!out || bytes < sizeof(ifn_infer_in))
        return IFN_INVALID_ARGUMENT;
    if (a.reserved || !a.count || !a.data || a.stride < sizeof(ifn_infer_extension_v1))
        return IFN_INVALID_ARGUMENT;
    if (a.count != 1)
        return IFN_UNSUPPORTED;
    ifn_infer_extension_v1 ext;
    memcpy(&ext, a.data, sizeof ext);
    if (ext.hdr.struct_size > a.stride)
        return IFN_INVALID_ARGUMENT;
    ifn_status rc = ifn_infer_input(a.data, sizeof ext);
    if (rc)
        return rc;
    if (ext.id != id || ext.version != 1)
        return IFN_UNSUPPORTED;
    if (!ext.payload || ext.payload_bytes < bytes || ext.payload_bytes > IFN_INFER_RECORD_MAX_BYTES)
        return IFN_INVALID_ARGUMENT;
    ifn_infer_in header;
    memcpy(&header, ext.payload, sizeof header);
    if (header.struct_size > ext.payload_bytes)
        return IFN_INVALID_ARGUMENT;
    rc = ifn_infer_input(ext.payload, bytes);
    if (rc)
        return rc;
    memcpy(out, ext.payload, bytes);
    return IFN_OK;
}
#endif
