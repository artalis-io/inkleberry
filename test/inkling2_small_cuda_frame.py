#!/usr/bin/env python3
"""Check all Small depth boundaries on both GPUs with synthetic rows and no model."""
import argparse
import ctypes as C
import hashlib
from pathlib import Path
import random

from inkling2_small_text import HIDDEN


def resident(lib, frames, weights, query, windows, *, device=False):
    """Feed projections back as synthetic post outputs. Compare partitions bytewise."""
    owner = C.c_void_p()
    create, step, free = lib.ifn_small_frames_create, lib.ifn_small_frames_run, lib.ifn_small_frames_free
    create.argtypes = [C.POINTER(C.c_void_p), C.c_int]
    step.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p,
                     C.c_void_p, C.c_void_p, C.c_int, C.c_bool]
    free.argtypes = [C.c_void_p]
    if device:
        borrow = lib.ifn_small_frames_rows
        borrow.argtypes = [C.c_void_p, C.c_int]
        borrow.restype = C.c_void_p
        copy = C.CDLL("libcudart.so").cudaMemcpy
        copy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
    history = type(frames).from_buffer_copy(frames)
    row_bytes = HIDDEN * C.sizeof(C.c_float)
    data = (C.c_float * (max(windows) * 3 * HIDDEN))()
    digest = hashlib.sha256()
    if create(C.byref(owner), sum(windows)):
        raise AssertionError("Resident allocation failed")
    try:
        if not step(owner, 0, 1, sum(windows), weights, history, data, 0, False):
            raise AssertionError("Accepted window past allocation")
        if device and (borrow(owner, -1) or borrow(owner, 48)):
            raise AssertionError("Invalid layer borrowed rows")
        for layer in range(48):
            tile = borrow(owner, layer) if device else data
            if not tile:
                raise AssertionError("Missing frame storage")
            weights[12] = weights[15] if layer % 6 == 5 else None
            weights[14] = C.addressof(query) if layer else None
            offset = 0
            outputs = [bytearray() for _ in range(4)]
            for count in windows:
                source = C.byref(history, offset * 9 * row_bytes)
                for phase in range(3):
                    if step(owner, layer, offset, count, weights, source, tile, phase, False):
                        raise AssertionError((layer, offset, phase))
                    if phase < 2:
                        branches = 3 if not phase and weights[12] else 1
                        # Only the test reads back the device result.
                        if device and copy(data, tile, count * row_bytes * branches, 2):
                            raise AssertionError("Frame readback failed")
                        for b in range(branches):
                            start = C.addressof(data) + b * count * row_bytes
                            outputs[phase * 3 + b].extend(C.string_at(start, count * row_bytes))
                offset += count
            for output in outputs:
                digest.update(output)
        digest.update(C.string_at(C.addressof(history) + (sum(windows) - 1) * 9 * row_bytes,
                                  9 * row_bytes))
        return digest.digest()
    finally:
        if free(owner):
            raise AssertionError("Resident release failed")


def run(library, check_resident=False, rows=33):
    lib = C.CDLL(str(library.resolve()))
    rng = random.Random(13)
    if not 1 <= rows <= 128 or (check_resident and rows != 33):
        raise ValueError("Invalid frame row count")
    frames = (C.c_float * (rows * 9 * HIDDEN))(*(rng.uniform(-1, 1) for _ in range(rows * 9 * HIDDEN)))
    attention = (C.c_float * (rows * HIDDEN))(*(rng.uniform(-2, 2) for _ in range(rows * HIDDEN)))
    query = (C.c_float * (3 * HIDDEN))(*(rng.uniform(-1, 1) for _ in range(3 * HIDDEN)))
    gain = (C.c_uint16 * HIDDEN)(*(rng.randrange(0x3f00, 0x4000) for _ in range(HIDDEN)))
    weights = (C.c_void_p * 24)()
    for slot in (15, 16, 17, 20):
        weights[slot] = C.addressof(gain)
    weights[19] = C.addressof(query)
    if check_resident:
        reference = resident(lib, frames, weights, query, [33])
        for device, windows in [(False, [31, 2]), (True, [33]), (True, [31, 2])]:
            if reference != resident(lib, frames, weights, query, windows, device=device):
                raise AssertionError(("Frame history depends on transport or split", device, windows))
        print("All 48 resident layers matched across 33 and 31+2 rows")
        return
    compare = lib.ifn_small_frame_shadow
    compare.argtypes = [C.c_size_t, C.POINTER(C.c_void_p), C.c_void_p, C.c_size_t, C.c_void_p]
    for layer in range(48):
        weights[12] = C.addressof(gain) if layer % 6 == 5 else None
        weights[14] = C.addressof(query) if layer else None
        for post in (None, attention):
            if compare(layer, weights, frames, rows, post):
                raise AssertionError((layer, post is not None))
    # Exercise fail-closed comparison with an invalid gain, then recover.
    saved, gain[0] = gain[0], 0x7f80
    if not compare(0, weights, frames, min(rows, 2), attention):
        raise AssertionError("Infinite gain was accepted")
    gain[0] = saved
    if compare(0, weights, frames, min(rows, 2), attention):
        raise AssertionError("Could not resume after rejecting the gain")
    print(f"All 48 layers matched on {rows} rows and recovered after malformed gain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resident", action="store_true")
    mode.add_argument("--rows", type=int, default=33, help="compare 1–128 rows at all 48 layers")
    args = parser.parse_args()
    run(args.library, args.resident, args.rows)
