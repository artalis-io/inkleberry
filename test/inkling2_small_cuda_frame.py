#!/usr/bin/env python3
"""Check all Small depth boundaries on both GPUs with synthetic rows and no model."""
import argparse
import ctypes as C
from pathlib import Path
import random

from inkling2_small_text import HIDDEN


def run(library):
    compare = C.CDLL(str(library.resolve())).ifn_small_frame_shadow
    compare.argtypes = [C.c_size_t, C.POINTER(C.c_void_p), C.c_void_p, C.c_size_t, C.c_void_p]
    rng = random.Random(13)
    rows = 33
    frames = (C.c_float * (rows * 9 * HIDDEN))(*(rng.uniform(-1, 1) for _ in range(rows * 9 * HIDDEN)))
    attention = (C.c_float * (rows * HIDDEN))(*(rng.uniform(-2, 2) for _ in range(rows * HIDDEN)))
    query = (C.c_float * (3 * HIDDEN))(*(rng.uniform(-1, 1) for _ in range(3 * HIDDEN)))
    gain = (C.c_uint16 * HIDDEN)(*(rng.randrange(0x3f00, 0x4000) for _ in range(HIDDEN)))
    weights = (C.c_void_p * 24)()
    for slot in (15, 16, 17, 20):
        weights[slot] = C.addressof(gain)
    weights[19] = C.addressof(query)
    for layer in range(48):
        weights[12] = C.addressof(gain) if layer % 6 == 5 else None
        weights[14] = C.addressof(query) if layer else None
        for post in (None, attention):
            if compare(layer, weights, frames, rows, post):
                raise AssertionError((layer, post is not None))
    # Exercise fail-closed comparison with an invalid gain, then recover.
    saved, gain[0] = gain[0], 0x7f80
    if not compare(0, weights, frames, 2, attention):
        raise AssertionError("Infinite gain was accepted")
    gain[0] = saved
    if compare(0, weights, frames, 2, attention):
        raise AssertionError("Could not resume after rejecting the gain")
    print("All 48 layers matched on partial warps and recovered after malformed gain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    run(parser.parse_args().library)
