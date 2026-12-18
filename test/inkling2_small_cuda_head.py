"""Exercise Small's scalar two-device output partition on an idle CUDA pair."""
import ctypes as C
from contextlib import ExitStack
from pathlib import Path
import sys

from inkling2_small_text import HIDDEN, VOCAB, CudaProjections


def check(path):
    with ExitStack() as stack:
        first, second, full = [CudaProjections(path, i, stack) for i in (0, 1, 0)]
        split = first.lib.ifn_small_cuda_split_head
        split.argtypes = [C.c_void_p, *first.lib.ifn_small_cuda_head.argtypes]
        weights = (C.c_uint16 * (VOCAB * HIDDEN))()
        C.memset(weights, 0x3f, C.sizeof(weights))
        for i in range(VOCAB):
            weights[i * HIDDEN] = 0x4000 + i % 128
        vec = (C.c_float * HIDDEN)()
        reference = (C.c_float * VOCAB)()
        result = type(reference)()
        for scale in (1, -3, 0.125):
            vec[0] = scale
            full.head(weights, VOCAB, vec, reference)
            C.memset(result, 0xff, C.sizeof(result))
            first.check(split(first.work, second.work, weights, VOCAB, vec, result))
            if bytes(result) != bytes(reference) or result[0] != 2 * scale:
                raise AssertionError("Split vocabulary projection differs")
        for a, b, n in ((second, first, VOCAB), (first, first, VOCAB),
                        (first, second, VOCAB - 1), (full, second, VOCAB)):
            if not split(a.work, b.work, weights, n, vec, result):
                raise AssertionError("Invalid head accepted")
        for part in (first, second):
            if not part.lib.ifn_small_cuda_head(part.work, weights, VOCAB, vec, result):
                raise AssertionError("Full projection accepted a partial bank")
        first.check(split(first.work, second.work, weights, VOCAB, vec, result))
        if bytes(result) != bytes(reference):
            raise AssertionError("Failed head validation changed state")
    print("Small split head matches full vocabulary, including reuse after errors")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
