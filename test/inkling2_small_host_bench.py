#!/usr/bin/env python3
"""Compare Small host projection costs to the cost of staging an expert."""
import argparse
import ctypes as C
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from inkling2_small_text import HIDDEN, Loader, PIN, Shards, View, checkpoint_identity


def run(model, verified, library, rotate):
    identity = checkpoint_identity(model)
    if json.loads(verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Expected the pinned, unchanged checkpoint verification receipt")
    lib = C.CDLL(str(library.resolve()))
    lib.ifn_small_probe_expert.argtypes = [C.POINTER(View)] * 2 + [C.c_void_p] * 2
    lib.ifn_small_host_rows.argtypes = [C.POINTER(View), C.c_void_p, C.c_void_p, C.c_int]
    loader = Loader(Shards(model), None)
    vector = C.c_float * HIDDEN
    x = vector(*(math.sin(i * 0.21) for i in range(HIDDEN)))
    with loader.layer_files:
        for layer in (0, 40):
            loader.layer_index = layer
            banks = []
            for expert in range(32 if rotate else 1):
                views = (View * 2)()
                loader.expert(layer, expert, views)
                reference = vector()
                if lib.ifn_small_probe_expert(C.byref(views[0]), C.byref(views[1]), x, reference):
                    raise RuntimeError("Host reference failed")
                if not all(map(math.isfinite, reference)) or not any(reference):
                    raise ValueError("Invalid reference")
                banks.append((views, bytes(reference)))
            for threads in ((32, 64, 32) if rotate else (8, 16, 32, 64, 32, 16, 8)):
                times = []
                for i in range(-3, 32 if rotate else 10):
                    views, expected = banks[i % len(banks)]
                    y = vector()
                    start = perf_counter_ns()
                    status = lib.ifn_small_host_rows(views, x, y, threads)
                    elapsed = perf_counter_ns() - start
                    if status or bytes(y) != expected:
                        raise RuntimeError("CPU expert mismatch or incorrect team size")
                    if i >= 0:
                        times.append(elapsed)
                print(json.dumps(dict(layer=layer, threads=threads, experts=len(banks),
                                      ns=times, median_ns=median(times))))
    if checkpoint_identity(model) != identity:
        raise RuntimeError("Checkpoint changed during replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotate", action="store_true")
    for name in ("model", "verified", "library"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
