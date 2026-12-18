#!/usr/bin/env python3
"""Frozen Small pair visits. Reuse one real bank population per device and format."""
import argparse
import ctypes as C
import json
from pathlib import Path

from inkling2_small_text import CudaProjections, Loader, PIN, Shards, View, checkpoint_identity
from replay_small_stages import account, resident_bytes


class Sources(C.Structure):
    _fields_ = [("parts", (C.c_void_p*4)*384), ("scale", C.c_float*768)]


class Visit(C.Structure):
    _fields_ = [("layer", C.c_int), ("picks", C.c_int*16), ("missing", C.c_uint)]


def sources(loader, layer):
    bank = Sources()
    n = 4608*2304
    expected = [n, n//8, n//2, n//16] if layer < 40 else [2*n, n//16, n, n//32]
    for e in range(384):
        views = (View*2)()
        loader.expert_views(loader.expert_extents(layer, e), views, None)
        if [b for v in views for b in (v.weight_bytes, v.scale_bytes)] != expected:
            raise ValueError("Unexpected checkpoint bank geometry")
        bank.parts[e][:] = [p for v in views for p in (v.weights, v.scales)]
        bank.scale[2*e:2*e+2] = CudaProjections.factors(views)
    return bank


def records(root, sample):
    panel = json.loads((root / "protected/pair8192/interleaved.json").read_text())
    run = panel["runs"][1]
    trace = json.loads((root / "routes1.json").read_text())
    if len(trace["gpus"]) != 2 or len(run["decode_expert_tiers"]) != 2:
        raise ValueError("Expected two independent device traces")
    if panel["generate"] != 128 or len(run["lanes"]) != 8 or panel["tc_interleave"] != "stage-pairs":
        raise ValueError("Expected 127 paired transitions for eight requests")
    result = []
    for gpu, stage in enumerate(trace["gpus"]):
        account(stage, gpu, run["decode_expert_tiers"][gpu], 1016)
        order = sorted((a, pair) for pair, row in enumerate(run["stage_spans"])
                       for _, a, _ in row[gpu::3])
        if [p for _, p in order] != list(range(4))*127:
            raise ValueError("Unexpected stage order")
        size = 0
        # Interleave independent pairs at each layer. Freeze the original
        # miss masks so both executions pay for identical expert transfers.
        for step in sample:
            for j in range(24):
                for pair in range(4):
                    layer, ids, misses = stage["visits"][(step*4+pair)*24+j]
                    mask = sum(1 << ids.index(e) for e in misses)
                    result.append(Visit(layer, (C.c_int*16)(*ids), mask))
                    size += len(misses)*resident_bytes(layer)
        print(f"device={gpu} expected_bytes={size}", flush=True)
    return (Visit*len(result))(*result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "library", "routes"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    identity = checkpoint_identity(args.model)
    if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Checkpoint verification required")
    visits = records(args.routes, [0] if args.smoke else [i+j for i in (0, 62, 123) for j in range(4)])
    replay = C.CDLL(str(args.library.resolve())).ifn_replay_slots
    replay.argtypes = [C.POINTER(Sources), C.POINTER(Visit), C.c_int, C.c_int]
    replay.restype = None
    loader = Loader(Shards(args.model), None)
    with loader.layer_files:
        banks = (Sources*3)(*(sources(loader, layer) for layer in (0, 24, 40)))
        replay(banks, visits, len(visits)//2, 2 if args.smoke else 12)
    if checkpoint_identity(args.model) != identity:
        raise ValueError("Checkpoint changed")
