# SPDX-License-Identifier: Apache-2.0
"""Time full scalar attention calls with real Small weights and deterministic inputs."""
import argparse
from contextlib import ExitStack
import ctypes as C
import math
from pathlib import Path
import random
from statistics import median
import time

from inkling2_small_text import CudaAttention, HIDDEN, LAYERS, Loader, Shards


def compare(model, control, candidate, short, temporal=False, quad=False):
    temporal = temporal or quad
    width = 4 if quad else 2
    warm, steps = (width + 1, 2) if short else (16, 100)
    rng = random.Random(23)
    vector = C.c_float * HIDDEN
    inputs = []
    for _ in range(warm + steps):
        rows = [vector(*(rng.uniform(-1, 1) for _ in range(HIDDEN))) for _ in range(3)]
        pointers = [C.addressof(row) for row in rows]
        inputs.append((rows, (C.c_void_p * 3)(*pointers), (C.c_void_p * 3)(*[pointers[0]] * 3)))
    output = vector()
    pair_output = (vector * width)()
    pair_inputs = [type(pair_output)(*(inputs[j][0][i] for j in range(width))) for i in range(3)]
    pair_ptrs = [C.addressof(data) for data in pair_inputs]
    expected = {}
    loader = Loader(Shards(model), None, expert_ram=object())
    with loader.layer_files, ExitStack() as banks:
        weights = [(C.c_void_p * 24)() for _ in range(LAYERS)]
        for layer, view in enumerate(weights):
            loader.layer(layer, view)
        stages = []
        for path in (control, candidate):
            pair = [CudaAttention(path, i, 24 * i, 24 * (i + 1), True) for i in range(2)]
            for stage in pair:
                banks.enter_context(stage.retain_dense(constants=True))
            stages.append(pair)

        for arm in ([0, 1, 1] if short else [0, 1, 0, 1, 0]):
            samples = [[], []]
            with ExitStack() as lanes:
                for stage in stages[arm]:
                    lanes.enter_context(stage.lane(len(inputs), attention_post=True))
                # Exercise a cold scalar call on the peer, two local prompt windows
                # sharing a staged matrix, then scalar reuse across a fresh lane.
                first_prompt = int(short and arm == 1 and not temporal)
                end_prompt = first_prompt + 2
                order = [(pos, layer) for layer in range(LAYERS) for pos in range(end_prompt)]
                order.extend((pos, layer) for pos in range(end_prompt, len(inputs)) for layer in range(LAYERS))
                for pos, layer in order:
                    if temporal and 0 < pos < width:
                        continue
                    _, dynamic, shared = inputs[pos]
                    view = weights[layer]
                    gpu = layer // 24
                    source = dynamic if layer % 6 == 5 else shared
                    start = time.perf_counter_ns()
                    if temporal and pos == 0:
                        ptrs = pair_ptrs if layer % 6 == 5 else [pair_ptrs[0]] * 3
                        stages[arm][gpu].attention_rows(view, (C.c_void_p * 3)(*ptrs), layer, pos, pair_output, width)
                    elif first_prompt <= pos < end_prompt:
                        stages[arm][gpu].attention_rows(view, source, layer, pos, output, 1)
                    else:
                        stages[arm][gpu].attention(view, source, layer, pos, output)
                    elapsed = time.perf_counter_ns() - start
                    if pos >= warm:
                        samples[gpu].append(elapsed)
                    key = (pos, layer)
                    result = pair_output if temporal and pos == 0 else [output]
                    value = b"".join(bytes(row) for row in result)
                    if key not in expected:
                        if any(not all(map(math.isfinite, row)) or not any(row) for row in result):
                            raise AssertionError(f"Invalid control at {key}")
                        expected[key] = value
                    elif expected[key] != value:
                        raise AssertionError(f"Changed output at {key}")
            for gpu, durations in enumerate(samples):
                print(arm, gpu, len(durations), median(durations) / 1000,
                      sorted(durations)[math.ceil(.95 * len(durations)) - 1] / 1000, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--quad", action="store_true")
    compare(**vars(parser.parse_args()))
