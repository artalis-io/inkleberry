#!/usr/bin/env python3
"""Independent FP64 diagnostics for the two synthetic scalar/grouped fixtures.

Run under run_cuda_smoke.py. NumPy is only used by this research probe.
No acceptance thresholds are inferred from the samples.
"""
import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np

from inkling2_small_cuda_state import equal_score_weights
from inkling2_small_text import (CudaAttention, CudaProjections, DeviceExperts, EXPERTS, HIDDEN,
                                 PADDED_VOCAB, PIN, ResidentWeights, Route, Shards, TOP_K, VOCAB,
                                 checkpoint_identity)


def ordered(x):
    bits = np.asarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(bits < 0, -(1 << 31) - bits, bits)


def errors(actual, reference):
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("Invalid comparison")
    absolute = abs(actual.astype(np.float64) - reference)
    valid = reference != 0
    relative = np.divide(absolute, abs(reference), where=valid, out=np.zeros_like(absolute))
    ulps = abs(ordered(actual) - ordered(reference))
    result = dict(count=int(actual.size), nonzero_reference=int(valid.sum()),
                  zero_reference_misses=int((~valid & (absolute != 0)).sum()))
    for name, array in [('absolute', absolute), ('relative', relative), ('ulp32', ulps)]:
        row, col = np.unravel_index(array.argmax(), array.shape)
        sample = array[valid] if name == 'relative' else array.ravel()
        result[name] = dict(p50_p95_p99_max=np.percentile(sample, [50, 95, 99, 100]).tolist(),
                            worst=[int(row), int(col), float(actual[row, col]), float(reference[row, col])])
    return result


def attention(library):
    weights = equal_score_weights()
    signs = [1, -1, 1, 1, -1, -1, 1, -1, 1] * 4 + [-1, 1, 1, -1] * 16 + [1]
    widths = (8, 1, 7, 2, 6, 3, 5, 4, 16, 17, 32)
    assert sum(widths) == len(signs)
    # Zero taps, one nonzero projection per value channel, RMS, uniform
    # scores with one sink and sigmoid(0). Only output channel 0 survives.
    ref = np.cumsum(signs, dtype=np.float64) / (2 * (np.arange(len(signs)) + 2) * np.sqrt(1 + 5e-6))
    stage = CudaAttention(library, 0)
    vector = C.c_float * HIDDEN

    def execute(grouped):
        observed = []
        with stage.lane(len(signs)):
            for count in widths if grouped else [1] * len(signs):
                source, out = (vector * count)(), (vector * count)()
                for i, x in enumerate(source):
                    x[0] = signs[len(observed) + i]
                inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
                if grouped:
                    stage.attention_rows(weights, inputs, 0, len(observed), out, count)
                else:
                    stage.attention(weights, inputs, 0, len(observed), out)
                assert not np.any(np.ctypeslib.as_array(out)[:, 1:])
                observed.extend(x[0] for x in out)
        return np.array(observed)[:, None]

    scalar, grouped = execute(False), execute(True)
    # The final dense product rounds its operand to BF16 for tiles >= 16.
    bits = scalar.astype(np.float32).view(np.uint32)
    rounded = ((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    return ref[:, None], scalar, grouped, dict(
        first_36_equal=bool(np.array_equal(scalar[:36], grouped[:36])),
        bf16_matches=int(np.sum(rounded[36:] == grouped[36:])), wide_count=len(signs)-36)


def planes(x):
    """FP64 simulation of four block-scaled planes with a single repeated peak."""
    e4 = [i / 512 if i < 8 else (1 + i % 8 / 8) * 2.0**(i // 8 - 7) for i in range(127)]
    e2 = [0, .5, 1, 1.5, 2, 3, 4, 6]

    def nearest(y, levels):
        index = min(range(len(levels)), key=lambda i: (abs(abs(y) - levels[i]), i % 2))
        return np.copysign(levels[index], y)

    residual = float(x)
    for gain in (16, 128, 1024, 8192):
        scale = nearest(residual * gain / 6, e4)
        if scale:
            residual -= nearest(residual * gain / scale, e2) * scale / gain
    return x - residual


def expert_reference(packed):
    # Each row has one nonzero input in columns 0..10. Both interleaved
    # up rows read E2M1 1.0, E4M3 1.0 and the actual FP32 outer scale.
    # Down rows alternate E2M1 1.0 and 1.5 across 2304 equal channels.
    x = np.arange(1, 130, dtype=np.float64)
    scale = float(C.c_float(.001).value)
    g = (np.array(list(map(planes, x))) if packed else x) * scale
    h = 4 * np.tanh(g / 4) / (1 + np.exp(-g)) * (25 * np.tanh(g / 25))
    if packed:
        h = np.array(list(map(planes, h)))
    return h[:, None] * (HIDDEN // 2) * scale * np.array([[1., 1.5]])


def expert(library):
    with ExitStack() as cleanup:
        device = CudaProjections(library, 0, cleanup)
        DeviceExperts(device, 0, 0, cleanup, device_route=True, prompt_reuse=4)
        lib, work = device.lib, device.work
        size = HIDDEN * HIDDEN // 2

        def upload(data):
            ptr = C.c_void_p()
            device.check(lib.ifn_small_cuda_cache_upload(
                0, (C.c_void_p * 1)(data.ctypes.data), (C.c_size_t * 1)(data.nbytes), 1, C.byref(ptr)))
            cleanup.callback(device.free_router, ptr)
            return ptr

        w = np.full((2 * HIDDEN, HIDDEN // 4), 0x22, np.uint8)
        w[1::2] = 0x33
        values, scales, zero = upload(w), upload(np.full(size, 0x38, np.uint8)), upload(np.zeros(size, np.uint8))
        descriptors = [ResidentWeights(p, scales, p, scales, .001, .001, 1) for p in (values, zero)]
        router = np.zeros((EXPERTS, HIDDEN), np.uint16)
        router[np.arange(88), np.arange(88) // TOP_K] = 0x3f80
        address = device.router_address(2, router.ctypes.data)
        vector = C.c_float * HIDDEN
        bias = (C.c_float * EXPERTS)()
        probes, scalar, grouped = [(vector * 129)() for _ in range(3)]
        routes = (Route * 129)()

        def populate(enable):
            for i in range(88):
                descriptor = descriptors[int(i % TOP_K != 0)]
                device.check(lib.ifn_small_cuda_route_update(work, 0, i, C.byref(descriptor) if enable else None))

        populate(True)
        for i, x in enumerate(probes):
            x[i % 11] = i + 1
            r = Route()
            device.check(lib.ifn_small_cuda_route_group(work, 0, address, bias, x, C.byref(r), None, scalar[i]))
            assert list(r.ids) == list(range(i % 11 * 8, i % 11 * 8 + 8))
        populate(False)
        begin = lib.ifn_small_cuda_prompt_overlap
        begin.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(Route), C.c_int]
        project = lib.ifn_small_cuda_prompt_project
        project.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_void_p, C.c_int]
        order = (C.c_int * (129 * TOP_K))(*range(129 * TOP_K))
        device.check(begin(work, 0, address, bias, probes, routes, 129))
        populate(True)
        device.check(project(work, 0, order, grouped, 129))
        for i, r in enumerate(routes):
            assert list(r.ids) == list(range(i % 11 * 8, i % 11 * 8 + 8))
        populate(False)

        def compress(rows):
            data = np.ctypeslib.as_array(rows)
            assert np.array_equal(data, np.tile(data[:, :2], (1, HIDDEN // 2)))
            return data[:, :2].astype(np.float64)

        actual = compress(grouped)
        return expert_reference(False), compress(scalar), actual, dict(
            sha256=hashlib.sha256(bytes(grouped)).hexdigest(),
            plane_model=errors(actual, expert_reference(True)))


def downstream(shards, baseline, cases):
    """Project the same perturbation through pinned weights. No autoregressive rollout."""
    def tensor(key, shape, dtype="BF16"):
        path, offset, _ = shards.extent(key, dtype, shape)
        return np.memmap(path, mode='r', dtype='<f4' if dtype == 'F32' else '<u2', offset=offset, shape=shape)

    def decode(x):
        return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    # Every fixture vector lies in this three-dimensional span. Preproject
    # the basis in blocks so no full-vocabulary FP64 weight copy is needed.
    basis = np.zeros((HIDDEN, 4))
    basis[:, 0] = baseline
    basis[0, 1] = 1
    basis[::2, 2] = basis[1::2, 3] = 1

    def project(key, rows, gain):
        weights = tensor(key, (rows, HIDDEN))
        scaled = basis * decode(tensor(gain, (HIDDEN,)))[:, None]
        out = np.empty((rows, 4))
        for i in range(0, rows, 1024):
            out[i:i+1024] = decode(weights[i:i+1024]) @ scaled
        return out

    router = project("layers.1.mlp.gate.weight", EXPERTS, "layers.1.mlp_norm.weight")
    bias = tensor("layers.1.mlp.gate.bias", (EXPERTS,), "F32")
    head = project("unembed.weight", PADDED_VOCAB, "norm.weight")[:VOCAB]

    def readout(row):
        x = np.zeros(4)
        x[0] = 1
        if len(row) == 1:
            x[1] = row[0]
        else:
            x[2:] = row
        hidden = basis @ x
        scaled = x / np.sqrt(np.mean(hidden**2) + 1e-6)
        scores = router @ scaled
        ranks = 1 / (1 + np.exp(-scores)) + bias
        return head @ scaled, np.argsort(-ranks, kind='stable')[:TOP_K], scores

    def compare(ref, observed):
        logits, selections, predictions, ordered_changes, route = [], [], [], [], []
        for i, (a, b) in enumerate(zip(ref, observed, strict=True)):
            expected, ids, scores = readout(a)
            actual, chosen, raw = readout(b)
            logits.append(float(abs(expected - actual).max()))
            route.append(float(abs(scores - raw).max()))
            if set(ids) != set(chosen):
                selections.append(i)
            if not np.array_equal(ids, chosen):
                ordered_changes.append(i)
            if expected.argmax() != actual.argmax():
                predictions.append([i, int(expected.argmax()), int(actual.argmax())])
        return dict(logit_max=max(logits), router_max=max(route), changed_sets=selections,
                    changed_order=ordered_changes, changed_predictions=predictions)

    return {name: dict(scalar=compare(ref, scalar), grouped=compare(ref, grouped))
            for name, (ref, scalar, grouped, _) in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "receipt", "residual"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    identity = checkpoint_identity(args.model)
    receipt = json.loads(args.receipt.read_text())
    if receipt['files'] != identity or receipt['sha256'] != PIN['sha256']:
        raise ValueError("Unverified checkpoint")
    baseline = np.fromfile(args.residual, '<f4')
    if baseline.shape != (HIDDEN,) or not np.isfinite(baseline).all():
        raise ValueError("Expected one finite layer residual")
    cases = dict(attention=attention(args.library), expert=expert(args.library))
    report = dict(revision=PIN["revision"], library=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                  residual=hashlib.sha256(args.residual.read_bytes()).hexdigest())
    for name, (ref, scalar, grouped, evidence) in cases.items():
        report[name] = dict(scalar=errors(scalar, ref), grouped=errors(grouped, ref), evidence=evidence)
    report["sensitivity"] = downstream(Shards(args.model), baseline, cases)
    if checkpoint_identity(args.model) != identity:
        raise RuntimeError("Checkpoint changed during probe")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
