#!/usr/bin/env python3
"""Private operator fixture for the Small NVFP4 experiment. Requires NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_reference import EXPERTS, HIDDEN, PROVENANCE, TOP_K

FP4 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
E4M3 = np.array([(i % 8 + (8 if i >= 8 else 0)) * 2.**(max(1, i//8)-10) for i in range(127)])


def nearest(values, table):
    hi = np.searchsorted(table, values).clip(1, len(table)-1)
    midpoint = (table[hi] + table[hi-1]) * .5
    return table[hi - ((values < midpoint) | ((values == midpoint) & (hi % 2 == 1)))]


def quantized(x, parts):
    residual = x.copy()
    result = np.zeros_like(x)
    for j in range(parts):
        blocks = residual.reshape(-1, 16)
        outer = 16 * 8**j
        scale = nearest(np.abs(blocks).max(axis=1, keepdims=True) * np.float32(outer/6), E4M3)
        gain = np.divide(outer, scale, out=np.zeros_like(scale), where=scale > 0).astype(np.float32)
        decoded = np.copysign(nearest(np.abs(blocks)*gain, FP4)*scale/outer, blocks)
        result += decoded.reshape(x.shape)
        residual -= decoded.reshape(x.shape)
    return result


def inputs(directory, layer, n, rank=1):
    report = json.loads((directory / "generation.json").read_text())
    if any(report.get(k) != v for k, v in PROVENANCE.items()):
        raise ValueError("Unpinned input")
    xs, routes = [], []
    with (directory / "experts.bin").open("rb") as stream:
        while stream.tell() < (directory / "experts.bin").stat().st_size:
            l, count = map(int, np.fromfile(stream, "<u4", 2))
            if not 0 < count <= 8192:
                raise ValueError("Invalid trace packet")
            if l == layer:
                xs.append(np.fromfile(stream, "<f4", count*HIDDEN).reshape(count, HIDDEN))
                routes.append(np.fromfile(stream, "<i4", count*16).reshape(count, 16)[:, :TOP_K])
                stream.seek(count*HIDDEN*4, 1)
            else:
                stream.seek(count*(2*HIDDEN+16)*4, 1)
    picks = np.concatenate(routes)
    if (len(picks) != len(report["prompts"][0]) or picks.min() < 0 or picks.max() >= EXPERTS
            or np.any(np.diff(picks, axis=1) <= 0)):
        raise ValueError("Invalid expert trace")
    counts = np.bincount(picks.ravel(), minlength=EXPERTS)
    expert = int(np.argsort(-counts, kind="stable")[rank-1])
    x = np.concatenate(xs)[(picks == expert).any(axis=1)][:n].copy()
    if len(x) != n:
        raise ValueError("Not enough actual rows")
    return expert, x


def projection(root, layer, expert, bank):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(suffix, dtype, shape):
        key = f"model.llm.layers.{layer}.mlp.experts.{bank}_weight{suffix}"
        with (root / index[key]).open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            info = json.loads(f.read(length))[key]
            start, end = info["data_offsets"]
            if info["dtype"] != dtype or info["shape"] != shape:
                raise ValueError("Unexpected tensor layout")
            stride = (end-start)//shape[0]
            f.seek(8+length+start+(expert if shape[0] > 1 else 0)*stride)
            raw = f.read(stride)
            if len(raw) != stride or end-start != shape[0]*stride:
                raise ValueError("Truncated tensor")
            return raw

    k = HIDDEN if bank == "w13" else HIDDEN//2
    raw = tensor("", "U8", [EXPERTS, HIDDEN, k//2])
    scales = tensor("_scale", "F8_E4M3", [EXPERTS, HIDDEN, k//16])
    amax = np.frombuffer(tensor("_amax", "F32", [EXPERTS]), "<f4")[0]
    divisor = np.frombuffer(tensor("_outer_scale_denominator", "F32", [1]), "<f4")[0]
    packed = np.frombuffer(raw, np.uint8)
    codes = np.empty(2*len(packed), dtype=np.uint8)
    codes[::2], codes[1::2] = packed & 15, packed >> 4
    weights = np.r_[FP4, -FP4][codes].reshape(-1, 16)
    weights *= E4M3[np.frombuffer(scales, np.uint8)][:, None]
    return raw + scales, weights.reshape(HIDDEN, k), float(amax/divisor)


def metrics(y, ref):
    y = y.astype(float)
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(ref)):
        raise ValueError("Nonfinite projection")
    return dict(relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),
                cosine=float(np.sum(y*ref)/(np.linalg.norm(y)*np.linalg.norm(ref))))


def run(probe, data, w, x, parts, fixed=0, accumulate=False):
    n, k = x.shape
    if not np.isfinite(x).all() or abs(x).max() > 168:
        raise ValueError("Fixed activation gain out of range")
    payload = data + x.astype("<f4").tobytes()
    cmd = [probe, str(n), str(k), str(parts)]
    if fixed:
        cmd.append(f"--fixed-{fixed}")
    arms = 5 if accumulate else 4
    if accumulate:
        cmd.append("--accumulate")
    p = subprocess.run(cmd, input=payload, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(p.stderr.decode())
    y = np.frombuffer(p.stdout, "<f4").reshape(arms, n, HIDDEN)
    if not np.array_equal(y[1:], np.broadcast_to(y[1], y[1:].shape)):
        raise ValueError("Packing and cached arms disagree")
    times = np.fromstring(p.stderr.decode(), sep=" ").reshape(arms, 11)
    if not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError("Invalid timings")
    ref = x.astype(float) @ w.T
    result = dict(sha256=hashlib.sha256(payload).hexdigest(),
                  us=np.percentile(times, [0, 50, 100], axis=1).T.tolist(),
                  fp16=metrics(y[0], ref), nvfp4=metrics(y[1], ref),
                  arithmetic=metrics(y[1], quantized(x, parts) @ w.T))
    # This gate checks the encoding and GEMM, independently of the loss
    # introduced by approximating an activation with FP4 components.
    if not result["arithmetic"]["relative_l2"] <= 1e-6:
        raise ValueError("Block-scaled product disagrees with quantized FP64 reference")
    return result, ref, y[0], y[1]


def activate(y, scale):
    g, u = (y.astype(float)*scale).reshape(len(y), -1, 2).transpose(2, 0, 1)
    return (4*np.tanh(g/4) / (1 + np.exp(-g))) * (25*np.tanh(u/25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--layer", type=int, choices=range(40), required=True)
    parser.add_argument("--parts", type=int, default=1, choices=range(1, 5))
    plans = parser.add_mutually_exclusive_group()
    for columns in (128, 1024):
        plans.add_argument(f"--fixed-{columns}", action="store_const", const=columns, dest="fixed",
                           help=f"Use a fixed {columns}-column native GEMM plan")
    parser.add_argument("--accumulate", action="store_true", help="Append in-place FP32 epilogue timings")
    parser.add_argument("--rank", type=int, default=1, help="1-based routing frequency rank")
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if not all(1 <= n <= 4096 for n in args.rows):
        parser.error("Expected 1..4096 routed rows")
    if args.accumulate and (args.parts != 4 or any(n % 128 for n in args.rows)):
        parser.error("Accumulation requires four components and multiples of 128 rows")
    if not 1 <= args.rank <= EXPERTS:
        parser.error("Expected a valid expert rank")
    e, x = inputs(args.capture, args.layer, max(args.rows), args.rank)
    up, w, scale = projection(args.model, args.layer, e, "w13")
    down, v, _ = projection(args.model, args.layer, e, "w2")

    def measure(data, weights, rows):
        return run(args.probe.resolve(), data, weights, rows, args.parts, args.fixed, args.accumulate)

    for n in args.rows:
        first, ref, half, native = measure(up, w, x[:n])
        h = activate(ref, scale)
        second, _, _, _ = measure(down, v, h.astype("<f4"))
        # Replay propagated error separately from same-input down performance.
        _, _, half_out, _ = measure(down, v, activate(half, scale).astype("<f4"))
        _, _, _, native_out = measure(down, v, activate(native, scale).astype("<f4"))
        target = h @ v.T
        print(json.dumps(dict(parts=args.parts, rank=args.rank, layer=args.layer, expert=e, rows=n,
                              plan_columns=args.fixed, up=first, down=second,
                              expert_fp16=metrics(half_out, target), expert_nvfp4=metrics(native_out, target)),
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
