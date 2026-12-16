#!/usr/bin/env python3
"""Sample the pinned Maya UD-Q4_K_XL expert payload against original Small.

Use only checksum-verified split files 2..9. Shard 1 is metadata-only.
This reads the fixed split headers, not the general GGUF format.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from inkling2_small_text import EXPERTS, HIDDEN, PIN, Shards, checkpoint_identity, expert_extents
from inkling2_small_blocks import resident_bytes


def directory(source, number):
    def take(fmt):
        return struct.unpack("<" + fmt, source.read(struct.calcsize("<" + fmt)))[0]

    def name():
        size = take("Q")
        if not 0 < size <= 256:
            raise ValueError("Invalid name length")
        return source.read(size).decode()

    if source.read(8) != b"GGUF\x03\0\0\0":
        raise ValueError("Expected GGUF v3")
    count = take("Q")
    if not 0 < count <= 1172 or take("Q") != 4:
        raise ValueError("Unexpected split header")
    metadata = {}
    for _ in range(4):
        key, kind = name(), take("I")
        metadata[key] = name() if kind == 8 else take({2: "H", 5: "i"}[kind])
    if metadata != {"general.architecture": "inkling2", "split.no": number - 1,
                    "split.count": 9, "split.tensors.count": 1172}:
        raise ValueError("Wrong Small split")
    tensors = {}
    for _ in range(count):
        key, rank = name(), take("I")
        if key in tensors or not 1 <= rank <= 4:
            raise ValueError("Bad tensor metadata")
        shape = tuple(take("Q") for _ in range(rank))
        tensors[key] = shape, take("I"), take("Q")
    return (source.tell() + 31) // 32 * 32, tensors


def unpack(block, gguf):
    """Return nibbles in logical channel order, including both signed zeros."""
    if len(block) != 32:
        raise ValueError("Truncated FP4 block")
    if gguf:
        return [(byte >> shift) & 15 for i in range(0, 32, 8) for shift in (0, 4)
                for byte in block[i:i+8]]
    return [byte >> shift & 15 for byte in block for shift in (0, 4)]


def read(extent, offset=0, size=None):
    path, start, length = extent
    if size is None:
        size = length
    if not 0 <= offset <= length - size:
        raise ValueError("Invalid sample offset")
    with path.open("rb") as f:
        f.seek(start + offset)
        data = f.read(size)
        if len(data) != size:
            raise ValueError("Truncated tensor")
        return data


def source_block(role, b, columns):
    # GGUF stores all gates then all up rows. The target interleaves them.
    if role == "down":
        return b
    row, within = divmod(b, columns // 64)
    part, channel = divmod(row, HIDDEN // 2)
    return (2 * channel + part) * (columns // 64) + within


# GGUF type -> values, bytes per packed block in ef17e5a (ik2_kernels.cu).
BLOCKS = {8: (32, 34), 13: (256, 176), 14: (256, 210),
          18: (256, 98), 23: (256, 136), 40: (64, 36)}


def expert_inventory(banks):
    """Compare cache slot payloads, excluding external per-expert scales."""
    groups = {}
    for layer, weights in sorted(banks.items()):
        if len(weights) != 2:
            continue  # Split boundary in a partial inventory.
        pair = weights["gate_up"], weights["down"]
        slot = 0
        for columns, kind in zip((HIDDEN, HIDDEN // 2), pair, strict=True):
            if kind not in BLOCKS:
                raise ValueError("Unsupported Maya expert type")
            values, size = BLOCKS[kind]
            slot += HIDDEN * (columns // values) * size
        original = resident_bytes(layer)
        key = pair, original
        if key not in groups:
            groups[key] = dict(gate_up=pair[0], down=pair[1], layers=[],
                               gguf_slot_bytes=slot, original_slot_bytes=original)
        groups[key]["layers"].append(layer)
    return list(groups.values())


def sample(model, receipt, weights, through):
    identity = checkpoint_identity(model)
    if json.loads(receipt.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Unverified target")
    shards = Shards(model)
    entries = {}
    for number in range(2, through + 1):
        path = weights / f"Inkling-2-Small-UD-Q4_K_XL-{number:05}-of-00009.gguf"
        with path.open("rb") as f:
            base, tensors = directory(f, number)
        for key, (shape, kind, offset) in tensors.items():
            if key in entries:
                raise ValueError("Repeated tensor across splits")
            entries[key] = path, base + offset, shape, kind

    counts = Counter()
    types = Counter()
    banks = {}
    for layer in range(48):
        for index, (role, bank) in enumerate((("gate_up", "w13"), ("down", "w2"))):
            key = f"blk.{layer}.ffn_{role}_exps"
            if key + ".weight" not in entries and through < 9:
                continue
            path, start, shape, kind = entries[key + ".weight"]
            columns = HIDDEN if index == 0 else 2304
            if shape != (columns, HIDDEN, EXPERTS):
                raise ValueError("Wrong expert shape")
            types[f"{role}/{kind}"] += 1
            banks.setdefault(layer, {})[role] = kind
            if kind != 40 or layer >= 40:
                continue
            stem = f"layers.{layer}.mlp.experts.{bank}_weight"
            denom, = struct.unpack("<f", read(shards.extent(stem+"_outer_scale_denominator", "F32", (1,))))
            maxima = read(shards.extent(stem+"_amax", "F32", (EXPERTS,)))
            scale_path, pos, dims, dtype = entries[key + ".scale"]
            if dims != (EXPERTS,) or dtype != 0:
                raise ValueError("Wrong outer scale shape")
            actual = read((scale_path, pos, EXPERTS * 4))
            for i, (v,) in enumerate(struct.iter_unpack("<f", maxima)):
                counts["outer_scales"] += 1
                counts["outer_differences"] += struct.pack("<f", v / denom) != actual[4*i:4*i+4]
            blocks = columns * HIDDEN // 64
            extent = path, start, blocks * EXPERTS * 36
            for expert in (0, EXPERTS // 2, EXPERTS - 1):
                _, (values, scales, _) = expert_extents(shards, layer, expert)[index]
                for b in (0, blocks // 2 - 1, blocks // 2, blocks - 1):
                    raw = read(extent, 36 * (expert * blocks + b), 36)
                    original = source_block(role, b, columns)
                    counts["blocks"] += 1
                    counts["scale_block_differences"] += read(scales, 4*original, 4) != raw[:4]
                    counts["value_block_differences"] += unpack(read(values, 32*original, 32), False) != unpack(raw[4:], True)
    if checkpoint_identity(model) != identity or not counts["blocks"]:
        raise ValueError("Checkpoint changed or no comparable experts")
    return dict(through=through, types=types, complete_layers=expert_inventory(banks), **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "receipt", "weights"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--through", type=int, choices=range(2, 10), default=9)
    print(json.dumps(sample(**vars(parser.parse_args()))))
