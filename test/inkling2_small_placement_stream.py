#!/usr/bin/env python3
"""Feed a verified Small checkpoint layout to the isolated CUDA placement fixture."""
import argparse
import ctypes as C
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from inkling2_small_text import EXPERTS, PIN, Loader, Shards, checkpoint_identity


def layout(model, output):
    loader = Loader(Shards(model), None)
    with loader.layer_files:
        for layer in range(48):
            banks = loader.expert_extents(layer, 0)
            for _, _, extents in banks:
                for path, offset, length in extents[:2]:
                    print(json.dumps(str(path), ensure_ascii=False), offset, EXPERTS * length, file=output)
            if layer < 40:
                for _, denominator, extents in banks:
                    path, offset, _ = extents[2]
                    raw = C.string_at(loader.layer_maps.address(path, offset), 4 * EXPERTS)
                    for amax, in struct.iter_unpack("<f", raw):
                        factor = amax / denominator
                        if not math.isfinite(factor) or factor < 0:
                            raise ValueError("Invalid NVFP4 scale")
                        print(factor, file=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "binary", "trace", "stripe", "balanced", "result"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    identity = checkpoint_identity(args.model)
    if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Checkpoint verification receipt does not match")
    with tempfile.TemporaryDirectory(dir=args.result.parent) as tmp:
        manifest = Path(tmp)/"layout"
        with manifest.open("x") as output:
            layout(args.model.resolve(), output)
        partial = Path(tmp)/"replay.csv"
        with partial.open("x") as output:
            cmd = [args.binary.resolve(), args.trace, args.stripe, args.balanced, manifest]
            if args.capture:
                cmd.append(args.capture)
            subprocess.run(cmd, check=True, stdout=output)
        if checkpoint_identity(args.model) != identity:
            raise ValueError("Checkpoint changed during replay")
        args.result.hardlink_to(partial)


if __name__ == "__main__":
    main()
