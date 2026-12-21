#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline M0 inventory for a pinned preview. Never load tensor payloads."""
import argparse
from collections import Counter
import hashlib
import json
from math import prod
from pathlib import Path
import re

PINS = Path(__file__).resolve().parents[1] / 'docs/design/mistral-nano-pins.json'


def checked(path, size, digest):
    with path.open('rb') as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'wrong length or digest for {path.name}')
    return data


def inventory(root):
    pins = json.loads(PINS.read_text())
    files = pins['files']
    index = 'consolidated.safetensors.index.json'
    info = files[index]
    mapping = json.loads(checked(root / index, info['bytes'], info['sha256']))
    remaining = mapping['weight_map'].copy()
    roles = Counter()
    totals = Counter()
    for name, info in files.items():
        if not name.endswith('.safetensors'):
            if name != index:
                checked(root / name, info['bytes'], info['sha256'])
            continue
        data = checked(root / (name + '.header'), info['header_bytes'], info['header_sha256'])
        if int.from_bytes(data[:8], 'little') != len(data) - 8:
            raise ValueError(f'bad prefix for {name}')
        tensors = json.loads(data[8:])
        end = 0
        for key, tensor in sorted(tensors.items(), key=lambda item: item[1]['data_offsets'][0]):
            if remaining.pop(key, None) != name:
                raise ValueError(f'unexpected or misplaced tensor {key}')
            dtype = tensor['dtype']
            shape = tuple(tensor['shape'])
            size = prod(shape) * {'U8': 1, 'BF16': 2, 'F32': 4}[dtype]
            if tensor['data_offsets'] != [end, end + size]:
                raise ValueError(f'noncontiguous or inconsistent extent for {key}')
            end += size
            group = 'text'
            if key.startswith('mtp_'):
                group = 'mtp'
            elif key.startswith(('vision_', 'patch_merger.', 'pre_mm_projector_norm.')):
                group = 'vision'
            totals[group] += size
            roles[re.sub(r'\.\d+\.', '.N.', key), dtype, shape] += 1
        if end + len(data) != info['bytes']:
            raise ValueError(f'inconsistent shard size for {name}')
    if remaining or sum(totals.values()) != mapping['metadata']['total_size']:
        raise ValueError('incomplete inventory')
    return {'revision': pins['revision'], 'tensor_count': sum(roles.values()),
            'payload_bytes': dict(totals),
            'roles': [{'pattern': key, 'dtype': dtype, 'shape': shape, 'count': count}
                      for (key, dtype, shape), count in sorted(roles.items())]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(inventory(args.directory), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
