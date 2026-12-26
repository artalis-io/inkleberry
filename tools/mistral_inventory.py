#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Nano preview preflight. By default read only metadata and shard headers."""
import argparse
from collections import Counter
import hashlib
import json
from math import prod
import os
from pathlib import Path
import re

from mistral_layout import PATTERN, layout

PINS = Path(__file__).resolve().parents[1] / 'config/mistral-nano-pins.json'


def checked(path, size, digest):
    with path.open('rb') as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'wrong length or digest for {path.name}')
    return data


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate key {key}')
        result[key] = value
    return result


def shard_header(path, info, full):
    size = info['header_bytes']
    if not full:
        return checked(path.with_name(path.name+'.header'), size, info['header_sha256'])
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != info['bytes']:
            raise ValueError(f'wrong length for {path.name}')
        data = stream.read(size)
        digest = hashlib.sha256(data)
        if len(data) != size or digest.hexdigest() != info['header_sha256']:
            raise ValueError(f'wrong header for {path.name}')
        remaining = info['bytes'] - size
        while remaining > 0:
            chunk = stream.read(min(remaining, 4*1024*1024))
            if not chunk:
                raise ValueError(f'truncated {path.name}')
            digest.update(chunk)
            remaining -= len(chunk)
        if stream.read(1) or digest.hexdigest() != info['sha256']:
            raise ValueError(f'wrong payload for {path.name}')
    return data


def inventory(root, full=False, *, locations=None):
    """Optionally publish validated payload locations after full verification."""
    if locations is not None and (not full or locations):
        raise ValueError('locations require full verification and an empty destination')
    spans = {}
    pins = json.loads(PINS.read_text())
    files = pins['files']
    index = 'consolidated.safetensors.index.json'
    info = files[index]
    mapping = json.loads(checked(root / index, info['bytes'], info['sha256']), object_pairs_hook=unique)
    expected = layout()
    remaining = mapping['weight_map'].copy()
    roles = Counter()
    totals = Counter()
    for name, info in files.items():
        if not name.endswith('.safetensors'):
            if name != index:
                data = checked(root / name, info['bytes'], info['sha256'])
                if name == 'params.json' and json.loads(data)['hybrid_layer_pattern'] != PATTERN:
                    raise ValueError('unexpected hybrid layer pattern')
            continue
        data = shard_header(root / name, info, full)
        if int.from_bytes(data[:8], 'little') != len(data) - 8:
            raise ValueError(f'bad prefix for {name}')
        tensors = json.loads(data[8:], object_pairs_hook=unique)
        end = 0
        for key, tensor in sorted(tensors.items(), key=lambda item: item[1]['data_offsets'][0]):
            if remaining.pop(key, None) != name:
                raise ValueError(f'unexpected or misplaced tensor {key}')
            dtype = tensor['dtype']
            shape = tuple(tensor['shape'])
            if any(type(n) is not int for n in shape) or expected.pop(key, None) != (dtype, shape):
                raise ValueError(f'unexpected role, dtype or shape for {key}')
            size = prod(shape) * {'U8': 1, 'BF16': 2, 'F32': 4}[dtype]
            if (any(type(n) is not int for n in tensor['data_offsets'])
                    or tensor['data_offsets'] != [end, end + size]):
                raise ValueError(f'noncontiguous or inconsistent extent for {key}')
            if locations is not None:
                spans[key] = (name, len(data) + end, dtype, shape)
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
    if expected or remaining or sum(totals.values()) != mapping['metadata']['total_size']:
        raise ValueError('incomplete inventory')
    if locations is not None:
        locations.update(spans)
    return {'revision': pins['revision'], 'full_shards_verified': full, 'tensor_count': sum(roles.values()),
            'payload_bytes': dict(totals),
            'roles': [{'pattern': key, 'dtype': dtype, 'shape': shape, 'count': count}
                      for (key, dtype, shape), count in sorted(roles.items())]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--full', action='store_true',
                        help='stream and verify the four complete shards instead of .header files')
    args = parser.parse_args()
    try:
        print(json.dumps(inventory(args.directory, args.full), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
