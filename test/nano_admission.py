# SPDX-License-Identifier: Apache-2.0
"""Exercise the private native owner with test-only identities and real directory counts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def fixture():
    yield 'params.json', b'{}', 0
    yield 'index.json', b'{}', 0
    yield 'tekken.json', b'{}', 0
    for shard, count in enumerate([19285, 22578, 16962, 2036]):
        header = {f's{shard}.{i}': {'dtype': 'U8', 'shape': [1], 'data_offsets': [i, i+1]}
                  for i in range(count)}
        data = json.dumps(header, separators=(',', ':')).encode()
        prefix = len(data).to_bytes(8, 'little')+data
        yield f'{shard}.safetensors', prefix+bytes(count), len(prefix)


def emit(output):
    lines = ['#define IFN_NANO_PATTERN "' + 'M'*72 + '"',
             '#define IFN_NANO_REVISION "synthetic-admission-test-only"',
             'static const ifn_nano_pin ifn_nano_files[] = {']
    for name, data, prefix in fixture():
        digest = hashlib.sha256(data).hexdigest()
        header = hashlib.sha256(data[:prefix]).hexdigest()
        lines.append(f'{{"{name}", {len(data)}, "{digest}", {prefix}, "{header}"}},')
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text('\n'.join(lines+['};', '']))


def exercise(driver, pinned):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, data, _ in fixture():
            (root/name).write_bytes(data)

        def run(exe, expected):
            result = subprocess.run([exe, root], capture_output=True)
            if result.returncode != expected:
                raise RuntimeError(f'unexpected admission result {result!r}')

        run(driver, 0)
        run(pinned, 1)
        for name, offset in [('params.json', 0), ('index.json', 0), ('tekken.json', 0),
                             ('2.safetensors', 10), ('3.safetensors', -1)]:
            path = root/name
            original = path.read_bytes()
            changed = bytearray(original)
            changed[offset] ^= 1
            path.write_bytes(changed)
            run(driver, 1)
            path.write_bytes(original)
        (root/'3.safetensors').unlink()
        run(driver, 1)


if sys.argv[1] == '--emit':
    emit(Path(sys.argv[2]))
else:
    exercise(*sys.argv[1:])
