# SPDX-License-Identifier: Apache-2.0
"""Emit the private Nano identity from the reviewed build inputs."""
import json
from pathlib import Path
import sys

from mistral_inventory import PINS
from mistral_layout import PATTERN

pins = json.loads(PINS.read_text())
assert pins['revision'] == '001e8a39c5a0559a4da5683056bcc5547f0a2a18'
files = pins['files']
names = ['params.json', 'consolidated.safetensors.index.json', 'tekken.json']
names += [f'consolidated-{i:05d}-of-00004.safetensors' for i in range(1, 5)]
lines = [f'#define IFN_NANO_PATTERN "{PATTERN}"',
         f'#define IFN_NANO_REVISION "{pins["revision"]}"',
         'static const ifn_nano_pin ifn_nano_files[] = {']
for name in names:
    f = files[name]
    lines.append(f'    {{"{name}", UINT64_C({f["bytes"]}), "{f["sha256"]}", '
                 f'{f.get("header_bytes", 0)}, "{f.get("header_sha256", "")}"}},')
Path(sys.argv[1]).write_text('\n'.join(lines + ['};', '']))
