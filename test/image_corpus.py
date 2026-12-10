#!/usr/bin/env python3
"""Synthetic codec seeds; PNG/JPEG with no external data or image packages."""
import base64
from pathlib import Path
import sys
# Import test fixture helpers without collecting/running the HTTP suite.
sys.argv.insert(1, 'unused-host')
import serving_images
root = Path(sys.argv[-1]); root.mkdir(parents=True, exist_ok=True)
for name, data in [('png', serving_images.png()), ('short', serving_images.png()[:33])]:
    (root/name).write_bytes(b'\x01' + data)
(root/'jpeg').write_bytes(b'\x00' + base64.b64decode(serving_images.JPEG))
