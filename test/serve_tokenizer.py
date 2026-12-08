#!/usr/bin/env python3
"""Private temporary fixture; run the app's CPU preprocessing consumer."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

program = str(Path(sys.argv[1]).resolve())
fixture = Path(sys.argv[2]).resolve()
with tempfile.TemporaryDirectory(prefix='ifn-count-') as name:
    directory = Path(name)
    source = fixture.read_bytes()
    (directory / 'tokenizer.json').write_bytes(source)
    subprocess.run([program, str(directory), str(fixture), hashlib.sha256(source).hexdigest()], check=True)
