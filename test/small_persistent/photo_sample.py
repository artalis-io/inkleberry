# SPDX-License-Identifier: Apache-2.0
"""S-V19. Stage a deterministic external Imagenette validation sample, never training data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from http_hot import require

ROOT = 'imagenette2-320/'
CSV = 'e4e5f1ab4dc5556a0d11a39c8f173b3c8d37950eee5cee41fadaf6cfea4cb37a'
CLASSES = {'n01440764': 'tench', 'n02102040': 'English springer', 'n02979186': 'cassette player',
           'n03000684': 'chainsaw', 'n03028079': 'church', 'n03394916': 'French horn',
           'n03417042': 'garbage truck', 'n03425413': 'gas pump', 'n03445777': 'golf ball',
           'n03888257': 'parachute'}
SAMPLE = 'ec9cde209a4a836e25a1634ca9f26fabcbb0e349b7cbf2b615a8a7244a070396'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def select(labels):
    require(digest(labels) == CSV, 'Imagenette label file drift')
    classes = {name: [] for name in CLASSES}
    for row in csv.DictReader(io.StringIO(labels.decode())):
        if row['is_valid'] != 'True':
            continue
        name, path = row['noisy_labels_0'], row['path']
        require(name in classes and path.startswith('val/'+name+'/'), 'validation class drift')
        # One grayscale JPEG in the first six cannot enter the RGB-only codec.
        if path != 'val/n03394916/n03394916_60810.JPEG':
            classes[name].append(path)
    chosen = {}
    for name, paths in classes.items():
        ranked = sorted(paths, key=lambda p: digest(('S-V19/'+p).encode()))
        for i, path in enumerate(ranked[:6]):
            chosen[ROOT+path] = (name, i)
    require(len(chosen) == 60, 'sample size')
    return chosen


def stage(archive, directory):
    selected, images = {}, {}
    with tarfile.open(archive, 'r|gz') as stream:
        for entry in stream:
            if entry.name != ROOT+'noisy_imagenette.csv' and entry.name not in selected:
                continue
            require(entry.isfile() and 0 < entry.size <= 2**21, 'unexpected entry')
            data = stream.extractfile(entry).read(entry.size)
            if entry.name == ROOT+'noisy_imagenette.csv':
                selected = select(data)
                continue
            name, rank = selected.pop(entry.name)
            images[f'{name}-{rank}'] = (entry.name, data)
            if not selected:
                break
    require(len(images) == 60 and len({digest(v) for _, v in images.values()}) == 60, 'image count')
    manifest = {k: [path, digest(data)] for k, (path, data) in images.items()}
    encoded = json.dumps(manifest, sort_keys=True).encode()
    require(digest(encoded) == SAMPLE, 'sample drift '+digest(encoded))
    directory.mkdir(mode=0o700)
    for k, (_, data) in images.items():
        (directory/(k+'.jpg')).write_bytes(data)
    (directory/'manifest.json').write_bytes(encoded)


if __name__ == '__main__':
    _, archive, folder = sys.argv
    stage(Path(archive), Path(folder))
