#!/usr/bin/env python3
"""Build/extract a clearly labelled CPU fixture archive and qualify real HS.

Uses the production package writer, real server, tokenizer and transport. CUDA
payloads are placeholders and the provider is a public-ABI double: never deploy.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import release
from cuda_profile import profile
from qualify_gateway_serving import qualify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gateway-source',type=Path,required=True)
    p.add_argument('--gateway-sha256',required=True)
    p.add_argument('--server',type=Path,required=True)
    p.add_argument('--provider',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path)
    a=p.parse_args()
    a.output=a.output.resolve();a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    build=a.output/'CPU-DOUBLE-DO-NOT-DEPLOY';build.mkdir()
    version=(ROOT/'VERSION').read_text().strip()
    for name in ['inkleberry','libinkleberry.so.'+version,'libinkleberry.a',
                 'inkleberry-generate','libinkleberry-cuda.a','libinkleberry-gpu.a',
                 'libinkleberry-infer.a']:
        (build/name).write_bytes(b'CPU qualification placeholder; DO NOT DEPLOY\n')
    shutil.copy2(a.server,build/'serve')
    shutil.copy2(a.provider,build/'libinkleberry_backend.so.1')
    (build/'cuda-profile.json').write_text(json.dumps(profile('120a')))
    source=dict(source_revision=a.source_revision,mode='cpu-fixture',
                association='CPU public-ABI double; NOT a GPU runtime qualification',
                source_files=release.verify_source(ROOT,a.source_revision,a.source_manifest)['source_files'])
    with patch('release.verify_source',return_value=source):
        archive=release.package('runtime',a.output/'archives',gpu=True,build_root=build,
            serving=True,source_revision=a.source_revision,serve_binary=build/'serve')
    extracted=a.output/'extracted';extracted.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(extracted,filter='data')
    a.bundle=next(extracted.iterdir());a.cpu_double=True
    a.model=a.output/'external-fixture-model';a.model.mkdir()
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'test/chat_fixtures.py'),str(a.model/'tokenizer.json')],check=True)
    (a.model/'model-00001-of-00001.safetensors').write_text('CPU fixture only')
    result=qualify(a)
    print(json.dumps(dict(passed=result['passed'],checks=len(result['checks']),report=str(a.output/'result.json'))))


if __name__=='__main__':main()
