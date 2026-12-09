#!/usr/bin/env python3
"""Large-block receipt rejection tests; no torch/CUDA dependency."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from vision_block_scale import checked_native
ROOT=Path(__file__).resolve().parents[1]


class Scale(unittest.TestCase):
    def test_receipt_and_tampering(self):
        policy=json.loads((ROOT/'test/fixtures/vision-block-scale.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);positions=257;raw=bytearray(positions*2048)
            for i in range(len(raw)//2):
                v=(i*1664525+1013904223)&0xffffffff
                struct.pack_into('<H',raw,i*2,((v>>16)&0x807f)|0x3f00)
            for name in ['input','output']:(root/(name+'.bf16')).write_bytes(raw)
            n=dict(format_version=1,input_kind='synthetic-block-activations-v1',rows=8,cols=8,positions=positions,tile=64,repetitions=5,elapsed_ns=[2,3,4,5,6],repeat_exact=True,recovery_exact=True,cleanup=True,cancelled=True,cancel_phase='attention',cancel_deadline_ns=1000000,cancel_elapsed_ns=1000001,cancel_overrun_ns=1,max_poll_gap_ns=1,input_sha256=hashlib.sha256(raw).hexdigest(),output_sha256=hashlib.sha256(raw).hexdigest())
            def write(value): (root/'native.json').write_text(json.dumps(value))
            write(n);checked_native(root,policy)
            for key,value in [('rows',1),('repetitions',1),('elapsed_ns',[1,2]),('cancelled',False),('cancel_phase','host-copy'),('cancel_overrun_ns',0),('elapsed_ns',[1,2,3,4,0]),('elapsed_ns',[True,2,3,4,5])]:
                write(dict(n,**{key:value}))
                with self.assertRaises(ValueError,msg=key):checked_native(root,policy)
            altered=bytearray(raw);altered[0]^=1
            (root/'input.bf16').write_bytes(altered)
            write(dict(n,input_sha256=hashlib.sha256(altered).hexdigest()))
            with self.assertRaisesRegex(ValueError,'identity'):checked_native(root,policy)
            (root/'input.bf16').write_bytes(raw)
            altered[:2]=struct.pack('<H',0x7f80);(root/'output.bf16').write_bytes(altered)
            write(dict(n,output_sha256=hashlib.sha256(altered).hexdigest()))
            with self.assertRaisesRegex(ValueError,'nonfinite'):checked_native(root,policy)


if __name__=='__main__':unittest.main()
