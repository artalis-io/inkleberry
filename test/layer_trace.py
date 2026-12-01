#!/usr/bin/env python3
"""CPU sparse-trace coverage and numerical-report failure boundaries."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_layers import expected, load, compare, metrics, prompt_identity
from compare_phase_reference import ids_hash

class Layers(unittest.TestCase):
    def fixture(self,root):
        rows=[];offset=0
        with (root/'trace-1.bin').open('wb') as out:
            for (p,v,s),(w,d,b) in expected(33).items():
                rows.append(dict(position=p,visit=v,stage=s,width=w,dtype=d,batch=b,offset=offset))
                payload=struct.pack('<8i',*range(8)) if d=='i32' else b'\0'*(4*w)
                out.write(payload);offset+=len(payload)
        (root/'trace-1.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return rows

    def test_exact_prompt_identity_not_just_token_count(self):
        data=struct.pack('<33i',*range(33));sha=ids_hash(list(range(33)))
        self.assertEqual(prompt_identity(data,sha),33)
        changed=struct.pack('<33i',*range(1,34))
        invalid=struct.pack('<33i',-1,*range(32))
        for value in [changed,invalid,data[:-1],b'']:
            with self.assertRaises(ValueError):prompt_identity(value,sha)

    def test_complete_repeated_states_have_no_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);trace=load(root,33)
            result=compare(trace,trace)
            self.assertEqual(result['different_tensors'],0)
            self.assertIsNone(result['first_difference'])

    def test_missing_duplicate_misaligned_and_boolean_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=self.fixture(root)
            bad_offset=[dict(r) for r in rows];bad_offset[0]['offset']=4
            bad_bool=[dict(r) for r in rows];bad_bool[0]['visit']=False
            for invalid in [rows[:-1],rows+[rows[0]],bad_offset,bad_bool]:
                (root/'trace-1.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in invalid))
                with self.assertRaises(ValueError):load(root,33)

    def test_truncated_and_trailing_payloads_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);path=root/'trace-1.bin';data=path.read_bytes()
            for invalid in [data[:-1],data+b'\0']:
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):load(root,33)

    def test_nonfinite_and_duplicate_expert_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=self.fixture(root);path=root/'trace-1.bin';data=path.read_bytes()
            bad=bytearray(data);bad[:4]=struct.pack('<f',float('nan'));path.write_bytes(bad)
            with self.assertRaises(ValueError):load(root,33)
            row=next(r for r in rows if r['stage']=='router_ids')
            bad=bytearray(data);bad[row['offset']:row['offset']+32]=bytes(32);path.write_bytes(bad)
            with self.assertRaises(ValueError):load(root,33)

    def test_execution_order_and_expert_overlap(self):
        # Dictionary insertion order must not dictate the first difference.
        ids=struct.pack('<8i',*range(8));other=struct.pack('<8i',*range(1,9))
        a={(0,0,'moe_output'):struct.pack('<f',1),(0,0,'router_ids'):ids}
        b={(0,0,'moe_output'):struct.pack('<f',2),(0,0,'router_ids'):other}
        result=compare(a,b)
        self.assertEqual(result['first_difference']['stage'],'router_ids')
        self.assertEqual(result['first_difference']['shared_experts'],7)

    def test_relative_metrics_and_zero_reference(self):
        one=struct.pack('<2f',1,0);two=struct.pack('<2f',2,0)
        self.assertEqual(metrics(two,one)['relative_l2'],1)
        self.assertEqual(metrics(two,one)['cosine'],1)
        self.assertIsNone(metrics(one,bytes(8))['relative_l2'])
        with self.assertRaises(ValueError):metrics(one,bytes(4))

if __name__=='__main__':unittest.main()
