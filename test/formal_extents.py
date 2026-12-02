#!/usr/bin/env python3
"""Independent extents oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('extents_proof', ROOT / 'tools/formal/extents.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST = ['cc'], [], ROOT/'libinkleberry.a'


def decisions(data):
    m=2**64-1
    if data['word_max']!=m or data['domain']!=list(range(960)) or [r[0] for r in data['rows']]!=list(range(960)) or data['math_domain']!=list(range(98)) or [r[0] for r in data['math']]!=list(range(98)) or [r[0] for r in data['headers']]!=list(range(15)):
        raise ValueError('ExtentCoverage')
    values=[0,1,2,m//2,m//2+1,m-1,m]
    for k,ok,out in data['math']:
        a,b=values[k//14],values[k//2%7]
        expected=a*b if k%2 else a+b
        if ok!=int(expected<=m) or out!=(expected if expected<=m else 17):
            raise ValueError('ExtentArithmetic')
    shapes=[[],[0],[1],[2,3],[m],[m,2],[m//2+1,2],[0,m],[m,0],[m,2,0],[1]*9,[m//2+1]]
    layouts=[(0,0,0,0),(0,0,1,1),(0,0,2,2),(0,0,6,6),(1,1,7,7),(8,8,32,32),(1,0,1,2),(0,1,2,1),(0,2,3,1),(0,1,0,0),(0,m,m,0),(0,0,m,0),(0,0,0,1),(0,0,1,2),(1,1,1,1),(0,0,4,4)]
    for k,code,view,clear,clean in data['rows']:
        dtype,dims=k//192,shapes[k//16%12]
        pad,offset,end,payload=layouts[k%16]
        product=1;valid=dtype<4 and len(dims)<=8
        for n in dims:
            product*=n
            if product>m: valid=False;break
        expected=product*(4 if dtype==2 else 2 if dtype==1 else 1)
        valid=valid and expected<=m and end>=offset and end-offset==expected and pad<=payload and offset<=payload and expected<=payload-offset and pad+expected==payload and not(pad>0 and expected>0 and offset<pad)
        if code!=(0 if valid else 1): raise ValueError('ExtentAdmission')
        if view!=1 or clear!=1: raise ValueError('ExtentPublication')
        if clean!=1: raise ValueError('ExtentRollback')
    for k,code,clear,clean in data['headers']:
        if code!=(0 if k==10 else 1) or clear!=1 or clean!=1: raise ValueError('ExtentHeader')


class Extents(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/extents'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL/'source-map.json').read_text())
            (model/'source-map.json').write_text(json.dumps(mapping))
            for name in mapping['files']:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root/'src/model/safetensors.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review extents source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model/'Bad.lean').write_text('example : False := by sorry\n')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_compiled_mutations(self):
        reader=(ROOT/'src/model/safetensors.c').read_text()
        foundation=(ROOT/'src/core/foundation.c').read_text()
        driver=(ROOT/'test/formal_extents.c').read_text()
        changes=[('correct',reader,foundation,None),
            ('add',reader,foundation.replace('!out || b > SIZE_MAX - a','!out'),'ExtentArithmetic'),
            ('multiply',reader,foundation.replace('!out || (b && a > SIZE_MAX / b)','!out'),'ExtentArithmetic'),
            ('shape-overflow',reader.replace('!ifn_size_mul(elements, (size_t)info->shape[i], &elements)',
                '(elements *= (size_t)info->shape[i], false)'),foundation,'ExtentAdmission'),
            ('item-overflow',reader.replace('!ifn_size_mul(elements, item, &expected)',
                '(expected = elements * item, false)'),foundation,'ExtentAdmission'),
            ('offset',reader.replace('info->offset > file->size - file->base','false'),foundation,'ExtentAdmission'),
            ('remaining',reader.replace('info->bytes > file->size - file->base - info->offset','false'),foundation,'ExtentAdmission'),
            ('overlap',reader.replace('a->bytes && b->bytes && a->offset < b->offset + b->bytes &&',
                'false && a->bytes && b->bytes && a->offset < b->offset + b->bytes &&'),foundation,'ExtentAdmission'),
            ('coverage',reader.replace('if (total != payload)','if (false)'),foundation,'ExtentAdmission'),
            ('publication',reader.replace('    if (out)\n        *out = NULL;\n    if (!out || !data)',
                '    if (!out || !data)'),foundation,'ExtentPublication')]
        with tempfile.TemporaryDirectory(prefix='ifn-extents-mutants-') as folder:
            folder = Path(folder)
            for name,text,math,failure in changes:
                if failure:
                    self.assertTrue(text!=reader or math!=foundation)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                mathfile=folder/('math-'+name+'.c')
                mathfile.write_text(math)
                test.write_text(driver.replace('../src/model/safetensors.c',str(core)).replace('../src/core/foundation.c',str(mathfile)))
                binary = folder/name
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test']]
                result = proof.run(command+[test,HOST,'-lm','-o',binary])
                proof.require(result)
                result = proof.run([binary,'--export'])
                proof.require(result)
                data = json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError,failure): decisions(data)
                else: decisions(data)





if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--host',type=Path,default=HOST)
    args = parser.parse_args()
    CC, FLAGS, HOST = shlex.split(args.cc), shlex.split(args.flags), args.host.resolve()
    unittest.main(argv=['formal_extents'])
