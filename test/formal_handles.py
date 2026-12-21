#!/usr/bin/env python3
"""Independent handles oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('handles_proof', ROOT / 'tools/formal/handles.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST, INFER = ['cc'], [], ROOT/'libinkleberry.a', ROOT/'libinkleberry-infer.a'


def decisions(data):
    for key,size in [('model',8),('session',16),('request',4),('prepare',40)]:
        if data[key+'_domain'] != list(range(size)) or [r[0] for r in data[key]] != list(range(size)):
            raise ValueError('HandlesCoverage')
    for mask,code,alive in data['model']:
        if code != (1 if mask&3 else 2 if mask&4 else 0) or alive != int(mask != 0):
            raise ValueError('ModelClose')
    for mask,code,alive,parent in data['session']:
        if code != (1 if mask&7 else 2 if mask&8 else 0):
            raise ValueError('SessionClose')
        if alive != int(mask != 0) or parent != alive:
            raise ValueError('ChildConservation')
    for mask,code,alive,parent in data['request']:
        if code != int(mask != 0):
            raise ValueError('RequestClose')
        if alive != int(mask != 0) or parent != alive:
            raise ValueError('ChildConservation')
    for mask,code,state,native,parent in data['prepare']:
        old,busy,fault = mask//8,mask//4%2,mask%4
        expected = 1 if busy else 3 if old else 0 if fault==0 else 1 if fault==1 else 2
        wanted = old if busy or old else 1 if fault==0 else 0 if fault==1 else 2
        if (code,state,native,parent) != (expected,wanted,int(not old and not busy and fault in (0,3)),1):
            raise ValueError('Preparation')


class Handles(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/handles'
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
                path = root/'src/infer/infer_session.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review handles source/model mapping'):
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
        sources = {k:(ROOT/('src/infer/infer_'+k+'.c')).read_text() for k in ['lifecycle','request']}
        driver = (ROOT/'test/formal_handles.c').read_text()
        mutations = [('correct','lifecycle',sources['lifecycle'],None),
            ('parent','lifecycle',sources['lifecycle'].replace('if (m->children)', 'if (false && m->children)'),'ModelClose'),
            ('count','lifecycle',sources['lifecycle'].replace('    m->children--;','    /* omitted parent decrement */'),'ChildConservation'),
            ('running','request',sources['request'].replace('if (r->batch || atomic_load_explicit(&r->running, memory_order_acquire))',
                'if (r->batch || (false && atomic_load_explicit(&r->running, memory_order_acquire)))'),'RequestClose')]
        with tempfile.TemporaryDirectory(prefix='ifn-handles-mutants-') as folder:
            folder = Path(folder)
            for name,key,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,sources[key])
                source = folder/(name+'.c')
                source.write_text(text)
                binary = folder/name
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test']]
                result = proof.run(command+[ROOT/'test/formal_handles.c',source,ROOT/'test/infer_mock.c',INFER,HOST,'-lm','-o',binary])
                proof.require(result)
                result = proof.run([binary,'--export'])
                proof.require(result)
                data = json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError,failure):
                        decisions(data)
                else:
                    decisions(data)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--infer',type=Path,default=INFER)
    parser.add_argument('--host',type=Path,default=HOST)
    args = parser.parse_args()
    CC, FLAGS, HOST, INFER = shlex.split(args.cc), shlex.split(args.flags), args.host.resolve(), args.infer.resolve()
    unittest.main(argv=['formal_handles'])
