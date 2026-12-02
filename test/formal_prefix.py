#!/usr/bin/env python3
"""Independent prefix oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prefix_proof', ROOT / 'tools/formal/prefix.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST, INFER = ['cc'], [], ROOT/'libinkleberry.a', ROOT/'libinkleberry-infer.a'


def decisions(data):
    if data['scope_domain'] != list(range(4)) or data['fault_domain'] != list(range(3)):
        raise ValueError('PrefixCoverage')
    if [r[:3] for r in data['rows']] != [[a,b,c] for a in range(4) for b in range(4) for c in range(3)]:
        raise ValueError('PrefixCoverage')
    for old,scope,fault,error,disable,enable,owner in data['rows']:
        same = scope != 0 and old == scope
        if disable != int(not same):
            raise ValueError('DisableBeforeChange')
        if enable != int(not same and scope != 0 and fault != 1):
            raise ValueError('EnableAfterDisable')
        if error != int(not same and (fault == 1 or scope != 0 and fault == 2)):
            raise ValueError('FailureDisposition')
        if owner != (old if same else scope if fault == 0 else 0):
            raise ValueError('ScopePublication')


class Prefix(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/prefix'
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
                path = root/'src/infer/infer_request.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review prefix source/model mapping'):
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
        source = (ROOT/'src/infer/infer_request.c').read_text()
        driver = (ROOT/'test/formal_prefix.c').read_text()
        mutations = [
            ('correct',source,None),
            ('scope',source.replace('!memcmp(r->scope, s->cache_scope, r->scope_bytes)','true'),'DisableBeforeChange'),
            ('disable',source.replace('s->cache_scope_bytes = 0;\n        if (rc)\n            return rc;',
                                     's->cache_scope_bytes = 0;\n        if (false && rc) return rc;',1),'FailureDisposition'),
            ('owner',source.replace('        s->cache_scope_bytes = 0;',
                                   '        /* stale owner retained */',1),'ScopePublication')]
        with tempfile.TemporaryDirectory(prefix='ifn-prefix-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/infer/infer_request.c',str(core)))
                binary = folder/name
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test']]
                result = proof.run(command+[test,ROOT/'test/infer_mock.c',INFER,HOST,'-lm','-o',binary])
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
    unittest.main(argv=['formal_prefix'])
