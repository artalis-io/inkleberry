#!/usr/bin/env python3
"""Independent stream oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stream_proof', ROOT / 'tools/formal/stream.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST = ['cc'], [], ROOT/'libinkleberry.a'


def decisions(data):
    if data['domain'] != list(range(420)) or [r[0] for r in data['rows']] != list(range(420)) or [r[0] for r in data['cases']] != list(range(72)):
        raise ValueError('StreamCoverage')
    for k,rc,reason,error,kind,zero in data['rows']:
        a,ki,e,b,f=k%5,k//5%3,k//15%2,k//30%2,k//60
        expected=2 if a==2 else 1 if b else 0 if a in (3,4) else 2 if a==0 and ki==2 else 3 if e else 0
        if rc != expected: raise ValueError('StreamStatus')
        reset=a==3 and not b
        if reason != (0 if reset else 3 if a==1 and not b and f==0 else f): raise ValueError('StreamTerminal')
        if error != (0 if reset else e) or kind != (0 if reset else 1 if a==0 and rc==0 and f==0 else ki) or zero != int(reset): raise ValueError('StreamReset')
    outputs=[b'a',b'a',b'ab',b'',bytes.fromhex('efbfbd'),bytes.fromhex('c3a951'),b'',b'Z',b'Z']
    for k,reason,replacements,once,*text in data['cases']:
        f=k//8
        if bytes(text)!=outputs[f]: raise ValueError('StreamBytes')
        expected=1 if f in (0,1,3,6) else 5 if k%2 else 3
        if reason!=expected or replacements!=int(f==4) or once!=1: raise ValueError('StreamFinishOnce')


class Stream(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/stream'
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
                path = root/'src/model/stream.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review stream source/model mapping'):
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
        source = (ROOT/'src/model/stream.c').read_text()
        driver = (ROOT/'test/formal_stream.c').read_text()
        mutations = [('correct',source,None),
            ('busy',source.replace('    if (s->busy)\n        return ifn_error(IFN_BUSY, "stream callback active");\n    s->callback',
                '    s->callback'), 'StreamStatus'),
            ('sticky',source.replace('return ifn_error(s->info.error_status, s->info.error_status ?',
                'return ifn_error(IFN_OK, s->info.error_status ?'), 'StreamStatus'),
            ('terminal',source.replace('static void ifn_stream_local_finish(ifn_stream *s, uint32_t reason) {',
                'static void ifn_stream_local_finish(ifn_stream *s, uint32_t reason) {\n    s->info.finish_reason = IFN_STREAM_RUNNING;'), 'StreamTerminal'),
            ('reset-info',source.replace('s->info = (ifn_stream_info)IFN_STREAM_INFO_INIT;', '(void)0;'), 'StreamReset'),
            ('reset-carry',source.replace('s->pending_bytes = s->batch_bytes = s->header_bytes = 0;', '(void)0;'), 'StreamBytes')]
        with tempfile.TemporaryDirectory(prefix='ifn-stream-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/model/stream.c',str(core)))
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
    unittest.main(argv=['formal_stream'])
