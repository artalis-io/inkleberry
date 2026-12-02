#!/usr/bin/env python3
"""Independent preparation oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('preparation_proof', ROOT / 'tools/formal/preparation.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST, INFER = ['cc'], [], ROOT/'libinkleberry.a', ROOT/'libinkleberry-infer.a'


def decisions(data):
    if data['domain'] != list(range(32)) or [r[0] for r in data['rows']] != list(range(32)):
        raise ValueError('PreparationCoverage')
    for mask,prep,creates,runs,closes,bad,reason,healthy in data['rows']:
        stop,failed,expired,outcome = bool(mask&1),bool(mask&2),bool(mask&4),mask//8
        eligible = not (stop or failed or expired)
        if prep != int(not stop):
            raise ValueError('PreparationGate')
        if creates != int(eligible):
            raise ValueError('StopGate' if stop or expired else 'PreparationGate')
        if runs != int(eligible and outcome==0) or bad:
            raise ValueError('PublicationGate')
        if closes != int(eligible and outcome in (0,3)):
            raise ValueError('CleanupGate')
        expected = 1 if stop else 2 if expired else 3 if failed else 0 if outcome==0 else 3 if outcome==1 else 4
        if reason != expected or healthy != int(not (eligible and outcome>=2)):
            raise ValueError('OutcomeDisposition')


class Preparation(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/preparation'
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
                path = root/'src/serving/core.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review preparation source/model mapping'):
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
        source = (ROOT/'src/serving/core.c').read_text()
        driver = (ROOT/'test/formal_preparation.c').read_text()
        mutations = [('correct',source,None),
            ('prepare',source.replace('if (!atomic_load(&j->reason) && !r.native_status)',
                'if (!atomic_load(&j->reason))'),'PreparationGate'),
            ('stop',source.replace('if (!atomic_load(&j->reason) && !r.native_status)',
                'if (!r.native_status)'),'StopGate'),
            ('publish',source.replace('if (request && r.native_status == IFN_OK)',
                'if (request)'),'PublicationGate')]
        with tempfile.TemporaryDirectory(prefix='ifn-preparation-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(core)))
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
    unittest.main(argv=['formal_preparation'])
