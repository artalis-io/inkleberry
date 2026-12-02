#!/usr/bin/env python3
"""Independent budget oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('budget_proof', ROOT / 'tools/formal/budget.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST, INFER = ['cc'], [], ROOT/'libinkleberry.a', ROOT/'libinkleberry-infer.a'


def decisions(data):
    h,maximum=data['header'],data['size_max']
    domain = [[p,c,l] for p in range(7) for c in range(4) for l in range(5)]
    if h not in (8,16,32) or maximum != 2**64-1:
        raise ValueError('BudgetABI')
    if data['domain'] != domain or [r[:3] for r in data['rows']] != domain:
        raise ValueError('BudgetCoverage')
    payloads=[0,1,h-1,h,maximum-h,maximum-h+1,maximum]
    currents=[0,h,h+1,maximum]
    limits=[0,h,h+1,2*h,maximum]
    for p,c,l,called,charge,restored,null in data['rows']:
        total=h+payloads[p]
        expected=total<=maximum and currents[c]<=limits[l] and total<=limits[l]-currents[c]
        if called != int(expected):
            raise ValueError('BudgetAdmission')
        if charge != 1:
            raise ValueError('BudgetCharge')
        if restored != 1 or null != 1:
            raise ValueError('BudgetRollback')
    if data['release'] != [[0,1,1,1,1],[1,1,1,1,1]]:
        raise ValueError('BudgetReleaseOrder')


def contention(data):
    if data != {'owners':1,'calls':1,'charged':1,'refunded':1}:
        raise ValueError('BudgetRetry')


class Budget(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/budget'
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
                path = root/'src/infer/infer.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review budget source/model mapping'):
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
        source = (ROOT/'src/infer/infer.c').read_text()
        driver = (ROOT/'test/formal_budget.c').read_text()
        mutations = [('correct',source,None),
            ('overflow',source.replace('if (!ifn_size_add(sizeof(ifn_infer_allocation), bytes, &total))\n        return NULL;',
                'total = sizeof(ifn_infer_allocation) + bytes;'), 'BudgetAdmission'),
            ('header',source.replace('ifn_size_add(sizeof(ifn_infer_allocation), bytes, &total)',
                'ifn_size_add(0, bytes, &total)'), 'BudgetAdmission'),
            ('rollback',source.replace('        atomic_fetch_sub_explicit(&b->live, total, memory_order_relaxed);\n        return NULL;',
                '        return NULL;'), 'BudgetRollback'),
            ('early-free',source.replace('    b->upstream.release(b->upstream.context, p);\n    atomic_fetch_sub_explicit(&b->live, total, memory_order_relaxed);',
                '    atomic_fetch_sub_explicit(&b->live, total, memory_order_relaxed);\n    b->upstream.release(b->upstream.context, p);'), 'BudgetReleaseOrder'),
            ('no-retry',source.replace('    do {\n        if (old > b->limit',
                '    {\n        if (old > b->limit').replace(
                '    } while (!atomic_compare_exchange_weak_explicit',
                '    } if (!atomic_compare_exchange_weak_explicit').replace(
                'memory_order_relaxed, memory_order_relaxed));',
                'memory_order_relaxed, memory_order_relaxed)) return NULL;'), 'BudgetRetry')]
        with tempfile.TemporaryDirectory(prefix='ifn-budget-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/infer/infer.c',str(core)))
                binary = folder/name
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test']]
                result = proof.run(command+[test,ROOT/'test/infer_mock.c',INFER,HOST,'-lm','-o',binary])
                proof.require(result)
                result = proof.run([binary,'--contention-export' if failure == 'BudgetRetry' else '--export'])
                proof.require(result)
                data = json.loads(result.stdout)
                if failure == 'BudgetRetry':
                    with self.assertRaisesRegex(ValueError,'BudgetRetry'):
                        contention(data)
                    self.assertEqual(data, {'owners':0,'calls':0,'charged':0,'refunded':1})
                elif failure:
                    with self.assertRaisesRegex(ValueError,failure):
                        decisions(data)
                else:
                    decisions(data)
                    result = proof.run([binary,'--contention-export'])
                    proof.require(result)
                    contention(json.loads(result.stdout))




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--infer',type=Path,default=INFER)
    parser.add_argument('--host',type=Path,default=HOST)
    args = parser.parse_args()
    CC, FLAGS, HOST, INFER = shlex.split(args.cc), shlex.split(args.flags), args.host.resolve(), args.infer.resolve()
    unittest.main(argv=['formal_budget'])
