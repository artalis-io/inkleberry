#!/usr/bin/env python3
"""Independent deadlines oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('deadlines_proof', ROOT / 'tools/formal/deadlines.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST = ['cc'], [], ROOT/'libinkleberry.a'


def decisions(data):
    if [r[0] for r in data['schedules']]!=list(range(64)) or [r[0] for r in data['races']]!=list(range(2)) or [r[0] for r in data['arithmetic']]!=list(range(147)):
        raise ValueError('DeadlineCoverage')
    for r in data['schedules']:
        k,reason,called,cancelled,clean,live,retained,released,stale,untouched,runs=r
        stage=k%4;cause=2 if k//4%2==0 else 1;fail=k//8%2;detached=k//16%2
        expected=cause if stage<2 else 3 if fail else 0
        if (reason,called,cancelled)!=(expected,int(stage!=0),int(stage==1)):
            raise ValueError('DeadlineSettlement')
        if (clean,live,retained,released,runs)!=(1-fail,1,int(not(detached and not fail)),1,int(stage!=0)):
            raise ValueError('DeadlineOwnership')
        if (stale,untouched)!=(1,1): raise ValueError('DeadlineReuse')
    for k,late,reason,cancelled,clean in data['races']:
        if (late,reason,cancelled,clean)!=(1,2 if k==0 else 1,1,1):
            raise ValueError('DeadlineCallback')
    m=2**64-1
    for k,accepted,queue in data['arithmetic']:
        now=[0,1,1000,m-101,m-100,m-1,m][k//21]
        wait=[1,100,m][k//7%3]
        deadline=[0,1,1000,now,max(0,now-1),min(m,now+1),m][k%7]
        expected=now>0 and deadline>now and now+wait<=m
        if (accepted,queue)!=(int(expected),min(now+wait,deadline) if expected else 0):
            raise ValueError('DeadlineArithmetic')

    if [r[0] for r in data['transport']] != list(range(35)):
        raise ValueError('TransportDeadlineCoverage')
    for k,n,w,ok,cutoff in data['transport']:
        if n != [0,1,1000,m-22,m-21,m-1,m][k//5] or w != [0,1,20,2**31-1,2**32-1][k%5]:
            raise ValueError('TransportDeadlineCoverage')
        expected = w>0 and n+w+1<=m
        if (ok,cutoff)!=(int(expected),n+w+1 if expected else 0):
            raise ValueError('TransportDeadlineArithmetic')


class Deadlines(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/deadlines'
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
                with self.assertRaisesRegex(ValueError, 'Review deadlines source/model mapping'):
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
        source=(ROOT/'src/serving/core.c').read_text()
        driver=(ROOT/'test/formal_deadlines.c').read_text()
        changes=[('correct',source,None)]
        for name,old,new,failure in [
            ('strict','e->deadline_ns <= now','e->deadline_ns < now','DeadlineArithmetic'),
            ('overflow','s->config.queue_wait_ns > UINT64_MAX - now','false','DeadlineArithmetic'),
            ('cap','if (j->queue_deadline > e->deadline_ns)','if (false)','DeadlineArithmetic'),
            ('first-cause','atomic_compare_exchange_strong(&j->reason, &expected, reason);','atomic_store(&j->reason, reason); (void)expected;','DeadlineSettlement'),
            ('late-success','if (j->late_reason && r.native_status == IFN_OK && atomic_load(&s->healthy))','if (false && j->late_reason && r.native_status == IFN_OK && atomic_load(&s->healthy))','DeadlineSettlement'),
            ('callback-cause','j->late_reason && r.native_status == IFN_OK &&','j->late_reason &&','DeadlineCallback'),
            ('stale','j->used && j->generation == id.generation','j->used','DeadlineReuse')]:
            self.assertIn(old,source,name)
            changes.append((name,source.replace(old,new,1),failure))
        with tempfile.TemporaryDirectory(prefix='ifn-deadline-mutants-') as folder:
            folder=Path(folder)
            for name,text,failure in changes:
                core=folder/(name+'.c');core.write_text(text)
                test=folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(core)).replace('../src/serving/transports/keel/deadline.h',str(ROOT/'src/serving/transports/keel/deadline.h')))
                binary=folder/name
                command=CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command+=['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test']]
                proof.require(proof.run(command+[test,HOST,'-lm','-o',binary]))
                result=proof.run([binary,'--export']);proof.require(result)
                data=json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError,failure): decisions(data)
                else: decisions(data)

    def test_transport_cutoff_mutants(self):
        header=(ROOT/'src/serving/transports/keel/deadline.h').read_text()
        driver=(ROOT/'test/formal_deadlines.c').read_text()
        with tempfile.TemporaryDirectory(prefix='ifn-transport-cutoff-') as folder:
            folder=Path(folder)
            for name,text in [('floor',header.replace('(uint64_t)timeout_ms + 1','(uint64_t)timeout_ms + 0')),
                              ('overflow',header.replace('now_ms > UINT64_MAX - extra','false'))]:
                self.assertNotEqual(text,header)
                path=folder/(name+'.h');path.write_text(text)
                test=folder/(name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(ROOT/'src/serving/core.c')).replace('../src/serving/transports/keel/deadline.h',str(path)))
                binary=folder/name
                command=CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command+=['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test']]
                proof.require(proof.run(command+[test,HOST,'-lm','-o',binary]))
                result=proof.run([binary,'--export']);proof.require(result)
                with self.assertRaisesRegex(ValueError,'TransportDeadlineArithmetic'):
                    decisions(json.loads(result.stdout))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--host',type=Path,default=HOST)
    args=parser.parse_args()
    CC,FLAGS,HOST=shlex.split(args.cc),shlex.split(args.flags),args.host.resolve()
    unittest.main(argv=['formal_deadlines'])
