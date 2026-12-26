#!/usr/bin/env python3
"""Independent tools oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tools_proof', ROOT / 'tools/formal/tools.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, HOST = ['cc'], [], ROOT/'libinkleberry.a'


JSON_OBJECT = ROOT/'.build/serving-yyjson.o'

def decoded(value):
    try:
        text = bytes.fromhex(value).decode('utf-8')
    except UnicodeDecodeError as error:
        raise ValueError('ToolUTF8') from error
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError('ToolJSON') from error


def decisions(data):
    if data['domain'] != list(range(1152)) or [r[0] for r in data['rows']] != list(range(1152)) or [v['row'][0] for v in data['fragments']] != list(range(63)) or [v['row'][0] for v in data['ids']] != list(range(48)):
        raise ValueError('ToolCoverage')
    for k,rc,f,e,s,p,c,n in data['rows']:
        act,state,part=k%4,k//4%3,k//12%3
        failed,ended,pending=k//36%2,k//72%2,k//144%2
        calls,sections=k//288%2,k//576
        if act==0:
            expected=int(bool(failed or ended or pending or state or not sections))
        elif failed or pending: expected=1
        elif act==2: expected=2 if calls or state==1 or (state==2 and (part==2 or ended)) else 0
        else: expected=0 if act==1 and ended else 1
        if rc!=expected: raise ValueError('ToolPushGate' if act==0 else 'ToolFinishGate')
        closed=act==2 and rc==0 and state==2
        outfailed=int(bool(failed or (act==0 and not ended and not pending and (state or not sections))))
        outended=1 if rc==0 and act in (0,2) else ended
        if (f,e,s,p,c,n)!=(outfailed,outended,0 if closed else state,1 if closed and part==0 else pending,calls,sections+int(closed)):
            raise ValueError('ToolPushGate' if act==0 else 'ToolFinishGate')
    for value in data['fragments']:
        k,rc,offset,pending,emitted,nonempty=value['row']
        total=[8,511,512,513,516,8191,8192][k//9]
        start=[0,total//2,total][k//3%3];kind=k%3+1
        end=start+min(512,total-start)
        if (rc,offset,pending,emitted,nonempty)!=(0,end,0 if end==total else kind,int(kind==3 and end==total),1):
            raise ValueError('ToolFragments')
        delta=decoded(value['hex']);text='{"v":"'+'x'*(total-8)+'"}'
        if kind==3:
            call=delta['tool_calls'][0]
            if call['index']!=0 or call['function']['arguments']!=text[start:end]: raise ValueError('ToolFragments')
            if start==0 and (call['id']!='call_42_0' or call['function']['name']!='calculator'): raise ValueError('ToolIDs')
            if start and ('id' in call or 'name' in call['function']): raise ValueError('ToolFragments')
        elif delta!={('content' if kind==1 else 'reasoning_content'):text[start:end]}:
            raise ValueError('ToolFragments')
    for value in data['ids']:
        k,rc,serial,matches,pending,emitted=value['row'];index=k%8;h=[0,1,64][k//8%3]
        if (rc,serial,matches,pending,emitted)!=(0,h+index,1,0,index+1): raise ValueError('ToolIDs')
        generation=0 if k//24==0 else 2**64-1
        delta=decoded(value['delta'])['tool_calls'][0];message=decoded(value['message'])['tool_calls']
        ids=[c['id'] for c in message]
        expected=[f'call_{generation}_{h+i}' for i in range(index+1)]
        if ids!=expected or delta['id']!=ids[-1] or delta['index']!=index or len(set(ids))!=len(ids): raise ValueError('ToolIDs')
        if any(c['function']!={'name':'calculator','arguments':'{}'} for c in message): raise ValueError('ToolIDs')
    value=data['roundtrip'];calls=[]
    for raw in value['deltas']:
        call=decoded(raw)['tool_calls'][0];index=call['index']
        if index==len(calls):
            calls.append({'id':call['id'],'type':call['type'],'function':{'name':call['function']['name'],'arguments':''}})
        if index>=len(calls): raise ValueError('ToolRoundtrip')
        calls[index]['function']['arguments']+=call['function']['arguments']
    if value['status']!=0 or calls!=decoded(value['message'])['tool_calls'] or len(calls)!=2:
        raise ValueError('ToolRoundtrip')
    if [json.loads(c['function']['arguments']) for c in calls]!=[{'v':'x'*505+'🚚'},{'v':'second'}]: raise ValueError('ToolRoundtrip')
    if data['live']!=0: raise ValueError('ToolOwnership')


class Tools(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/tools'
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
                path = root/'src/serving/tools/inkling.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review tools source/model mapping'):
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
        source=(ROOT/'src/serving/tools/inkling.c').read_text().replace('../media/image.h', str(ROOT/'src/serving/media/image.h'))
        source=source.replace('../../model/mini_geometry.h', str(ROOT/'src/model/mini_geometry.h'))
        driver=(ROOT/'test/formal_tools.c').read_text()
        changes=[('correct',source,None)]
        for name,old,new,failure in [
            ('pending-push','t->failed || t->ended || t->pending','t->failed || t->ended','ToolPushGate'),
            ('pending-finish','t->failed || t->pending','t->failed','ToolFinishGate'),
            ('incomplete-call','t->call_count || t->state == 1','t->state == 1','ToolFinishGate'),
            ('bad-eos','if (t->state || !t->sections)','if (false)','ToolPushGate'),
            ('early-drain','if (t->offset == total)','if (true)','ToolFragments'),
            ('history-id','if (!strcmp(call->id, t->history[i].id))','if (false && !strcmp(call->id, t->history[i].id))','ToolIDs'),
            ('utf8-cut','if (n < left)','if (false && n < left)','ToolUTF8')]:
            self.assertIn(old,source,name)
            changes.append((name,source.replace(old,new,1),failure))
        with tempfile.TemporaryDirectory(prefix='ifn-tools-mutants-') as folder:
            folder=Path(folder)
            media=folder/'image.o'
            proof.require(proof.run(CC+FLAGS+['-std=c11','-O1','-fwrapv','-I'+str(ROOT/'include'),
                '-I'+str(ROOT/'src/model'),'-I'+str(ROOT/'vendor/stb'),'-c',
                ROOT/'src/serving/media/image.c','-o',media]))
            for name,text,failure in changes:
                core=folder/(name+'.c');core.write_text(text)
                test=folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/tools/inkling.c',str(core)))
                binary=folder/name
                command=CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command+=['-I'+str(ROOT/p) for p in ['include','src','src/core','src/model','src/infer','src/platform','src/engine','test','vendor/yyjson']]
                proof.require(proof.run(command+[test,media,JSON_OBJECT,HOST,'-lm','-o',binary]))
                result=proof.run([binary,'--export']);proof.require(result)
                data=json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError,failure): decisions(data)
                else: decisions(data)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--host',type=Path,default=HOST)
    parser.add_argument('--json-object',type=Path,default=JSON_OBJECT)
    args=parser.parse_args()
    CC,FLAGS,HOST,JSON_OBJECT=shlex.split(args.cc),shlex.split(args.flags),args.host.resolve(),args.json_object.resolve()
    unittest.main(argv=['formal_tools'])
