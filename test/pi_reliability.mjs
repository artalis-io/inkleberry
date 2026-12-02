// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import {test} from 'node:test';
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {Budget,LoopRecovery,recoveryPrompt,canonical,auditHistory,verifyReplay,failureSignals} from '../tools/pi/reliability_policy.mjs';
const body=()=>({tools:[{function:{name:'read'}}],messages:[{role:'user',content:[{type:'text',text:'read file'}]},
 {role:'assistant',content:null,tool_calls:[{id:'call_a',function:{name:'read',arguments:'{"path":"a.js"}'}}]},
 {role:'tool',tool_call_id:'call_a',content:'file bytes'}]});
test('request and elapsed budgets fail before more work is admitted',()=>{
 let now=0;const b=new Budget({requests:2,seconds:1,now:()=>now});b.request();b.request();assert.throws(()=>b.request(),/request-budget/);assert.equal(b.requests,2);
 const t=new Budget({seconds:1,now:()=>now});now=1000;assert.throws(()=>t.request(),/time-budget/);assert.equal(t.requests,0);
});
test('identical calls/results trip even with interleaved reads',()=>{
 const b=new Budget();b.result('read',{path:'a'},'same','v1');b.result('read',{path:'b'},'other','v1');b.result('read',{path:'a'},'same','v1');
 assert.throws(()=>b.result('read',{path:'a'},'same','v1'),/tool-loop/);
});
test('actual file or output changes permit legitimate rechecks',()=>{
 const b=new Budget();for(let n=0;n<5;n++) b.result('read',{path:'a'},'same','version-'+n);
 const c=new Budget();for(let n=0;n<5;n++) c.result('bash',{command:'node --test'},'different-'+n,'v1');
 assert.equal(b.reason,null);assert.equal(c.reason,null);
});
test('argument key ordering cannot evade repetition detection',()=>{
 const b=new Budget();b.result('edit',{x:1,y:2},{ok:1},'v1');b.result('edit',{y:2,x:1},{ok:1},'v1');assert.throws(()=>b.result('edit',{x:1,y:2},{ok:1},'v1'),/tool-loop/);
 assert.equal(canonical({b:2,a:1}),'{"a":1,"b":2}');
});
test('real tool history is correlated and retained on replay',()=>{
 const b=body();assert.equal(auditHistory(b).calls,1);verifyReplay(b.messages,[...b.messages,{role:'user',content:'continue'}]);
 const missing=body();missing.messages.pop();assert.throws(()=>auditHistory(missing),/unresolved/);
 const wrong=body();wrong.messages[2].tool_call_id='other';assert.throws(()=>auditHistory(wrong),/wrong/);
 const duplicate=body();duplicate.messages.push({...duplicate.messages[2]});assert.throws(()=>auditHistory(duplicate),/wrong/);
 const invalid=body();invalid.messages[1].tool_calls[0].function.arguments='[]';assert.throws(()=>auditHistory(invalid),/invalid arguments/);
 const undeclared=body();undeclared.tools=[];assert.throws(()=>auditHistory(undeclared),/identity/);
 const deleted=structuredClone(b.messages);deleted[0].content='wrong';assert.throws(()=>verifyReplay(b.messages,deleted),/changed/);
});

test('piped commands cannot hide observed npm and test failures',()=>{
 const signals=failureSignals({content:[{type:'text',text:'npm error Missing script: "verify"\nnot ok 1 - multiplication\n# fail 1\n'}]});
 assert.equal(signals.missing_script,true);assert.equal(signals.failed_tests,true);
 const clean=failureSignals({content:[{type:'text',text:'ok 1 - multiplication\n# fail 0\n'}]});
 assert.equal(clean.failed_tests,false);assert.equal(clean.missing_script,false);
});

test('captured real Pi tool loop stops at the third unchanged result',()=>{
 const fixture=JSON.parse(fs.readFileSync(new URL('./fixtures/pi-repeated-tool-loop.json',import.meta.url)));
 assert.equal(fixture.calls.length,3);const b=new Budget();
 for(const call of fixture.calls.slice(0,2)) b.result(call.name,call.args,call.result,'unchanged');
 const last=fixture.calls.at(-1);assert.throws(()=>b.result(last.name,last.args,last.result,'unchanged'),/tool-loop/);
});

function trip(b,workspace='v1') {
 b.result('read',{path:'a'},'same',workspace);b.result('read',{path:'a'},'same',workspace);
 assert.throws(()=>b.result('read',{path:'a'},'same',workspace),/tool-loop/);
}
const feedback=()=>[{role:'user',content:[{type:'text',text:recoveryPrompt}]}];
test('default policy retains fail-closed loop behavior',()=>{
 const b=new Budget(),r=new LoopRecovery();trip(b);
 assert.throws(()=>r.begin(b,'v1'),/tool-loop/);assert.equal(r.used,false);
 assert.throws(()=>b.request(),/tool-loop/);
 assert.throws(()=>new LoopRecovery('unbounded'),/unknown/);
});
test('one visible correction admits changed workspace and normal completion',()=>{
 const b=new Budget(),r=new LoopRecovery('correct-once');b.request();trip(b);
 assert.equal(r.begin(b,'v1'),recoveryPrompt);assert.equal(b.requests,1);
 r.request('v1',feedback());b.request();r.finish('v2');assert.equal(r.phase,'progressed');
 b.result('edit',{path:'a'},'changed','v2');b.request();assert.equal(b.requests,3);
});
test('missing feedback, text-only answers and another read do not count as progress',()=>{
 for(const kind of ['missing','final','reread']) {
  const b=new Budget(),r=new LoopRecovery('correct-once');trip(b);r.begin(b,'v1');
  if(kind==='missing') assert.throws(()=>r.request('v1',[]),/feedback-missing/);
  else {
   r.request('v1',feedback());
   assert.throws(()=>kind==='final'?r.finish('v1'):r.request('v1',feedback()),/no-progress/);
  }
 }
});
test('correction never resets elapsed time or request limits',()=>{
 let now=0;const b=new Budget({now:()=>now,seconds:1}),r=new LoopRecovery('correct-once');
 trip(b);now=1000;assert.throws(()=>r.begin(b,'v1'),/time-budget/);
 const q=new Budget({requests:1});q.request();trip(q);
 assert.throws(()=>new LoopRecovery('correct-once').begin(q,'v1'),/request-budget/);
 assert.equal(q.requests,1);
});
test('second loop fails even after successful progress',()=>{
 const b=new Budget(),r=new LoopRecovery('correct-once');trip(b);r.begin(b,'v1');
 r.request('v1',feedback());r.finish('v2');
 trip(b,'v2');assert.throws(()=>r.begin(b,'v2'),/tool-loop/);assert.equal(r.used,true);
});
test('same loop after correction fails immediately; failure results are not success',()=>{
 const b=new Budget(),r=new LoopRecovery('correct-once');trip(b);r.begin(b,'v1');r.request('v1',feedback());
 assert.throws(()=>b.result('read',{path:'a'},'same','v1'),/tool-loop/);
 assert.throws(()=>r.begin(b,'v1'),/tool-loop/);
 const e=new Budget();for(let i=0;i<2;i++) e.result('bash',{}, {isError:true},'v1');
 assert.throws(()=>e.result('bash',{}, {isError:true},'v1'),/tool-loop/);
});

test('Node spec reporter failures survive a zero-exit pipe without false success',()=>{
 for(const prefix of ['#','ℹ']) {
  const failed=failureSignals({content:[{type:'text',text:`${prefix} tests 1\n${prefix} pass 0\n${prefix} fail 1\n`}]});
  assert.equal(failed.failed_tests,true);
  assert.equal(failureSignals({content:[{type:'text',text:`${prefix} fail 0\n`}]}).failed_tests,false);
 }
 assert.equal(failureSignals({content:[{type:'text',text:'a message about fail 1 is not a test summary'}]}).failed_tests,false);
});
