// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {abandonCancelledTurn} from '../tools/pi/cancelled_turn.mjs';
function fake(messages) {
  const entries=messages.map((message,i)=>({type:'message',id:String(i),parentId:i?String(i-1):null,message}));
  let leaf=entries.at(-1)?.id;
  return {entries,getLeafId:()=>leaf,getBranch(){const b=[];for(let e=entries.find(e=>e.id===leaf);e;e=entries.find(x=>x.id===e.parentId)) b.unshift(e);return b;},
    branch(id){assert.ok(entries.some(e=>e.id===id));leaf=id;},resetLeaf(){leaf=null;},
    appendCustomEntry(customType,data){entries.push({type:'custom',id:'marker',parentId:leaf,customType,data});leaf='marker';}};
}
const user=()=>({role:'user',content:'Interrupted discussion'});
const aborted=()=>({role:'assistant',content:[],stopReason:'aborted'});
test('explicit abandonment retains audit entries and removes only the no-tool turn from context',()=>{
  for(const prior of [[],[{role:'user',content:'Keep this'},{role:'assistant',content:[],stopReason:'stop'}]]) {
    const m=fake([...prior,user(),aborted()]),original=structuredClone(m.entries);
    const receipt=abandonCancelledTurn(m);
    assert.deepEqual(m.entries.slice(0,original.length),original);
    assert.deepEqual(m.getBranch().filter(e=>e.type==='message').map(e=>e.message),prior);
    assert.deepEqual(abandonCancelledTurn(m),receipt);assert.equal(m.entries.length,original.length+1);
  }
});
test('completed, errored, active, tool-bearing and partially executed turns fail closed',()=>{
  const tool={type:'toolCall',id:'t',name:'bash',arguments:{command:'touch file'}};
  for(const messages of [[user()], [user(),{...aborted(),stopReason:'stop'}],
    [user(),{...aborted(),stopReason:'error'}], [user(),{...aborted(),content:[tool]}],
    [user(),{role:'assistant',content:[tool],stopReason:'toolUse'},{role:'toolResult',toolCallId:'t'},aborted()]]) {
    const m=fake(messages),before=structuredClone(m.entries),leaf=m.getLeafId();
    assert.throws(()=>abandonCancelledTurn(m),/aborted turn|additional state/);
    assert.deepEqual(m.entries,before);assert.equal(m.getLeafId(),leaf);
  }
});
test('failed persistence restores the previous in-memory leaf',()=>{
  const m=fake([user(),aborted()]),leaf=m.getLeafId();m.appendCustomEntry=()=>{throw new Error('disk full');};
  assert.throws(()=>abandonCancelledTurn(m),/disk full/);assert.equal(m.getLeafId(),leaf);
});
test('real pinned Pi session preserves the cancelled audit branch across disk reopen',
  {skip:!process.env.IFN_PI_CLIENT_ROOT},async()=>{
  const root=process.env.IFN_PI_CLIENT_ROOT;
  const pkg=path.join(root,'node_modules/@mariozechner/pi-coding-agent');
  assert.equal(JSON.parse(fs.readFileSync(path.join(pkg,'package.json'))).version,'0.73.1');
  const {SessionManager}=await import(pathToFileURL(path.join(pkg,'dist/core/session-manager.js')));
  const folder=fs.mkdtempSync(path.join(os.tmpdir(),'ifn-cancel-'));
  try {
    const m=SessionManager.create(folder,folder);
    m.appendMessage({role:'user',content:'Earlier completed task'});
    m.appendMessage({role:'assistant',content:[{type:'text',text:'Earlier result'}],stopReason:'stop'});
    m.appendMessage(user());m.appendMessage(aborted());
    const file=m.getSessionFile(),bytes=fs.readFileSync(file),entries=structuredClone(m.getEntries());
    const receipt=abandonCancelledTurn(m);
    assert.ok(fs.readFileSync(file).subarray(0,bytes.length).equals(bytes));
    const reopened=SessionManager.open(file);
    assert.deepEqual(reopened.getEntries().slice(0,entries.length),entries);
    assert.deepEqual(reopened.buildSessionContext().messages,entries.filter(e=>e.type==='message').slice(0,2).map(e=>e.message));
    assert.deepEqual(abandonCancelledTurn(reopened),receipt);
    reopened.appendMessage({role:'user',content:'Repair cube now'});
    assert.equal(SessionManager.open(file).buildSessionContext().messages.at(-1).content,'Repair cube now');
  } finally {fs.rmSync(folder,{recursive:true,force:true});}
});
