// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Pure qualification policy. No SDK, network, provider or production imports.
import {createHash} from 'node:crypto';
export function canonical(value) {
  if (Array.isArray(value)) return '['+value.map(canonical).join(',')+']';
  if (value && typeof value==='object')
    return '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+canonical(value[k])).join(',')+'}';
  return JSON.stringify(value);
}
export function digest(value) {return createHash('sha256').update(canonical(value)).digest('hex');}
export class Budget {
  constructor({requests=16,seconds=120,repetitions=3,now=()=>performance.now()}={}) {
    this.limit=requests;this.seconds=seconds;this.repetitions=repetitions;this.now=now;
    this.started=now();this.requests=0;this.calls=new Map();this.workspace=null;this.reason=null;
  }
  check() {
    if (!this.reason && this.now()-this.started>=this.seconds*1000) this.reason='time-budget';
    if (this.reason) throw new Error(this.reason);
  }
  request() {
    this.check();
    if (this.requests>=this.limit) {this.reason='request-budget';throw new Error(this.reason);}
    this.requests++;
  }
  resumeLoop() {
    if(this.reason!=='tool-loop') throw new Error(this.reason||'no tool loop');
    this.reason=null;this.check();
    if(this.requests>=this.limit) {this.reason='request-budget';throw new Error(this.reason);}
    // Preserve elapsed time, admitted requests and all repeated-call counters.
  }
  result(name,args,result,workspace) {
    this.check();
    if(this.workspace!==workspace) {this.calls.clear();this.workspace=workspace;}
    const signature=digest({name,args,result});
    const repeats=(this.calls.get(signature)||0)+1;
    this.calls.set(signature,repeats);
    if(repeats>=this.repetitions) {this.reason='tool-loop';throw new Error(this.reason);}
  }
}
export const recoveryPrompt='[Pi bounded recovery] The last tool call repeated three times with identical results and no workspace change. Use the source and errors already supplied to fix the task. Make the necessary source edit now, then run the existing tests. Do not repeat unchanged reads or merely describe a fix. Only one corrective turn is allowed; without a workspace content change the run will stop.';
export class LoopRecovery {
  constructor(policy='stop') {
    if(!['stop','correct-once'].includes(policy)) throw new Error('unknown recovery policy');
    this.policy=policy;this.used=false;this.phase='idle';this.workspace=null;
  }
  begin(budget,workspace) {
    if(this.policy!=='correct-once' || this.used) throw new Error(budget.reason||'recovery-unavailable');
    budget.resumeLoop();this.used=true;this.phase='queued';this.workspace=workspace;
    return recoveryPrompt;
  }
  request(workspace,messages) {
    if(this.phase==='queued') {
      const last=messages.at(-1);
      const text=typeof last?.content==='string'?last.content:
        (last?.content||[]).filter(p=>p.type==='text').map(p=>p.text).join('');
      if(last?.role!=='user' || text!==recoveryPrompt) throw new Error('recovery-feedback-missing');
      this.phase='checking';
    } else this.finish(workspace);
  }
  finish(workspace) {
    if(this.phase==='queued' || this.phase==='checking') {
      if(this.phase==='queued' || workspace===this.workspace) throw new Error('recovery-no-progress');
      this.phase='progressed';
    }
  }
}

export function auditHistory(body) {
  if(!Array.isArray(body.messages) || !body.messages.length) throw new Error('missing messages');
  const names=new Set((body.tools||[]).map(t=>t.function?.name));
  const calls=new Map();
  for(const m of body.messages) {
    if(m.role!=='tool' && [...calls.values()].some(c=>!c.done)) throw new Error('unresolved tool result');
    for(const call of m.tool_calls||[]) {
      if(m.role!=='assistant' || !call.id || calls.has(call.id) || !names.has(call.function?.name)) throw new Error('invalid tool identity');
      const args=JSON.parse(call.function.arguments);
      if(!args || typeof args!=='object' || Array.isArray(args)) throw new Error('invalid arguments');
      calls.set(call.id,{name:call.function.name,done:false});
    }
    if(m.role==='tool') {
      const call=calls.get(m.tool_call_id);
      if(!call || call.done || (m.name && m.name!==call.name)) throw new Error('wrong tool result');
      call.done=true;
    }
  }
  if([...calls.values()].some(c=>!c.done)) throw new Error('unresolved tool result');
  return {messages:body.messages.length,calls:calls.size,history_sha256:digest(body.messages)};
}
export function verifyReplay(previous,current) {
  if(!previous) return;
  if(current.length<previous.length || canonical(current.slice(0,previous.length))!==canonical(previous))
    throw new Error('outgoing history changed or disappeared');
}

export function failureSignals(result) {
  const text=(result?.content||[]).filter(p=>p.type==='text').map(p=>p.text).join('\n');
  return {missing_script:/Missing script:[^\n]*verify/i.test(text),
    failed_tests:/\bnot ok \d|^(?:#|ℹ) fail [1-9]\d*\s*$/m.test(text)};
}
