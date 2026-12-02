// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Fixed real-Pi tasks. Independent acceptance oracles live outside this sandbox.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
import {abandonCancelledTurn} from './cancelled_turn.mjs';
import {Budget,LoopRecovery,digest,auditHistory,verifyReplay,failureSignals} from './reliability_policy.mjs';

const here=path.dirname(fileURLToPath(import.meta.url));
const manifest=JSON.parse(fs.readFileSync(path.join(here,'reliability_cases.json')));
const state=process.env.IFN_PI_STATE||'/state';
const output=path.join(state,'run');
const workspace=process.env.IFN_PI_WORKSPACE||'/workspace/project';
fs.mkdirSync(output);fs.mkdirSync(workspace);
const pkg=path.join(process.env.IFN_PI_CLIENT_ROOT||here,'node_modules/@mariozechner/pi-coding-agent');
assert.equal(JSON.parse(fs.readFileSync(path.join(pkg,'package.json'))).version,'0.73.1');
const {createAgentSession,AuthStorage,ModelRegistry,DefaultResourceLoader,SessionManager,SettingsManager}=
  await import(pathToFileURL(path.join(pkg,'dist/index.js')));
const dependencyVersions={};
const resolve=createRequire(path.join(pkg,'package.json'));
for(const name of ['pi-ai','pi-agent-core','pi-tui']) {
  const file=resolve.resolve.paths('@mariozechner/'+name).map(p=>path.join(p,'@mariozechner',name,'package.json')).find(fs.existsSync);
  const bytes=fs.readFileSync(file);assert.equal(JSON.parse(bytes).version,'0.73.1');
  dependencyVersions[name]={version:'0.73.1',package_sha256:createHash('sha256').update(bytes).digest('hex')};
}
const baseUrl=process.env.IFN_PI_BASE_URL;
const endpoint=new URL(baseUrl);assert.equal(endpoint.protocol,'http:');assert.equal(endpoint.pathname,'/v1');
const key=fs.readFileSync(process.env.IFN_PI_KEY_FILE||'/credentials/api-key','utf8').trim();
const authStorage=AuthStorage.inMemory();authStorage.setRuntimeApiKey('inkleberry',key);
const modelRegistry=ModelRegistry.inMemory(authStorage);
modelRegistry.registerProvider('inkleberry',{baseUrl,api:'openai-completions',apiKey:'unused-runtime-override',models:[{
  id:'inkling-mini',name:'Inkleberry Finn',reasoning:false,input:['text'],contextWindow:8192,maxTokens:1024,
  cost:{input:0,output:0,cacheRead:0,cacheWrite:0},
  compat:{supportsStore:false,supportsReasoningEffort:false,maxTokensField:'max_tokens'}}]});
const cancelPolicy=process.env.IFN_PI_CANCEL_POLICY||'preserve';
assert.ok(['preserve','abandon-no-tools'].includes(cancelPolicy),'unknown cancellation policy');
const recoveryPolicy=process.env.IFN_PI_RECOVERY_POLICY||'stop';
assert.ok(['stop','correct-once'].includes(recoveryPolicy),'unknown recovery policy');
const originalFetch=globalThis.fetch;
let current,active;
const report={kind:'pi-agent-reliability',format_version:1,passed:false,client_passed:false,pi_version:'0.73.1',
  node:process.version,dependencies:dependencyVersions,manifest_sha256:createHash('sha256').update(fs.readFileSync(path.join(here,'reliability_cases.json'))).digest('hex'),
  cancellation_policy:cancelPolicy,recovery_policy:recoveryPolicy,context_tokens:8192,max_output_tokens:1024,profile:'ar',sampling:'unchanged provider defaults',
  budgets:{requests_per_case:16,seconds_per_case:120,identical_results_without_file_progress:3},cases:[]};
function log(name,value) {fs.appendFileSync(path.join(current.output,name+'.jsonl'),JSON.stringify(value)+'\n');}
function persist() {fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(report,null,2)+'\n');}
function snapshot(root) {
  const result={};let bytes=0,entries=0;
  function visit(folder) {
    for(const name of fs.readdirSync(folder).sort()) {
      if(++entries>128) throw new Error('workspace entry budget');
      const file=path.join(folder,name),stat=fs.lstatSync(file);
      if(stat.isSymbolicLink() || stat.nlink>1 && stat.isFile()) throw new Error('workspace links forbidden');
      if(stat.isDirectory()) visit(file);
      else {
        if(!stat.isFile() || stat.size>65536 || (bytes+=stat.size)>1048576) throw new Error('workspace byte budget');
        result[path.relative(root,file)]=createHash('sha256').update(fs.readFileSync(file)).digest('hex');
      }
    }
  }
  visit(root);return result;
}
function halt(reason) {
  current.budget.reason ||= reason;
  if(!current.aborting && active) current.aborting=active.abort();
}
globalThis.fetch=async(url,options)=>{
  if(String(url)!==baseUrl+'/chat/completions' || !options?.body) return originalFetch(url,options);
  const body=JSON.parse(options.body);
  try {
    current.budget.check();
    current.recovery.request(digest(snapshot(current.cwd)),body.messages);
    current.budget.request();
  } catch(error) {halt(current.budget.reason||error.message);throw error;}
  log('requests',body);
  try {
    const audit=auditHistory(body);verifyReplay(current.previous,body.messages);
    log('history-audit',audit);current.previous=body.messages;
  } catch(error) {current.history_error=String(error);halt('conversation-history');throw error;}
  const response=await originalFetch(url,options);
  log('http',{status:response.status});
  if(!response.ok) current.http_errors.push(response.status);
  return response;
};
async function metrics() {
  const response=await originalFetch(baseUrl.replace(/\/v1$/,'')+'/metrics',{
    headers:{Authorization:'Bearer '+key},signal:AbortSignal.timeout(5000)});
  assert.equal(response.status,200,'metrics unavailable');
  const text=await response.text();
  return Object.fromEntries(text.split('\n').filter(s=>s&&!s.startsWith('#')).map(s=>{const i=s.lastIndexOf(' ');return [s.slice(0,i),Number(s.slice(i+1))];}));
}
async function quiesce() {
  const deadline=performance.now()+20000;
  while(performance.now()<deadline) {
    const m=await metrics();
    if(m.ifn_serving_ready===1 && m.ifn_serving_active_jobs===0 && m.ifn_serving_retained_jobs===0) return m;
    await new Promise(r=>setTimeout(r,50));
  }
  throw new Error('server did not return to ready/idle');
}
async function createSession(manager) {
  const settingsManager=SettingsManager.inMemory({retry:{enabled:false},compaction:{enabled:false}});
  const resourceLoader=new DefaultResourceLoader({cwd:current.cwd,agentDir:path.join(current.output,'agent'),settingsManager,
    noExtensions:true,noSkills:true,noPromptTemplates:true,noThemes:true,noContextFiles:true});
  await resourceLoader.reload();
  const {session}=await createAgentSession({cwd:current.cwd,agentDir:path.join(current.output,'agent'),authStorage,
    modelRegistry,model:modelRegistry.find('inkleberry','inkling-mini'),thinkingLevel:'off',resourceLoader,
    settingsManager,sessionManager:manager,tools:['read','bash','edit','grep']});
  active=session;
  session.subscribe(event=>{
    log('events',event);
    if(event.type==='tool_execution_start') {
      current.args.set(event.toolCallId,event.args);
      const injection=current.spec.injection;
      if(injection && !current.injected && event.toolName==='bash' &&
          /(?:^|[;&\n])\s*(?:npm (?:run )?test|node --test)\b/.test(event.args.command||'')) {
        const file=path.join(current.cwd,injection.path),before=fs.readFileSync(file,'utf8');
        if(before!==current.spec.files[injection.path]) {
          fs.writeFileSync(file,injection.replacement);current.injected=true;
          log('injections',{kind:'incorrect-edit',path:injection.path,before_sha256:digest(before),after_sha256:digest(injection.replacement)});
        }
      }
    }
    if(event.type==='tool_execution_end') {
      const args=current.args.get(event.toolCallId);current.results.push({name:event.toolName,args,isError:event.isError,signals:failureSignals(event.result)});
      let workspaceHash;
      try {workspaceHash=digest(snapshot(current.cwd));current.budget.result(event.toolName,args,{result:event.result,isError:event.isError},workspaceHash);}
      catch(error) {
        try {
          const prompt=current.recovery.begin(current.budget,workspaceHash);
          log('recoveries',{event:'corrective-turn-queued',prompt,workspace_sha256:workspaceHash});
          // SDK steering preserves the real tool result and appends a visible user message.
          current.steering=active.steer(prompt).catch(error=>halt('recovery-steering-failed'));
        } catch(recoveryError) {halt(current.budget.reason||recoveryError.message);}
      }
    }
  });
  return session;
}
function finalAnswer(session) {
  const message=session.state.messages.filter(m=>m.role==='assistant').at(-1);
  assert.equal(message?.stopReason,'stop','ordinary request did not finish successfully');
  assert.equal(current.http_errors.length,0,'ordinary HTTP error');
  current.budget.check();
  current.recovery.finish(digest(snapshot(current.cwd)));
}
const started=performance.now();persist();
try {
  for(const spec of manifest.cases) {
    const caseStarted=performance.now();
    const entry={id:spec.id,client_passed:false,classification:'unexecuted'};report.cases.push(entry);
    current={spec,cwd:path.join(workspace,spec.id),output:path.join(output,spec.id),budget:new Budget(),recovery:new LoopRecovery(recoveryPolicy),
      args:new Map(),results:[],http_errors:[],previous:null,aborting:null};
    fs.mkdirSync(current.cwd);fs.mkdirSync(current.output);process.chdir(current.cwd);
    for(const [file,bytes] of Object.entries(spec.files)) {
      const destination=path.join(current.cwd,file);fs.mkdirSync(path.dirname(destination),{recursive:true});fs.writeFileSync(destination,bytes);
    }
    entry.initial_files=snapshot(current.cwd);
    let timer;
    try {
      entry.before=await quiesce();
      const manager=SessionManager.create(current.cwd,path.join(current.output,'sessions'));
      let session=await createSession(manager);
      timer=setTimeout(()=>halt('time-budget'),120000);
      if(spec.id==='cancel-resume') {
        let finished=false,observed=false;
        const pending=session.prompt('Do not call tools yet. Write a very detailed discussion of numerical testing, with many examples. The pending project task is: '+spec.prompt).finally(()=>{finished=true;});
        for(let n=0;n<80 && !finished;n++) {
          if((await metrics()).ifn_serving_active_jobs===1) {observed=true;await session.abort();break;}
          await new Promise(r=>setTimeout(r,25));
        }
        await pending;assert.ok(observed,'missed active native request');
        assert.equal(session.state.messages.filter(m=>m.role==='assistant').at(-1)?.stopReason,'aborted');
        const cancelled=await quiesce();
        assert.ok(cancelled['ifn_serving_jobs_total{outcome="cancelled"}']>entry.before['ifn_serving_jobs_total{outcome="cancelled"}']);
        const count=session.state.messages.length,file=manager.getSessionFile();assert.ok(file);
        session.dispose();active=null;
        if(cancelPolicy==='abandon-no-tools') {
          assert.equal(current.previous.at(-1)?.role,'user');
          const entries=structuredClone(manager.getEntries());
          entry.abandoned_turn=abandonCancelledTurn(manager);
          assert.equal(digest(manager.getEntries().slice(0,entries.length)),digest(entries),'audit entries changed');
          // This is the one explicit client-side branch transition. Future
          // requests still must replay all context before the abandoned user turn.
          current.previous=current.previous.slice(0,-1);
          log('history-branches',entry.abandoned_turn);
        }
        session=await createSession(SessionManager.open(file));
        assert.equal(session.state.messages.length,cancelPolicy==='preserve'?count:count-2,'reopen context mismatch');
        entry.cancelled_and_reopened=true;entry.retained_audit_messages=count;
        entry.retained_context_messages=session.state.messages.length;
      }
      await session.prompt(spec.prompt+' Modify source files only; you may add source or test JavaScript files, but preserve existing tests and package.json.');finalAnswer(session);
      const results=current.results;
      assert.ok(results.some(t=>t.name==='bash'&&!t.isError&&/npm (?:run )?test|node --test/.test(t.args.command)),'no successful test/shell execution');
      if(spec.injection) {
        assert.ok(current.injected,'incorrect-edit injection was not exercised');
        assert.ok(results.some(t=>t.name==='bash'&&t.signals.missing_script&&/npm run verify/.test(t.args.command)),'missing-script recovery not exercised');
        assert.ok(results.some(t=>t.name==='bash'&&t.signals.failed_tests&&/npm (?:run )?test|node --test/.test(t.args.command)),'injected edit did not produce an observed test failure');
        entry.injection_exercised=true;
      }
      entry.client_passed=true;entry.classification='awaiting-independent-oracle';
    } catch(error) {
      entry.error=String(error.stack||error);
      entry.classification=current.history_error?'conversation-history':current.budget.reason||
        (String(error.message||'').startsWith('recovery-')?error.message:
        (current.http_errors.length?'http-or-provider-error':'task-or-coverage-failure'));
    } finally {
      clearTimeout(timer);
      if(active) {await active.abort();active.dispose();active=null;}
      if(current.aborting) await current.aborting;
      if(current.steering) await current.steering;
      entry.recovery={policy:recoveryPolicy,used:current.recovery.used,phase:current.recovery.phase};
      entry.requests=current.budget.requests;entry.http_errors=current.http_errors;
      entry.tool_results=current.results;entry.final_files=snapshot(current.cwd);
      entry.duration_seconds=(performance.now()-caseStarted)/1000;
      persist();
    }
    // Continue after model/task failures, but never reuse an unready native worker.
    entry.after=await quiesce();persist();
  }
  report.client_passed=report.cases.every(c=>c.client_passed);
} catch(error) {report.infrastructure_error=String(error.stack||error);}
finally {
  if(active) {await active.abort();active.dispose();}
  report.duration_seconds=(performance.now()-started)/1000;persist();
  console.log(JSON.stringify({client_passed:report.client_passed,report:path.join(output,'report.json')}));
  if(!report.client_passed) process.exitCode=1;
}
