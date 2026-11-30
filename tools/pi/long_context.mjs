// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Real pinned Pi sessions and SDK read implementation; immutable synthetic files only.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fixture} from './long_context_fixture.mjs';
import {Budget,auditHistory,verifyReplay} from './reliability_policy.mjs';
const here=path.dirname(fileURLToPath(import.meta.url));
const specs=JSON.parse(fs.readFileSync(path.join(here,'long_context_cases.json'))).cases;
const pkg=path.join(process.env.IFN_PI_CLIENT_ROOT||here,'node_modules/@mariozechner/pi-coding-agent');
assert.equal(JSON.parse(fs.readFileSync(path.join(pkg,'package.json'))).version,'0.73.1');
const {createAgentSession,AuthStorage,ModelRegistry,DefaultResourceLoader,SessionManager,
       SettingsManager,createReadToolDefinition}=await import(pathToFileURL(path.join(pkg,'dist/index.js')));
const dependencies={};
const resolve=createRequire(path.join(pkg,'package.json'));
for(const name of ['pi-ai','pi-agent-core','pi-tui']) {
  const file=resolve.resolve.paths('@mariozechner/'+name).map(p=>path.join(p,'@mariozechner',name,'package.json')).find(fs.existsSync);
  const bytes=fs.readFileSync(file);assert.equal(JSON.parse(bytes).version,'0.73.1');
  dependencies[name]={version:'0.73.1',sha256:createHash('sha256').update(bytes).digest('hex')};
}
const state=process.env.IFN_PI_STATE||'/state';
const output=path.join(state,'run');fs.mkdirSync(output);
const workspace=process.env.IFN_PI_WORKSPACE||'/workspace/project';fs.mkdirSync(workspace);
const baseUrl=process.env.IFN_PI_BASE_URL;
const endpoint=new URL(baseUrl);assert.equal(endpoint.protocol,'http:');assert.equal(endpoint.pathname,'/v1');
const key=fs.readFileSync(process.env.IFN_PI_KEY_FILE,'utf8').trim();
const authStorage=AuthStorage.inMemory();authStorage.setRuntimeApiKey('inkleberry',key);
const registry=ModelRegistry.inMemory(authStorage);
registry.registerProvider('inkleberry',{baseUrl,api:'openai-completions',apiKey:'unused-runtime-override',models:[{
  id:'inkling-mini',name:'Inkleberry Finn',reasoning:false,input:['text'],contextWindow:65536,maxTokens:2048,
  cost:{input:0,output:0,cacheRead:0,cacheWrite:0},
  compat:{supportsStore:false,supportsReasoningEffort:false,maxTokensField:'max_tokens'}}]});
let current,active;
const report={passed:false,pi_version:'0.73.1',node:process.version,dependencies,context_tokens:65536,
  max_tokens:2048,source_sha256:createHash('sha256').update(fs.readFileSync(fileURLToPath(import.meta.url))).digest('hex'),cases:[]};
const originalFetch=globalThis.fetch;
function log(name,value){fs.appendFileSync(path.join(current.output,name+'.jsonl'),JSON.stringify(value)+'\n');}
globalThis.fetch=async(url,options)=>{
  if(String(url)!==baseUrl+'/chat/completions' || !options?.body)return originalFetch(url,options);
  current.budget.request();
  const body=JSON.parse(options.body);log('requests',body);
  auditHistory(body);verifyReplay(current.previous,body.messages);current.previous=body.messages;
  assert.ok(Buffer.byteLength(options.body)<=65536,'Existing tool JSON input limit exceeded');
  const response=await originalFetch(url,options);
  log('http',{status:response.status,request_id:response.headers.get('x-request-id')});
  assert.equal(response.status,200,'Ordinary agent request failed');
  assert.ok(response.headers.get('x-request-id'),'Missing response identity');
  return response;
};

async function session(manager) {
  const settings=SettingsManager.inMemory({retry:{enabled:false},compaction:{enabled:false}});
  const resourceLoader=new DefaultResourceLoader({cwd:current.cwd,agentDir:path.join(current.output,'agent'),settingsManager:settings,
    noExtensions:true,noSkills:true,noPromptTemplates:true,noThemes:true,noContextFiles:true});
  await resourceLoader.reload();
  async function allowed(p) {assert.equal(path.resolve(p),current.file,'Only the synthetic record file is readable');assert.equal(await fs.promises.realpath(p),current.file);}
  const read=createReadToolDefinition(current.cwd,{operations:{
    access:allowed,readFile:async p=>{await allowed(p);return fs.promises.readFile(p);},detectImageMimeType:async()=>null}});
  const result=await createAgentSession({cwd:current.cwd,agentDir:path.join(current.output,'agent'),authStorage,
    modelRegistry:registry,model:registry.find('inkleberry','inkling-mini'),thinkingLevel:'off',resourceLoader,
    settingsManager:settings,sessionManager:manager,tools:['read'],customTools:[read]});
  active=result.session;
  assert.deepEqual(active.getActiveToolNames(),['read']);
  active.subscribe(event=>{
    log('events',event);
    if(event.type==='tool_execution_end') {
      try{current.budget.result(event.toolName,{},event.result,'immutable');}
      catch(error){current.reason=String(error);void active.abort();}
    }
  });
  return active;
}
async function ask(s,prompt) {
  let expired=false;
  const timer=setTimeout(()=>{expired=true;current.reason='time-budget';void s.abort();},120000);
  try {await s.prompt(prompt);} finally{clearTimeout(timer);}
  assert.ok(!expired && !current.reason,current.reason||'Time budget exceeded');
  const last=s.state.messages.filter(m=>m.role==='assistant').at(-1);
  assert.equal(last?.stopReason,'stop','Agent did not complete normally');
  return last.content.filter(p=>p.type==='text').map(p=>p.text).join('').trim();
}
try {
  for(const spec of specs) {
    current={spec,output:path.join(output,spec.id),cwd:path.join(workspace,spec.id),previous:null,
      budget:new Budget({requests:6,seconds:240,repetitions:3})};
    fs.mkdirSync(current.output);fs.mkdirSync(current.cwd);
    current.file=path.join(current.cwd,'records.txt');const text=fixture(spec);fs.writeFileSync(current.file,text);
    const item={id:spec.id,passed:false};
    try {
      let s=await session(SessionManager.create(current.cwd,path.join(current.output,'sessions')));
      const answer=await ask(s,'Read records.txt once in full using read, without offset or limit. Return only the value of RECORD_A.');
      fs.writeFileSync(path.join(current.output,'first-messages.json'),JSON.stringify(s.state.messages,null,2));
      assert.equal(answer,spec.a,'Incorrect first retrieval');
      const file=s.sessionManager.getSessionFile();assert.ok(file);
      const before=s.state.messages.length;s.dispose();active=null;
      s=await session(SessionManager.open(file));
      assert.equal(s.state.messages.length,before,'Reopen lost history');
      item.reopened_messages=before;
      const json=await ask(s,'Using the file contents already read, return JSON only with keys RECORD_A and RECORD_B and their exact values. Do not read the file again.');
      fs.writeFileSync(path.join(current.output,'reopened-messages.json'),JSON.stringify(s.state.messages,null,2));
      assert.deepEqual(JSON.parse(json),{RECORD_A:spec.a,RECORD_B:spec.b});
      assert.equal(fs.readFileSync(current.file,'utf8'),text,'Immutable fixture changed');
      item.passed=true;
    } catch(error){item.failure=String(error);if(active)fs.writeFileSync(path.join(current.output,'failed-messages.json'),JSON.stringify(active.state.messages,null,2));}
    finally {if(active){await active.abort();active.dispose();active=null;}}
    report.cases.push(item);
  }
  report.passed=report.cases.every(c=>c.passed);
} finally {
  if(active){await active.abort();active.dispose();}
  globalThis.fetch=originalFetch;
  fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(report,null,2));
}
if(!report.passed)process.exitCode=1;
