// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Real Pi SDK and built-in tools. No request rewriting or model/provider internals.
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';

const root = process.env.IFN_PI_CLIENT_ROOT || path.dirname(new URL(import.meta.url).pathname);
const pkg = path.join(root, 'node_modules/@mariozechner/pi-coding-agent');
const version = JSON.parse(fs.readFileSync(path.join(pkg, 'package.json'))).version;
assert.equal(version, '0.73.1', 'qualification requires the pinned Pi version');
const {createAgentSession, AuthStorage, ModelRegistry, DefaultResourceLoader,
       SessionManager, SettingsManager} = await import(pathToFileURL(path.join(pkg, 'dist/index.js')));
const baseUrl = process.env.IFN_PI_BASE_URL;
const endpoint = new URL(baseUrl);
assert.equal(endpoint.protocol, 'http:');
assert.equal(endpoint.pathname, '/v1');
const state = process.env.IFN_PI_STATE || '/state';
const output = path.join(state, 'run');
const cwd = process.env.IFN_PI_WORKSPACE || '/workspace/project';
fs.mkdirSync(output); // Fresh evidence and fixture only; never overwrite an earlier run.
fs.mkdirSync(cwd);
process.chdir(cwd);
fs.writeFileSync(path.join(cwd, 'package.json'), '{"type":"module","scripts":{"test":"node --test"}}\n');
fs.writeFileSync(path.join(cwd, 'sum.js'), 'export function sum(a, b) { return a - b; }\n');
const testSource = `import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sum } from './sum.js';
test('adds signed numbers', () => { assert.equal(sum(2, 3), 5); assert.equal(sum(-2, 3), 1); });
`;
fs.writeFileSync(path.join(cwd, 'sum.test.js'), testSource);
const report = {passed:false, pi_version:version, node:process.version, phases:[], requests:0,
  context_tokens:8192,max_output_tokens:1024,profile:'ar',provider_defaults_unchanged:true,dependencies:{}};
const resolve = createRequire(path.join(pkg,'package.json'));
for (const name of ['pi-ai','pi-agent-core','pi-tui']) {
  const packageFile=resolve.resolve.paths('@mariozechner/'+name)
    .map(directory=>path.join(directory,'@mariozechner',name,'package.json')).find(fs.existsSync);
  assert.ok(packageFile,'missing Pi dependency '+name);
  const bytes=fs.readFileSync(packageFile);
  const dependencyVersion=JSON.parse(bytes).version;
  assert.equal(dependencyVersion,'0.73.1','mixed Pi package versions');
  report.dependencies[name]={version:dependencyVersion,package_sha256:createHash('sha256').update(bytes).digest('hex')};
}
report.client_sha256=createHash('sha256').update(fs.readFileSync(new URL(import.meta.url))).digest('hex');
const originalFetch = globalThis.fetch;
globalThis.fetch = async (url, options) => {
  if (String(url) === baseUrl + '/chat/completions' && options?.body) {
    assert.ok(++report.requests <= 30, 'bounded agent request count exceeded');
    fs.appendFileSync(path.join(output, 'requests.jsonl'), options.body + '\n');
  }
  return originalFetch(url, options);
};
const authStorage = AuthStorage.inMemory();
const key = fs.readFileSync(process.env.IFN_PI_KEY_FILE || '/credentials/api-key', 'utf8').trim();
authStorage.setRuntimeApiKey('inkleberry', key);
const modelRegistry = ModelRegistry.inMemory(authStorage);
modelRegistry.registerProvider('inkleberry', {
  baseUrl, api:'openai-completions', apiKey:'unused-runtime-override',
  models:[{id:'inkling-mini',name:'Inkleberry Finn',reasoning:false,input:['text'],
    contextWindow:8192,maxTokens:1024,cost:{input:0,output:0,cacheRead:0,cacheWrite:0},
    compat:{supportsStore:false,supportsReasoningEffort:false,maxTokensField:'max_tokens'}}]
});
const model = modelRegistry.find('inkleberry', 'inkling-mini');
assert.ok(model);
let active;
const started = performance.now();
async function session(manager, tools=['read','bash','edit']) {
  const settingsManager = SettingsManager.inMemory({retry:{enabled:false},compaction:{enabled:false}});
  const resourceLoader = new DefaultResourceLoader({cwd,agentDir:path.join(state,'agent'),settingsManager,
    noExtensions:true,noSkills:true,noPromptTemplates:true,noThemes:true,noContextFiles:true});
  await resourceLoader.reload();
  const result = await createAgentSession({cwd,agentDir:path.join(state,'agent'),authStorage,modelRegistry,
    model,thinkingLevel:'off',resourceLoader,settingsManager,sessionManager:manager,
    tools});
  active = result.session;
  active.subscribe(event => fs.appendFileSync(path.join(output,'events.jsonl'),JSON.stringify(event)+'\n'));
  return active;
}
function checkAssistant(s) {
  const assistants = s.state.messages.filter(m=>m.role==='assistant');
  assert.ok(assistants.length);
  assert.equal(assistants.at(-1).stopReason,'stop',JSON.stringify(assistants.at(-1)));
}
function checkFixture() {
  assert.equal(fs.readFileSync(path.join(cwd,'sum.test.js'),'utf8'),testSource,'agent changed the acceptance test');
  const result = spawnSync(process.execPath,['--test'],{cwd,encoding:'utf8',timeout:10000});
  fs.appendFileSync(path.join(output,'independent-tests.log'),result.stdout+result.stderr);
  assert.equal(result.status,0,'independent fixture tests failed');
}
try {
  const manager = SessionManager.create(cwd, path.join(state,'sessions'));
  let s = await session(manager);
  await s.prompt('Read sum.js and sum.test.js. Fix the addition bug in sum.js, run node --test, and report the result. Do not modify tests or create other files.');
  checkAssistant(s); checkFixture();
  const results = s.state.messages.filter(m=>m.role==='toolResult');
  for (const name of ['read','bash'])
    assert.ok(results.some(m=>m.toolName===name && !m.isError),`missing successful ${name} execution`);
  report.phases.push({name:'repair',passed:true,tool_results:results.length});
  const sessionFile = manager.getSessionFile();
  assert.ok(sessionFile);
  const before = s.state.messages.length;
  s.dispose(); active = undefined;
  s = await session(SessionManager.open(sessionFile));
  assert.equal(s.state.messages.length,before,'reopened conversation lost history');
  await s.prompt('Recheck the corrected project with bash: node --test. Report completion.');
  checkAssistant(s);checkFixture();
  assert.ok(s.state.messages.slice(before).some(m=>m.role==='toolResult' && m.toolName==='bash' && !m.isError));
  report.phases.push({name:'reopen',passed:true,retained_messages:before});
  s.dispose();active=undefined;
  s = await session(SessionManager.inMemory(), ['grep','read','edit']);
  await s.prompt('Search for the sum function using grep. Then call edit with path sum.js, oldText "export function sum(a, b)", and newText "// Adds two numbers.\\nexport function sum(a, b)". Preserve the implementation and the tests.');
  checkAssistant(s);checkFixture();
  for (const name of ['grep','edit'])
    assert.ok(s.state.messages.some(m=>m.role==='toolResult' && m.toolName===name && !m.isError),`missing successful ${name} execution`);
  report.phases.push({name:'search-and-edit',passed:true});
  s.dispose();active=undefined;
  s = await session(SessionManager.inMemory());
  async function metrics() {
    const r=await originalFetch(baseUrl.replace(/\/v1$/,'')+'/metrics',{headers:{Authorization:'Bearer '+key}});
    assert.equal(r.status,200);
    const text=await r.text();fs.writeFileSync(path.join(output,'metrics.txt'),text);
    const values=Object.fromEntries(text.split('\n').filter(l=>l && !l.startsWith('#')).map(l=>{const i=l.lastIndexOf(' ');return [l.slice(0,i),Number(l.slice(i+1))];}));
    return values;
  }
  const beforeCancel=await metrics();
  let finished=false, cancelled=false;
  const pending=s.prompt('Do not call tools. Write a long, detailed tutorial about implementing a JSON parser in C, with many examples.').finally(()=>{finished=true;});
  for(let i=0;i<100 && !finished;i++) {
    const m=await metrics();
    if(m.ifn_serving_active_jobs===1) {cancelled=true;await s.abort();break;}
    await new Promise(r=>setTimeout(r,25));
  }
  await pending;
  assert.ok(cancelled,'did not observe an active server request to cancel');
  assert.equal(s.state.messages.filter(m=>m.role==='assistant').at(-1).stopReason,'aborted');
  let afterCancel;
  for(let i=0;i<100;i++) {
    afterCancel=await metrics();
    if(afterCancel.ifn_serving_active_jobs===0 && afterCancel.ifn_serving_retained_jobs===0) break;
    await new Promise(r=>setTimeout(r,50));
  }
  assert.equal(afterCancel.ifn_serving_active_jobs,0,'native request did not retire');
  assert.equal(afterCancel.ifn_serving_retained_jobs,0,'native resources are still retained');
  assert.ok(afterCancel['ifn_serving_jobs_total{outcome="cancelled"}'] > beforeCancel['ifn_serving_jobs_total{outcome="cancelled"}'],'server did not record native cancellation');
  await s.prompt('Do not call tools. What is 19 times 23 plus 7 times 11? Answer with the number only.');
  checkAssistant(s);
  const answer = s.state.messages.filter(m=>m.role==='assistant').at(-1).content.filter(c=>c.type==='text').map(c=>c.text).join('').trim();
  assert.match(answer,/^(?:The (?:answer|result) is )?(?:\*\*)?514(?:\*\*)?\.?$/i);
  report.phases.push({name:'cancel-and-recover',passed:true,answer,observed_active:true,native_cancel_delta:afterCancel['ifn_serving_jobs_total{outcome="cancelled"}']-beforeCancel['ifn_serving_jobs_total{outcome="cancelled"}']});
  checkFixture();
  report.fixture_sha256=createHash('sha256').update(fs.readFileSync(path.join(cwd,'sum.js'))).digest('hex');
  report.passed=true;
} catch(error) {
  report.error=String(error.stack || error);
  process.exitCode=1;
} finally {
  if(active){await active.abort();active.dispose();}
  report.duration_seconds=(performance.now()-started)/1000;
  fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report));
}
