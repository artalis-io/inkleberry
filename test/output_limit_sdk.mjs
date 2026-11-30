// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Optional real SDK consumer: node test/output_limit_sdk.mjs HOST_BINARY SDK_ROOT
// Uses an existing OpenAI 6.26.0 installation; installs nothing, needs no GPU.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
const [binary,root]=process.argv.slice(2);
assert.ok(binary&&root,'Provide the CPU HTTP host binary and existing OpenAI SDK directory');
const version=JSON.parse(fs.readFileSync(path.join(root,'package.json'))).version;
assert.equal(version,'6.26.0');
const {default:OpenAI}=await import(pathToFileURL(path.join(path.resolve(root),'index.mjs')));
const child=spawn(path.resolve(binary),[],{stdio:['ignore','pipe','pipe']});
let stderr='';child.stderr.on('data',b=>{stderr+=b;});
const lines=createInterface({input:child.stdout});
try {
 const [line]=await once(lines,'line',{signal:AbortSignal.timeout(10000)});assert.match(line,/^\d+$/);
 const baseURL=`http://127.0.0.1:${line}`;
 const client=new OpenAI({baseURL:baseURL+'/v1',apiKey:'test-key',timeout:5000}); // Default retries.
 const body=(content,stream=false)=>({model:'inkling-mini',messages:[{role:'user',content}],stream,max_tokens:128,
  tools:[{type:'function',function:{name:'calculator',parameters:{type:'object',properties:{expression:{type:'string'}}}}}]});
 async function metrics() {
  const r=await fetch(baseURL+'/metrics');assert.equal(r.status,200);
  return Object.fromEntries((await r.text()).split('\n').filter(s=>s&&!s.startsWith('#')).map(s=>{const i=s.lastIndexOf(' ');return [s.slice(0,i),Number(s.slice(i+1))];}));
 }
 async function count(){return (await metrics()).ifn_http_chat_requests_total;}
 for(const streaming of [false,true]) {
  const before=await count();
  await assert.rejects(()=>client.chat.completions.create(body('limit-call',streaming)),e=>e.status===422&&e.code==='incomplete_generation'&&/^req-test-process-/.test(e.requestID));
  assert.equal(await count()-before,1,'SDK retried the deterministic output-limit error');
 }
 {
  const before=await count(),stream=await client.chat.completions.create(body('limit-stream-call',true));
  await assert.rejects(async()=>{for await(const chunk of stream) assert.ok(chunk.choices);},e=>e.code==='incomplete_generation');
  assert.equal(await count()-before,1,'SDK replayed a stream after an error frame');
 }
 for(const streaming of [false,true]) {
  const answer=await client.chat.completions.create(body('limit-text',streaming));
  if(streaming) {
   let text='',terminal=0;
   for await(const chunk of answer) {text+=chunk.choices[0]?.delta.content||'';if(chunk.choices[0]?.finish_reason){assert.equal(chunk.choices[0].finish_reason,'length');terminal++;}}
   assert.equal(text,'Partial answer');assert.equal(terminal,1);
  } else {assert.match(answer._request_id,/^req-test-process-/);assert.equal(answer.choices[0].message.content,'Partial answer');assert.equal(answer.choices[0].finish_reason,'length');}
 }
 const before=await count();
 await assert.rejects(()=>client.chat.completions.create(body('malformed-call')),e=>e.status===503);
 assert.equal(await count()-before,3,'Ordinary 503 retry behavior changed');
 const recovered=await client.chat.completions.create(body('2+2?'));
 assert.equal(recovered.choices[0].finish_reason,'tool_calls');
 assert.deepEqual(JSON.parse(recovered.choices[0].message.tool_calls[0].function.arguments),{expression:'2+2'});
 console.log(JSON.stringify({passed:true,openai_version:version,budget_errors_retried:false,ordinary_503_attempts:3,recovery:true}));
} finally {
 lines.close();
 if(child.exitCode===null) {
  const exit=once(child,'exit');child.kill('SIGTERM');
  const timer=setTimeout(()=>child.kill('SIGKILL'),8000);
  try {const [code]=await exit;assert.equal(code,0,stderr);} finally {clearTimeout(timer);}
 }
 assert.equal(child.exitCode,0,stderr);
}
