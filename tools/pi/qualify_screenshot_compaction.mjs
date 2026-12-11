// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import fs from 'node:fs';
import extension from './screenshot_compaction.js';
import assert from 'node:assert/strict';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath,pathToFileURL} from 'node:url';
const root=process.env.IFN_PI_CLIENT_ROOT || path.dirname(fileURLToPath(import.meta.url));
const pkg=path.join(root,'node_modules/@mariozechner/pi-coding-agent');
const resolve=createRequire(path.join(pkg,'package.json'));
const ai=resolve.resolve.paths('@mariozechner/pi-ai').map(dir=>path.join(dir,'@mariozechner/pi-ai'))
 .find(dir=>fs.existsSync(path.join(dir,'package.json')));
assert.ok(ai);
const entry=path.join(ai,'dist/index.js');
const version=JSON.parse(fs.readFileSync(path.join(ai,'package.json'))).version;
assert.equal(version,'0.73.1');
const {completeSimple,Type}=await import(pathToFileURL(entry));
const model={id:'inkling-mini',name:'Inkleberry Finn',provider:'inkleberry',api:'openai-completions',
 baseUrl:process.env.IFN_PI_BASE_URL,reasoning:false,input:['text','image'],contextWindow:8192,maxTokens:1024,
 cost:{input:0,output:0,cacheRead:0,cacheWrite:0},
 compat:{supportsStore:false,supportsReasoningEffort:false,maxTokensField:'max_tokens'}};
const endpoint=new URL(model.baseUrl);
assert.equal(endpoint.hostname,'127.0.0.1');
assert.equal(endpoint.protocol,'http:');
const requests=[];
const fetch=globalThis.fetch;
globalThis.fetch=async (url,options)=>{
 assert.equal(String(url),model.baseUrl+'/chat/completions');
 const request=JSON.parse(options.body);
 const response=await fetch(url,options);
 requests.push({bytes:Buffer.byteLength(options.body),status:response.status, messages:request.messages.map(m=>({role:m.role,tool_call_id:m.tool_call_id,
  images:Array.isArray(m.content)?m.content.filter(p=>p.type==='image_url').length:0}))});
 return response;
};
const ctx={messages:[{role:'user',content:'Call the fixture tool to obtain the screenshot.',timestamp:Date.now()}],
 tools:[{name:'calculator',description:'Return fixture screenshot',parameters:Type.Object({expression:Type.String()})}]};

let hook;
extension({on:(event,handler)=>{assert.equal(event,'before_provider_request');hook=handler;}});
const options={apiKey:'test-key',temperature:0,onPayload:payload=>hook({payload},{model})};
const first=await completeSimple(model,ctx,options);
assert.equal(first.stopReason,'toolUse',first.errorMessage);
const call=first.content.find(x=>x.type==='toolCall');
const shots=[];
const data=fs.readFileSync(process.env.IFN_PNG).toString('base64');
const results=[];
const followups=[];
for(let i=1;i<=20;i++){
 const id=i===1 ? call.id : call.id+'_'+i;
 ctx.messages.push({...first,content:[{...call,id}]});
 const shot={role:'toolResult',toolCallId:id,toolName:call.name,isError:false,timestamp:Date.now(),
  content:[{type:'image',mimeType:'image/png',data}]};
 ctx.messages.push(shot);shots.push(shot);

 const response=await completeSimple(model,ctx,options);
 const last=requests.at(-1);
 assert.ok(last.messages.filter(m=>m.role==='tool').length<=i);
 assert.ok(last.bytes<=5*1024*1024 && last.messages.length<=64);
 assert.equal(last.messages.reduce((n,m)=>n+m.images,0),1);
 results.push({turn:i,status:last.status,bytes:last.bytes,images:last.messages.reduce((n,m)=>n+m.images,0)});
 if(response.stopReason==='error')break;
 assert.equal(response.stopReason,'stop',response.errorMessage);
 ctx.messages.push(response);
 if(i%5===0){
  ctx.messages.push({role:'user',content:'State the result briefly without tools.',timestamp:Date.now()});
  const followup=await completeSimple(model,ctx,options);
  followups.push({after:i,status:requests.at(-1).status,messages:requests.at(-1).messages.length});
  if(followup.stopReason==='error')break;
  assert.equal(followup.stopReason,'stop',followup.errorMessage);
  ctx.messages.push(followup);

 }
}
assert.equal(results.length,20);
assert.ok(results.every(r=>r.status===200));
assert.equal(followups.length,4);
assert.ok(followups.every(r=>r.status===200));
assert.equal(shots.length,20);
assert.ok(shots.every(s=>s.content[0].type==='image'));
async function metrics() {
 const r=await fetch(endpoint.origin+'/metrics',{headers:{Authorization:'Bearer test-key'}});
 return Object.fromEntries((await r.text()).split('\n').filter(l=>l.startsWith('ifn_')).map(l=>{
  const split=l.lastIndexOf(' '); return [l.slice(0,split),Number(l.slice(split+1))];
 }));
}
const cancellationKey='ifn_serving_jobs_total{outcome="cancelled"}';
const before=await metrics();
const controller=new AbortController();
const cancellationContext={messages:[{role:'user',content:'delay:1000',timestamp:Date.now()}]};
const pending=completeSimple(model,cancellationContext,{...options,signal:controller.signal});
const until=Date.now()+800;
let running=false;
while(Date.now()<until) {
 if((await metrics()).ifn_serving_active_jobs===1){running=true;break;}
 await new Promise(resolve=>setTimeout(resolve,10));
}
assert.ok(running);
controller.abort();
assert.equal((await pending).stopReason,'aborted');
const recovery=await completeSimple(model,{messages:[{role:'user',content:'hello',timestamp:Date.now()}]},options);
assert.equal(recovery.stopReason,'stop',recovery.errorMessage);
const after=await metrics();
assert.ok(after[cancellationKey]>before[cancellationKey]);
console.log(JSON.stringify({version,results,followups,serverCancellation:true,recovery:'stop'},null,2));
