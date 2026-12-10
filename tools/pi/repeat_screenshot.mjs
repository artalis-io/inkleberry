// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import fs from 'node:fs';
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
 requests.push({status:response.status, messages:request.messages.map(m=>({role:m.role,tool_call_id:m.tool_call_id,
  images:Array.isArray(m.content)?m.content.filter(p=>p.type==='image_url').length:0}))});
 return response;
};
const ctx={messages:[{role:'user',content:'Call the fixture tool to obtain the screenshot.',timestamp:Date.now()}],
 tools:[{name:'calculator',description:'Return fixture screenshot',parameters:Type.Object({expression:Type.String()})}]};
const options={apiKey:'test-key',temperature:0};
const first=await completeSimple(model,ctx,options);
assert.equal(first.stopReason,'toolUse',first.errorMessage);
const call=first.content.find(x=>x.type==='toolCall');
assert.equal(call.name,'calculator');
ctx.messages.push(first,{role:'toolResult',toolCallId:call.id,toolName:call.name,isError:false,timestamp:Date.now(),
 content:[{type:'image',mimeType:'image/png',data:fs.readFileSync(process.env.IFN_PNG).toString('base64')}]});
const second=await completeSimple(model,ctx,options);
assert.equal(second.stopReason,'stop',second.errorMessage);
const secondCallId=call.id+'_next';
// Keep the second tool call deterministic. Pi still serializes and sends all requests.
const replayCall={...first,content:[{...call,id:secondCallId}]};
ctx.messages.push(second,
 {role:'user',content:'Take a second screenshot.',timestamp:Date.now()},
 replayCall,
 {role:'toolResult',toolCallId:secondCallId,toolName:call.name,isError:false,timestamp:Date.now(),
  content:[{type:'image',mimeType:'image/png',data:fs.readFileSync(process.env.IFN_PNG_SECOND).toString('base64')}]});
const third=await completeSimple(model,ctx,options);
assert.equal(third.stopReason,'error');
const original=ctx.messages.find(m=>m.role==='toolResult' && m.toolCallId===call.id);
original.content=[{type:'text',text:'[Earlier screenshot omitted]'}];
const latestOnly=await completeSimple(model,ctx,options);
assert.equal(latestOnly.stopReason,'stop',latestOnly.errorMessage);
assert.deepEqual(requests.map(r=>r.status),[200,200,400,200]);
assert.deepEqual(requests.map(r=>r.messages.reduce((n,m)=>n+m.images,0)),[0,1,2,1]);
assert.deepEqual(requests[2].messages.filter(m=>m.role==='tool').map(m=>m.tool_call_id),[call.id,secondCallId]);
console.log(JSON.stringify({version,requests,secondImageError:third.errorMessage},null,2));
