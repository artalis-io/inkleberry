// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'node:test';
import compare from '../tools/pi/screenshot_compare.js';
import {compactScreenshotHistory} from '../tools/pi/screenshot_compaction.js';

async function fixture(t, status = 200, reply = {finish_reason: 'stop', message: {content: 'The button changed.'}}) {
  const cwd = await mkdtemp(join(tmpdir(), 'ifn-compare-'));
  const requests = [];
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    requests.push({url: req.url, headers: req.headers, body: JSON.parse(Buffer.concat(chunks))});
    res.writeHead(status, {'Content-Type': 'application/json'});
    res.end(JSON.stringify({choices: [reply]}));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(async () => {
    server.close();
    await rm(cwd, {force: true, recursive: true});
  });
  await writeFile(join(cwd, 'before image.png'), 'before');
  await writeFile(join(cwd, 'after.JPEG'), 'after');
  const input = ['before image.png', 'after.JPEG'];
  const messages = [];
  const states = [];
  const commands = new Map();
  compare({registerCommand: (name, spec) => commands.set(name, spec.handler)});
  assert.deepEqual([...commands.keys()],
    ['compare-screenshots', 'compare-screenshot-region', 'ask-screenshot-region']);
  const ctx = {cwd, hasUI: true, isIdle: () => true,
    model: {provider: 'inkleberry', id: 'inkling-mini', api: 'openai-completions',
      input: ['text', 'image'], baseUrl: `http://127.0.0.1:${server.address().port}/v1/`},
    modelRegistry: {getApiKeyAndHeaders: async () => ({ok: true, apiKey: 'fixture-key',
      headers: {'X-Fixture': 'pi'}})},
    ui: {input: async () => input.shift(), notify: (...args) => messages.push(args),
      setStatus: (...args) => states.push(args)},
  };
  return {run: (args = '', command = 'compare-screenshots') => commands.get(command)(args, ctx),
    ctx, requests, messages, input, states};
}

test('direct comparison preserves both screenshots and ordinary history still compacts', async t => {
  const f = await fixture(t);
  await f.run('Which button changed?');
  assert.equal(f.requests.length, 1);
  const {url, headers, body} = f.requests[0];
  assert.equal(url, '/v1/chat/completions');
  assert.equal(headers.authorization, 'Bearer fixture-key');
  assert.equal(headers['x-fixture'], 'pi');
  assert.equal(body.tools, undefined);
  assert.deepEqual(body.messages, [{role: 'user', content: [
    {type: 'text', text: 'Image A (before):'},
    {type: 'image_url', image_url: {url: 'data:image/png;base64,YmVmb3Jl'}},
    {type: 'text', text: 'Image B (after):'},
    {type: 'image_url', image_url: {url: 'data:image/jpeg;base64,YWZ0ZXI='}},
    {type: 'text', text: 'Which button changed?'},
  ]}]);
  assert.deepEqual(f.messages, [['The button changed.', 'info']]);
  assert.deepEqual(f.states.at(-1), ['inkleberry-compare', undefined]);
  const ordinary = {...body, tools: [{type: 'function', function: {name: 'read'}}]};
  const compacted = compactScreenshotHistory(ordinary);
  assert.equal(compacted.messages[0].content.filter(p => p.type === 'image_url').length, 1);
  assert.equal(body.messages[0].content.filter(p => p.type === 'image_url').length, 2);
});

test('wrong model, cancellation, unreadable file and excess body avoid HTTP', async t => {
  const f = await fixture(t);
  f.ctx.model.input = ['text'];
  await f.run();
  assert.match(f.messages.at(-1)[0], /image-capable/);
  f.ctx.model.input.push('image');
  f.input[0] = undefined;
  await f.run();
  assert.equal(f.requests.length, 0);
  f.input.splice(0, f.input.length, 'before image.png', 'missing.png');
  await f.run();
  assert.match(f.messages.at(-1)[0], /readable/);
  await writeFile(join(f.ctx.cwd, 'large.png'), Buffer.alloc(2 * 1024 * 1024));
  f.input.push('large.png', 'large.png');
  await f.run();
  assert.match(f.messages.at(-1)[0], /5 MiB/);
  assert.equal(f.requests.length, 0);
});

test('strict or over-budget server errors never retry with one image', async t => {
  for (const [status, message] of [[400, /enable compare mode/], [413, /configured server limit/]]) {
    const f = await fixture(t, status);
    await f.run();
    assert.equal(f.requests.length, 1);
    assert.match(f.messages.at(-1)[0], message);
  }
});

test('incomplete answers are not displayed as finished comparisons', async t => {
  const f = await fixture(t, 200, {finish_reason: 'length', message: {content: 'Partial'}});
  await f.run();
  assert.deepEqual(f.messages, [['The comparison did not return a complete answer.', 'error']]);
});


test('region cancellation and malformed coordinates send no request', async t => {
  const f = await fixture(t);
  await f.run('', 'compare-screenshot-region');
  assert.equal(f.requests.length, 0);
  f.input.push('before image.png', '0 0 0 1');
  await f.run('', 'ask-screenshot-region');
  assert.match(f.messages.at(-1)[0], /nonempty region/);
  f.input.push('before image.png', '1 1 4x4;');
  await f.run('', 'ask-screenshot-region');
  assert.match(f.messages.at(-1)[0], /x, y, width, height/);
  assert.equal(f.requests.length, 0);
});

const hasMagick = spawnSync('magick', ['-version']).status === 0;
const scheme = 'data:image/png;base64,';
function magick(args, input) {
  const child = spawnSync('magick', args, {input});
  assert.equal(child.status, 0, child.stderr?.toString());
  return child.stdout;
}

test('cropped commands send only the exact native pixels and reject out-of-bounds',
  {skip: !hasMagick}, async t => {
    const f = await fixture(t);
    const before = Buffer.from([255,0,0, 0,255,0, 0,0,255, 255,255,255, 0,0,0, 255,0,255]);
    const after = Buffer.from([0,0,0, 255,255,0, 0,255,255, 7,8,9, 10,20,30, 40,50,60]);
    for (const [file, bytes] of [['before image.png',before],['after.png',after]])
      await writeFile(join(f.ctx.cwd,file),magick(['-size','3x2','-depth','8','RGB:-','PNG24:-'],bytes));
    f.input.splice(0, f.input.length, 'before image.png', 'after.png', '1, 0, 2, 2');
    await f.run('Which pixels changed?', 'compare-screenshot-region');
    const parts = f.requests[0].body.messages[0].content;
    assert.equal(parts[0].text, 'Image A (before):');
    assert.equal(parts[2].text, 'Image B (after):');
    const decode = part => {
      const url = part.image_url.url;
      assert.ok(url.startsWith(scheme));
      const png = Buffer.from(url.slice(scheme.length),'base64');
      assert.deepEqual([png.readUInt32BE(16),png.readUInt32BE(20)],[2,2]);
      return magick(['PNG:-','-depth','8','RGB:-'],png);
    };
    assert.deepEqual(decode(parts[1]),Buffer.concat([before.subarray(3,9),before.subarray(12)]));
    assert.deepEqual(decode(parts[3]),Buffer.concat([after.subarray(3,9),after.subarray(12)]));
    f.input.push('before image.png', '1 0 2 2');
    await f.run('What colors are visible?', 'ask-screenshot-region');
    const single = f.requests[1].body.messages[0].content;
    assert.equal(single.length,2);
    assert.deepEqual(decode(single[0]),decode(parts[1]));
    f.input.push('before image.png', '2 0 2 2');
    await f.run('', 'ask-screenshot-region');
    assert.equal(f.requests.length,2);
    assert.match(f.messages.at(-1)[0],/outside|could not be cropped/);
  });
