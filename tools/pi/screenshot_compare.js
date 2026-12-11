// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import {execFile} from 'node:child_process';
import {constants} from 'node:fs';
import {open} from 'node:fs/promises';
import {extname, resolve} from 'node:path';
import {promisify, stripVTControlCharacters} from 'node:util';

const MAX_BODY_BYTES = 5 * 1024 * 1024;
const MAX_IMAGE_BYTES = 3 * 1024 * 1024 - 32;
const MAX_CROP_INPUT_BYTES = 32 * 1024 * 1024;
class ComparisonInputError extends Error {}

const runFile = promisify(execFile);

function cropRegion(value) {
  const match = /^(\d{1,4})[ ,]+(\d{1,4})[ ,]+(\d{1,4})[ ,]+(\d{1,4})$/.exec(value);
  if (!match) throw new ComparisonInputError('Enter x, y, width, height in pixels.');
  const [x, y, width, height] = match.slice(1).map(Number);
  if (!width || !height || x + width > 8192 || y + height > 8192)
    throw new ComparisonInputError('Enter a nonempty region within the screenshot.');
  return {x, y, width, height};
}

async function cropImage(bytes, mime, region, label) {
  const {x, y, width, height} = region;
  const format = mime === 'image/png' ? 'PNG' : 'JPEG';
  let output;
  try {
    const job = runFile('magick', ['-regard-warnings', '-limit', 'memory', '192MiB',
      '-limit', 'map', '0', '-limit', 'disk', '0', '-limit', 'thread', '2',
      '-limit', 'width', '8192', '-limit', 'height', '8192', '-limit', 'list-length', '2',
      format + ':-[0]', '+repage', '-crop', `${width}x${height}+${x}+${y}`,
      '+repage', '-strip', '-depth', '8', 'PNG32:-'],
      {timeout: 10_000, maxBuffer: MAX_IMAGE_BYTES, encoding: 'buffer'});
    job.child.stdin.on('error', () => {});
    job.child.stdin.end(bytes);
    ({stdout: output} = await job);
  } catch (error) {
    if (error.code === 'ENOENT')
      throw new ComparisonInputError('Region selection requires ImageMagick 7 (magick on PATH).');
    throw new ComparisonInputError(`${label} region could not be cropped. Check the image and bounds, or select a smaller region.`);
  }
  if (output.length < 24 || output.readUInt32BE(16) !== width || output.readUInt32BE(20) !== height)
    throw new ComparisonInputError(`${label} region falls outside the screenshot.`);
  return output;
}

const DEFAULT_QUESTION = 'What changed from the before screenshot to the after screenshot?';

async function imagePart(cwd, path, label, region) {
  const extension = extname(path).toLowerCase();
  let mime = extension === '.png' ? 'image/png' :
    ['.jpg', '.jpeg'].includes(extension) ? 'image/jpeg' : null;
  if (!mime) throw new ComparisonInputError(`${label} screenshot must be a PNG or JPEG file.`);

  const inputLimit = region ? MAX_CROP_INPUT_BYTES : MAX_IMAGE_BYTES;
  let bytes;
  try {
    const file = await open(resolve(cwd, path), constants.O_RDONLY | constants.O_NONBLOCK);
    try {
      const stat = await file.stat();
      if (!stat.isFile() || !stat.size || stat.size > inputLimit) throw new Error();
      const buffer = Buffer.alloc(stat.size + 1);
      let offset = 0;
      while (offset < buffer.length) {
        const {bytesRead} = await file.read(buffer, offset, buffer.length - offset, offset);
        if (!bytesRead) break;
        offset += bytesRead;
      }
      if (offset !== stat.size) throw new Error();
      bytes = buffer.subarray(0, offset);
    } finally {
      await file.close();
    }
  } catch {
    throw new ComparisonInputError(`${label} screenshot must be a readable, nonempty image under ${region ? 32 : 3} MiB.`);
  }
  if (region) {
    bytes = await cropImage(bytes, mime, region, label);
    mime = 'image/png';
  }
  return {type: 'image_url', image_url: {url: `data:${mime};base64,${bytes.toString('base64')}`}};
}

function endpoint(baseUrl) {
  let url;
  try {
    url = new URL(baseUrl);
  } catch {
    throw new ComparisonInputError('Configure an HTTP or HTTPS Inkleberry model base URL.');
  }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password ||
      url.search || url.hash) throw new ComparisonInputError('Configure an HTTP or HTTPS Inkleberry model base URL.');
  url.pathname = url.pathname.replace(/\/+$/, '') + '/chat/completions';
  return url;
}

function requestError(status, paired) {
  if (status === 400) return paired ? 'Comparison rejected. Check both image files and enable compare mode on the server.'
    : 'Screenshot rejected. Check the image and enable vision on the server.';
  if (status === 401 || status === 403) return 'Comparison was unauthorized. Check the selected model credentials.';
  if (status === 413) return 'The screenshots exceed the configured server limit. Crop or resize one of the images.';
  if (status === 415) return 'The server could not decode one of the screenshots as PNG or JPEG.';
  return `Comparison failed (HTTP ${status}).`;
}

export default function screenshotCompare(pi) {
  let busy = false;
  function handler(paired, cropped) {
    return async (args, ctx) => {
      if (!ctx.hasUI) return;
      const model = ctx.model;
      if (model?.provider !== 'inkleberry' || model?.api !== 'openai-completions' ||
          model?.id !== 'inkling-mini' || !model.input?.includes('image')) {
        ctx.ui.notify('Select the Inkleberry inkling-mini image-capable model first.', 'error');
        return;
      }
      if (busy || !ctx.isIdle()) {
        ctx.ui.notify('Wait for the current Pi request or screenshot comparison to finish.', 'warning');
        return;
      }
      busy = true;
      try {
        const before = (await ctx.ui.input(paired ? 'Before screenshot' : 'Screenshot',
          'Path to a PNG or JPEG'))?.trim();
        if (!before) return;
        const after = paired ? (await ctx.ui.input('After screenshot', 'Path to a PNG or JPEG'))?.trim() : null;
        if (paired && !after) return;
        const selection = cropped ? (await ctx.ui.input(paired ? 'Region in both screenshots' : 'Region',
          'x, y, width, height in pixels from the top left'))?.trim() : null;
        if (cropped && !selection) return;
        const region = selection ? cropRegion(selection) : null;
        const question = args.trim() || (paired ? DEFAULT_QUESTION : 'What is shown in this screenshot region?');
        const url = endpoint(model.baseUrl);
        const first = await imagePart(ctx.cwd, before, paired ? 'Before' : 'Selected', region);
        const prompt = {type: 'text', text: question};
        const content = paired ? [
          {type: 'text', text: 'Image A (before):'}, first,
          {type: 'text', text: 'Image B (after):'}, await imagePart(ctx.cwd, after, 'After', region),
          prompt,
        ] : [first, prompt];
        const body = JSON.stringify({model: model.id, temperature: 0, max_tokens: 512,
          messages: [{role: 'user', content}],
        });
        if (Buffer.byteLength(body) > MAX_BODY_BYTES) {
          ctx.ui.notify('The combined request exceeds 5 MiB. Use smaller screenshots.', 'error');
          return;
        }
        ctx.ui.setStatus('inkleberry-compare', paired ? 'Comparing screenshots…' : 'Reading screenshot region…');
        const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
        if (!auth.ok) {
          ctx.ui.notify('Could not resolve credentials for the selected Inkleberry model.', 'error');
          return;
        }
        const headers = new Headers(auth.headers);
        if (!headers.has('Authorization') && auth.apiKey)
          headers.set('Authorization', 'Bearer ' + auth.apiKey);
        headers.set('Content-Type', 'application/json');
        const response = await fetch(url, {method: 'POST', headers, body, redirect: 'error',
          signal: AbortSignal.timeout(120_000)});
        if (!response.ok) {
          await response.body?.cancel();
          ctx.ui.notify(requestError(response.status, paired), 'error');
          return;
        }
        const choice = (await response.json()).choices?.[0];
        const answerText = choice?.message?.content;
        if (choice?.finish_reason !== 'stop' || typeof answerText !== 'string' || !answerText.trim()) {
          ctx.ui.notify('The comparison did not return a complete answer.', 'error');
          return;
        }
        const answer = stripVTControlCharacters(answerText)
          .replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f]/g, '');
        ctx.ui.notify(answer, 'info');
      } catch (error) {
        if (error?.name === 'TimeoutError') {
          ctx.ui.notify('The screenshot comparison timed out.', 'error');
        } else {
          ctx.ui.notify(error instanceof ComparisonInputError ? error.message :
            'Could not complete the Inkleberry screenshot comparison.', 'error');
        }
      } finally {
        busy = false;
        ctx.ui.setStatus('inkleberry-compare', undefined);
      }
    };
  }
  pi.registerCommand('compare-screenshots', {
    description: 'Compare two full screenshots on an Inkleberry compare server',
    handler: handler(true, false),
  });
  pi.registerCommand('compare-screenshot-region', {
    description: 'Compare the same native-pixel region in two screenshots',
    handler: handler(true, true),
  });
  pi.registerCommand('ask-screenshot-region', {
    description: 'Ask about a native-pixel region in one screenshot',
    handler: handler(false, true),
  });
}
