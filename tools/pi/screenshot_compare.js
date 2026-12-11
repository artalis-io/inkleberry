// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import {constants} from 'node:fs';
import {open} from 'node:fs/promises';
import {extname, resolve} from 'node:path';
import {stripVTControlCharacters} from 'node:util';

const MAX_BODY_BYTES = 5 * 1024 * 1024;
const MAX_IMAGE_BYTES = 3 * 1024 * 1024 - 32;
class ComparisonInputError extends Error {}

const DEFAULT_QUESTION = 'What changed from the before screenshot to the after screenshot?';

async function imagePart(cwd, path, label) {
  const extension = extname(path).toLowerCase();
  const mime = extension === '.png' ? 'image/png' :
    ['.jpg', '.jpeg'].includes(extension) ? 'image/jpeg' : null;
  if (!mime) throw new ComparisonInputError(`${label} screenshot must be a PNG or JPEG file.`);

  let bytes;
  try {
    const file = await open(resolve(cwd, path), constants.O_RDONLY | constants.O_NONBLOCK);
    try {
      const stat = await file.stat();
      if (!stat.isFile() || !stat.size || stat.size > MAX_IMAGE_BYTES) throw new Error();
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
    throw new ComparisonInputError(`${label} screenshot must be a readable, nonempty image under 3 MiB.`);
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

function requestError(status) {
  if (status === 400) return 'Comparison rejected. Check both image files and enable compare mode on the server.';
  if (status === 401 || status === 403) return 'Comparison was unauthorized. Check the selected model credentials.';
  if (status === 413) return 'The screenshots exceed the server limit. Use at most 512 image cells across both images.';
  if (status === 415) return 'The server could not decode one of the screenshots as PNG or JPEG.';
  return `Comparison failed (HTTP ${status}).`;
}

export default function screenshotCompare(pi) {
  let busy = false;
  pi.registerCommand('compare-screenshots', {
    description: 'Compare two screenshots on an Inkleberry compare server',
    handler: async (args, ctx) => {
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
        const before = (await ctx.ui.input('Before screenshot', 'Path to a PNG or JPEG'))?.trim();
        if (!before) return;
        const after = (await ctx.ui.input('After screenshot', 'Path to a PNG or JPEG'))?.trim();
        if (!after) return;
        const question = args.trim() || DEFAULT_QUESTION;
        const url = endpoint(model.baseUrl);
        const body = JSON.stringify({model: model.id, temperature: 0, max_tokens: 512,
          messages: [{role: 'user', content: [
            {type: 'text', text: 'Image A (before):'}, await imagePart(ctx.cwd, before, 'Before'),
            {type: 'text', text: 'Image B (after):'}, await imagePart(ctx.cwd, after, 'After'),
            {type: 'text', text: question},
          ]}],
        });
        if (Buffer.byteLength(body) > MAX_BODY_BYTES) {
          ctx.ui.notify('The combined request exceeds 5 MiB. Use smaller screenshots.', 'error');
          return;
        }
        ctx.ui.setStatus('inkleberry-compare', 'Comparing screenshots…');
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
          ctx.ui.notify(requestError(response.status), 'error');
          return;
        }
        const choice = (await response.json()).choices?.[0];
        const content = choice?.message?.content;
        if (choice?.finish_reason !== 'stop' || typeof content !== 'string' || !content.trim()) {
          ctx.ui.notify('The comparison did not return a complete answer.', 'error');
          return;
        }
        const answer = stripVTControlCharacters(content)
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
    },
  });
}
