// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
const MAX_BYTES = 5 * 1024 * 1024;
const MAX_MESSAGES = 64;
const OMITTED = '[Earlier screenshot omitted]';

function parts(message) {
  return Array.isArray(message.content) ? message.content : [];
}

function isToolAttachment(message) {
  return parts(message)[0]?.type === 'text' &&
    parts(message)[0]?.text === 'Attached image(s) from tool result:';
}

function historyCuts(messages, start, newest) {
  const pending = new Set();
  const ids = new Set();
  const cuts = [];
  for (let i = start; i < messages.length; i++) {
    const message = messages[i];
    if (message.role === 'tool') {
      if (!pending.delete(message.tool_call_id)) return [];
      continue;
    }
    if (pending.size) return [];
    if (i > start && i <= newest && message.role === 'user' &&
        !isToolAttachment(message)) cuts.push(i);
    for (const call of message.tool_calls ?? []) {
      if (message.role !== 'assistant' || !call.id || ids.has(call.id)) return [];
      ids.add(call.id);
      pending.add(call.id);
    }
  }
  return pending.size ? [] : cuts;
}

/** Compact the serialized OpenAI payload. The saved Pi conversation is untouched. */
export function compactScreenshotHistory(payload) {
  if (payload?.model !== 'inkling-mini' || !Array.isArray(payload.messages) ||
      !Array.isArray(payload.tools) || !payload.tools.length) return undefined;
  let newest = -1;
  let newestPart = -1;
  let images = 0;
  for (const [i, message] of payload.messages.entries()) {
    for (const [j, part] of parts(message).entries()) {
      if (part.type !== 'image_url') continue;
      if (message.role !== 'user' && message.role !== 'tool') return undefined;
      newest = i;
      newestPart = j;
      images++;
    }
  }
  if (!images) return undefined;

  const messages = payload.messages.map((message, i) => {
    const content = parts(message);
    if (!content.some(p => p.type === 'image_url')) return message;
    return {...message, content: content.map((part, j) =>
      part.type === 'image_url' && (i !== newest || j !== newestPart)
        ? {type:'text', text:OMITTED} : part)};
  });
  const result = {...payload, messages};
  const fixedBytes = Buffer.byteLength(JSON.stringify({...result, messages:[]}));
  const sizes = messages.map(message => Buffer.byteLength(JSON.stringify(message)) + 1);
  let bytes = fixedBytes + sizes.reduce((n, size) => n + size, 0) - 1;
  if (bytes <= MAX_BYTES && messages.length <= MAX_MESSAGES) return images > 1 ? result : undefined;

  let start = 0;
  while (['system','developer'].includes(messages[start]?.role)) start++;
  // Serving requires a matched tool history before a user image in a tool request.
  let lastTool = newest;
  while (lastTool >= start && messages[lastTool].role !== 'tool') lastTool--;
  let removed = 0;
  for (const cut of historyCuts(messages, start, lastTool)) {
    while (start + removed < cut) bytes -= sizes[start + removed++];
    if (bytes <= MAX_BYTES && messages.length - removed <= MAX_MESSAGES)
      return {...result, messages: [...messages.slice(0, start), ...messages.slice(cut)]};
  }
  // Keep the latest image and tool history intact when there is no safe cut.
  // The endpoint remains responsible for rejecting an oversized request.
  return images > 1 ? result : undefined;
}

export default function screenshotCompaction(pi) {
  pi.on('before_provider_request', (event, ctx) => {
    if (ctx.model?.provider === 'inkleberry' && ctx.model?.api === 'openai-completions')
      return compactScreenshotHistory(event.payload);
  });
}
