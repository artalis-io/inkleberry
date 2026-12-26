# Anthropic Messages API

The same Inkleberry server exposes Anthropic Messages alongside OpenAI chat
completions. Both share admission, per-principal limits,
deadlines, cancellation and readiness. The examples below use Mini.
For Small image requests follow the [singleton restrictions](serving-vision.md#small-singleton-pilot)
and use `inkling-small`.

## Quickstart

Start the [packaged loopback server](../README.md#quickstart). Use the same
operator key and model alias as the OpenAI API.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/messages \
  -H "x-api-key: $(cat "$INKLEBERRY_API_KEY_FILE")" \
  -H 'anthropic-version: 2026-10-21' \
  -H 'content-type: application/json' \
  -d '{"model":"inkling-mini","max_tokens":128,"messages":[{"role":"user","content":"Hello"}]}'
```

Set `"stream":true` for named SSE events. Use
`POST /v1/messages/count_tokens` with the same model, system, messages, and
optional tool declarations, omitting generation options. It returns
`{"input_tokens": …}` without admitting a generation.

The server accepts either `x-api-key` or `Authorization: Bearer …` in
standalone mode. Supply one credential and API version `2026-10-21` or `2023-06-01`.
In gateway-managed mode, the loopback backend expects the version and no
client credential. The gateway must enforce its own client policy and strip
both authentication headers before forwarding.

## Supported features

- Collected text and named SSE events, with native stop reason and token usage.
- System strings or ordered text blocks, user/assistant turns, and required max
  output tokens. The older API version also accepts temperature, top-p and top-k.
- Client tools and correlated tool results using the existing tool adapter.
  Enable `INKLEBERRY_SERVE_TOOLS=1`; tool choice supports `auto` and `none`.
  Clients execute tools and return their results.
- Inline base64 PNG/JPEG image blocks and image tool results when vision is
  enabled. The [vision serving profile and limits](serving-vision.md) apply,
  including the one-image default and opt-in comparison policy.
- Authenticated token counting, including rendered image placeholders and
  tool history.

This is a Messages subset for a local model. Unsupported fields, block types,
and forced tool choice fail validation. Hosted Anthropic features, remote
image fetching, extended thinking, custom stop sequences, and server-side
tools are outside the subset. An interrupted stream is a failed request and
has no successful `message_stop`.

Use an Anthropic SDK with the server's base URL, a local operator key, and
`model="inkling-mini"`. See the [Anthropic Messages reference](https://platform.claude.com/docs/en/api/messages)
and [streaming event reference](https://platform.claude.com/docs/en/build-with-claude/streaming).
