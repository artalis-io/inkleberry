# Public HTTP client

`client.py` uses Python's standard library and the public HTTP/SSE contract only.
It works with an installed server; no inference library or CUDA imports are needed.

```sh
python3 examples/http/client.py --base-url http://127.0.0.1:8080 --key-file /private/api-key
python3 examples/http/client.py --base-url http://127.0.0.1:8080 --key-file /private/api-key --cancel-after 3
```

The URL is the backend root, **without `/v1`**. The first call counts the exact
chat prompt through `/tokenize`; the second streams `/v1/chat/completions`.
The sample displays model output locally; keep it out of shared operational logs.

Closing the stream requests cancellation through disconnect. It is not proof of
immediate GPU retirement. Only explicit pre-admission HTTP 429/503 responses are
retried, with bounded `Retry-After` delay. A broken or errored stream is never
silently replayed, since the original request may already have executed.

For tool clients, collect arguments by call index and wait for a normal completed
`tool_calls` finish and `[DONE]`. Validate complete JSON before executing tools.
After cancellation/interruption, discard the incomplete assistant turn; do not
invent tool results or resend partial calls. The pinned real-Pi compatibility
harness lives in `tools/pi/`, with controllers in `tools/qualify_pi.py`; it is not
part of this client example or the serving runtime.
