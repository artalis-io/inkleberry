# Ask Inkleberry

Let Codex, Claude Code and Pi delegate a bounded task
to an operator-selected model through one MCP tool. The calling harness owns
the conversation, permissions and any action taken on the result.

```text
Codex / Claude Code / Pi
          │ MCP stdio
          ▼
    inkleberry-mcp
          │ OpenAI-compatible inference API
          ▼
 local Inkleberry / remote endpoint / Herding Sparks gateway
```

## Tool contract

Expose `ask_inkleberry` and `list_inkleberry_models`. Keep the tool name tied
to the service and pass the model as a separate argument. Some clients
namespace the tool name in their UI, such as
`mcp__inkleberry__ask_inkleberry` in Pi.

```json
{
  "task": "Review this function for off-by-one errors. Cite evidence from the snippet.",
  "model": "inkling-mini",
  "context": [
    {"label": "src/window.c", "text": "source excerpt supplied by the caller"}
  ],
  "max_output_tokens": 1024,
  "timeout_ms": 45000
}
```

Only `task` is required. Omit `model` to use the configured default. A label is
display text. The adapter only receives the provided text and never opens
a file named by a label. Reject unknown fields and requests above operator
limits before dispatch. Example defaults are 1,024 output tokens and a
45-second deadline, with a bounded queue and per-route concurrency.

Return MCP text content for client compatibility and structured content with
`answer`, the selected alias, the upstream-reported model when available,
`finish_reason`, `elapsed_ms`, and usage when supplied. Expose `length` as a
distinct finish reason. An upstream tool call is an unsupported result in V1.
It cannot trigger a second request or execute a command. Return typed errors
for unknown model, unavailable route, authorization failure, busy, timeout and
upstream protocol failure. Do not retry generation or silently switch models.

## Model selection and endpoint configuration

Model discovery lists only aliases permitted by the local adapter
configuration. Return each alias and an optional operator description. A
configured model remains listed during outages. Listing does not require
credentials or upstream availability. During qualification, verify configured
model IDs against `GET /v1/models` where the upstream exposes that endpoint.
Each generation sends the configured model ID in `POST /v1/chat/completions`.
Several aliases can point at one instance, or route to different instances or
a gateway. A model selection never triggers arbitrary model loading.

The operator controls endpoints and credentials. Tool arguments cannot contain
an endpoint URL, model path, headers or credentials. This keeps a tool call
from redirecting context or an API token to a caller-selected destination.

Illustrative adapter configuration:

```toml
default_model = "inkling-mini"

[models.inkling-mini]
endpoint = "local"
upstream_model = "inkling-2-mini"

[models.inkling-mini-sparks]
endpoint = "sparks"
upstream_model = "inkling-2-mini"

[endpoints.local]
base_url = "http://127.0.0.1:8080/v1"
api_key_env = "INKLEBERRY_LOCAL_API_KEY"

[endpoints.sparks]
base_url = "https://gateway.example/v1"
api_key_env = "HS_API_KEY"
```

Each example model ID must match the target deployment's configured ID.
Use an explicitly configured authentication mode if a trusted local listener
allows anonymous requests. Disable redirects and allow plain HTTP only for an
explicit loopback endpoint. Credentials stay in the adapter environment.
Hosts receive neither upstream credentials nor transport configuration in
tool results.

| Deployment | Process ownership | Adapter behavior |
| --- | --- | --- |
| Local run | Operator starts the packaged Inkleberry server or a local service starts it once. | Connect to the configured loopback URL. Multiple harnesses share that server. |
| Direct endpoint | Operator runs a remote Inkleberry service. | Connect to an HTTPS base URL using its scoped key. |
| Herding Sparks | HS owns the public endpoint, client authorization, quotas and audit. Inkleberry listens privately behind it. | Connect to the gateway HTTPS base URL with a scoped HS credential. Pin its model alias and respect gateway refusal and quota responses. |

Local operation means the packaged inference server can run on the same host
and work offline. The stdio adapter is lightweight and starts independently.
Automatic local server launch can be evaluated separately. If added, it should
be an explicit operator mode with one owner, readiness checks, and shutdown of
only the process it started. Each client invocation must not load a separate
copy of model weights. Existing gateway-managed loopback serving remains the
gateway workstream's deployment interface.

## Client setup and responsibilities

All three clients use one MCP implementation over stdio. Target client builds
that support standard initialization and tool discovery with the pinned MCP
SDK. Pin the actual client versions used for acceptance. The commands below assume the independently installed adapter is on PATH.
See the [adapter README](../../integrations/mcp/README.md) for installation
and the qualification record.

```sh
codex mcp add inkleberry -- inkleberry-mcp --config /path/to/inkleberry.toml
claude mcp add --transport stdio inkleberry -- inkleberry-mcp --config /path/to/inkleberry.toml
pi mcp add inkleberry -- inkleberry-mcp --config /path/to/inkleberry.toml
```

- **Codex** uses its existing MCP client. The model field chooses the delegated
  inference target. Codex retains its own model provider and subagent settings.
- **Claude Code** discovers the same tools. A project may allow the tools in
  an existing Claude subagent, which can delegate to the selected Inkleberry
  model and review its result.
- **Pi** uses built-in MCP on current releases. Set the server's
  `exposure` to `direct` in `mcp.json` or from `/mcp` so the model sees the
  tool directly. Existing Pi model configuration still controls the primary
  chat model and can independently point at Inkleberry. Target the built-in
  MCP client first and qualify an older-client adapter only if needed.

A call yields an answer or proposed change. Shell access, repository writes,
persistent sessions, image inputs and recursive agent orchestration are
outside V1. The adapter does not request MCP sampling, workspace roots or
elicitation. Any workspace data in a tool call is transferred to the
configured inference target and may also appear in the client's existing
transcript. Local routes suit context that should stay on that machine.

## Repository layout

Place the optional adapter in `integrations/mcp/` at the repository root.
Keep its implementation, dependency lock, adapter tests, configuration example
and Codex, Claude Code and Pi setup examples in that directory. The design
stays under `docs/design/`.

Build, test and package `inkleberry-mcp` independently. Its only runtime
connection to Inkleberry is the documented HTTP inference API. The adapter
can be installed on a client machine without a model, CUDA or native
Inkleberry libraries. Building or embedding Inkleberry requires no MCP SDK,
and the existing inference and serving packages do not ship the adapter by
default. Adapter tests can use a fake HTTP backend without building the engine.

## Execution and acceptance

Reuse an MCP SDK for protocol handling and the existing OpenAI-compatible HTTP
surface for inference. The adapter accumulates bounded SSE output and
returns one tool result. On cancellation, deadline or stdio EOF, abort the
upstream request, release the admission slot, and suppress late model results. The pinned SDK
can acknowledge a client cancellation with a protocol error response.
If a gateway fails to propagate disconnects, qualify that behavior and bound
upstream execution independently before approving that route.

1. Exercise discovery, default and explicit model selection, unknown model and
   unavailable route, bounds, redaction, upstream errors and refusal to follow
   redirects against two fake routes with distinct model IDs. Verify exact
   upstream routing and that failed calls cannot fall back to another model.
2. Run the packaged adapter against real local Inkleberry. Verify abort during
   a running request, recovery on the next call, concurrent admission and
   bounded output. Exercise stdout protocol framing and stderr diagnostics.
3. In each pinned client, discover the tools and make one real model call.
   Exercise explicit model choice, client-visible errors and cancellation.
   Record the exact versions, configuration without secrets and pass/fail/skip.
4. Qualify the HS option in an isolated environment with a scoped credential.
   Verify authorization, quota rejection, model routing and cancellation
   through the actual gateway. Keep production configuration untouched.

References: [MCP tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools),
[Codex MCP](https://developers.openai.com/codex/mcp),
[Claude Code MCP](https://code.claude.com/docs/en/mcp),
[Pi MCP](https://docs.pi.dev/latest/mcp),
[Inkleberry serving contract](../serving-contract.md),
[Gateway integration design](client-gateway-integration.md).
