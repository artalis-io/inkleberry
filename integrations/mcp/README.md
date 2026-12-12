# Ask Inkleberry

An optional local MCP server for Codex, Claude Code and Pi. It sends bounded
text tasks to a running Inkleberry inference endpoint and returns an answer
to the calling harness. It runs on Python 3.11 or later and uses the existing
OpenAI-compatible chat-completions API over HTTP.

## Install and configure

From this directory, install the pinned dependencies and the adapter:

```sh
uv sync --locked
uv run --locked inkleberry-mcp --help
cp config.example.toml /path/to/inkleberry.toml
```

Start the inference server separately for a local deployment. Set its
actual HTTP port and model ID in the TOML file. The base URL includes the
API prefix, commonly `/v1`. For a remote Inkleberry or Herding Sparks gateway,
configure the HTTPS base URL and a model alias routed to that endpoint.
Supply the named API key environment variables to the MCP subprocess, for
example by launching the harness from a shell where they are exported.
For trusted loopback listeners explicitly configured to accept anonymous
requests, replace `api_key_env` with `allow_anonymous = true`.

Use absolute paths to the installed script and configuration:

```sh
MCP=/absolute/path/to/inkleberry/integrations/mcp/.venv/bin/inkleberry-mcp
CONFIG=/absolute/path/to/inkleberry.toml
codex mcp add inkleberry -- "$MCP" --config "$CONFIG"
claude mcp add --transport stdio inkleberry -- "$MCP" --config "$CONFIG"
pi mcp add inkleberry -- "$MCP" --config "$CONFIG"
```

Codex can explicitly forward environment variable names with `env_vars`
under `[mcp_servers.inkleberry]`. Pi requires a release with built-in MCP.
Use `/mcp` to set the server's exposure to `direct` if you want its tools
declared on every model request. Older Pi builds require a separate MCP client
extension. Keep credentials outside committed client configuration. Set the
client tool timeout above the adapter timeout so the adapter can return its
structured deadline error.

Ask your harness to use `list_inkleberry_models`, then delegate a task to
`ask_inkleberry` with an optional `model` alias. For example, “Ask Inkleberry
using inkling-mini to suggest edge cases for this excerpt.” The calling
harness chooses the exact text to supply and decides what to do with the
answer. A remote route receives the supplied text.

The adapter uses streaming upstream so client cancellation can close an active
HTTP request. It returns one bounded result to the harness. It refuses excess
concurrency immediately. Each adapter process enforces its own limits. Use
the inference server or HS gateway for shared limits across clients.

## Verify and package

```sh
uv run --locked python -m unittest discover -s tests -v
uv build --wheel
```

The stand-alone tests cover two configured routes, SSE errors and output
limits, and the installed entry point over real local stdio and HTTP sockets.
See [the design](../../docs/design/ask-inkleberry.md) for the client and gateway
qualification matrix.

The Ask Inkleberry GitHub Actions workflow builds the wheel and runs the
stand-alone tests from a clean wheel installation on Linux. It is scoped
to adapter and workflow changes and needs neither GPU access nor credentials.

To exercise the real Inkleberry HTTP frontend with its native ABI fixture,
build `.build/serving-http-host` from the repository root and pass its absolute
path as `IFN_MCP_HTTP_FIXTURE` to the same test command.

### Validation record

- Python 3.13.1 with the checked-in dependency lock. Routing, deadline,
  disconnect, cancellation and recovery passed. The native HTTP fixture
  call and fresh wheel installation passed.
- Codex CLI 0.175.0. Registered the server in a temporary configuration and
  discovered both tools through the Codex app server.
- Claude Code 2.1.332. Registered the server and confirmed the stdio connection
  through `claude mcp list` in a temporary configuration.
- Pi 1.10.0. Connected and discovered both tools with `pi mcp list` in an
  isolated configuration. The installed Pi 0.73.1 predates built-in MCP.
- Live Spark-3eb0, 2026-12-12 UTC. The adapter called the packaged
  Inkleberry 0.4.0 runtime (source prefix `ab865f7560d6`, ARM64 `sm121a`)
  over an authenticated loopback listener and the qualification SSH relay.
  An MCP protocol client selected the explicit model, got `42` in 1.370 s,
  cancelled a long request (native cancellation counter 0 → 1), then got
  `63` in 1.023 s using the default model. Both ordinary calls reported
  `finish_reason: stop`. Times include the relay and are smoke measurements.
- Live Codex CLI 0.175.0, ephemeral session with per-run stdio configuration
  and `gpt-6.2-sol` as coordinator. Its JSON event stream records successful
  `list_inkleberry_models` and `ask_inkleberry` calls against the live Spark
  setup. Explicit alias `mini` returned `42` from upstream `inkling-mini` in
  1.148 s, with 61 prompt tokens, 3 completion tokens and a normal stop.
- Live Claude Code 2.1.332 using Sonnet 5.5 and live Pi 1.10.0 using a
  scripted coordinator. Each discovered both tools, selected `mini` explicitly
  and passed the same synthetic C loop review to the packaged Inkling model on
  Spark-3eb0. Both returned index `n` and the corrected condition `i < n`,
  reporting 93 prompt tokens, 49 completion tokens and a normal stop. Adapter
  times were 1.603 s for Claude Code and 1.801 s for Pi. The original automated
  answer check expected the literal spelling `a[n]`; the recorded responses
  passed a corrected check that accepts the equivalent wording. The client
  run did not reach its Pi RPC abort step. A separate Pi RPC run verified
  that abort closed the upstream HTTP connection and a fresh Pi call recovered,
  using an HTTP fixture. Live native cancellation and recovery were verified
  separately with the MCP protocol client above.
- Generation through the production Herding Sparks gateway remains pending.
