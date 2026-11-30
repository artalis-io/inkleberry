# Pi coding-agent qualification

Pi is an external client, not a dependency of the inference provider, serving
lifecycle, HTTP coordinator or Keel transport. The optional client fixture uses
Pi's actual SDK, tool schemas, built-in tool implementations, session files and
OpenAI Chat Completions provider. It does not rewrite API requests or execute
tools inside Inkleberry.

## Qualified contract

Pin `@mariozechner/pi-coding-agent`, `pi-ai`, `pi-agent-core` and `pi-tui` to
**0.73.1**. The client checks all four versions. Node 22.22.0 was exercised. Pi's
package names have since been deprecated upstream; this is a reproducible pinned
qualification, not a recommendation to install an untested newer release.

Use this custom-provider model in an isolated Pi `models.json`:

```json
{
  "providers": {
    "inkleberry": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "IFN_PI_API_KEY",
      "models": [{
        "id": "inkling-mini",
        "name": "Inkleberry Finn",
        "reasoning": false,
        "input": ["text"],
        "contextWindow": 8192,
        "maxTokens": 1024,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "compat": {
          "supportsStore": false,
          "supportsReasoningEffort": false,
          "maxTokensField": "max_tokens"
        }
      }]
    }
  }
}
```

`IFN_PI_API_KEY` names an environment variable in this pinned Pi release. Keep
credentials outside Git. Production service mode still requires its separate
private credential file and verified model hashes, with
`INKLEBERRY_SERVE_TOOLS=1`. No authentication bypass is added.

The limits above match the current native service session (8192 tokens), rather
than advertising the model's maximum context as usable server context. Pi sends
`stream_options.include_usage`; it also sends text content parts and parsed tool
history. Inkleberry accepts bounded text-only content arrays, framing each part
according to the checkpoint template. Images and unknown part fields fail
explicitly. Required/named tool choices, strict schemas and parallel-call controls
remain unsupported as documented in the tool contract.

## Automated real-client workflow

The macOS supervisor consumes an existing Pi installation and Node/ripgrep
executables. It installs nothing, clears inherited environment credentials,
disables extensions, skills, personal context discovery, updates, Pi-level retries and
compaction (the pinned HTTP SDK can still retry an HTTP error), and runs descendants inside `sandbox-exec`. Personal user files are
unreadable; writes are restricted to a newly created evidence directory, and
network access is restricted to the supplied loopback port. Use an ephemeral
qualification API key and a separately started, idle-GPU-guarded server.

```sh
python3 tools/qualify_pi.py \
  --node /absolute/path/to/node \
  --client-root /absolute/path/to/client \
  --base-url http://127.0.0.1:8080/v1 \
  --key-file /external/qualification-api-key \
  --output /external/new-pi-qualification
```

`--client-root` contains
`node_modules/@mariozechner/pi-coding-agent`; for an existing Homebrew global
installation this may be `/opt/homebrew/lib`. `--rg` can select an existing
ripgrep executable. The supervisor never modifies that installation. It refuses
an existing output directory and bounds the process tree to 300 seconds by
default (`--timeout`, maximum 900). The client also bounds total HTTP attempts to
30. A tool loop, API error, failed test or missed cancellation fails qualification.

The checks perform:

1. Read a disposable JavaScript implementation/test, repair an addition bug, and
   run `node --test` through Pi. Independently rerun the original test and verify
   that the agent did not edit it.
2. Dispose the session, reopen its actual Pi session file, verify retained history,
   and rerun tests through a new session/client connection.
3. Search with Pi's `grep`, edit with its `edit` tool, and rerun independent tests.
4. Observe an active server job through metrics, abort Pi, require an increased
   native-cancellation counter and zero retained/active jobs, then require the
   same session to answer an arithmetic probe correctly.

Outputs include `client.json`, `supervisor.json`, `client.log`, request/event
JSONL, independent test output, final metrics, and `state/run/report.json`.
Captured payloads contain only the synthetic fixture; authorization headers are
never captured. A missing report after an early setup failure is a failed run,
with the setup error retained in `client.log`.

For a contained Linux client, `tools/pi/Dockerfile` builds the pinned client with
`npm ci --ignore-scripts`; it adds no dependencies to application images. Mount
only disposable `/workspace` and `/state` directories and a read-only
`/credentials/api-key`; provide `IFN_PI_BASE_URL` and use dropped capabilities,
`no-new-privileges` and a read-only root. The image build is supplementary: the
recorded real workflow ran under the macOS supervisor, not this container. Do not
run the JavaScript fixture unconfined in a real source checkout.

## SSH without forwarding

Where SSH forwarding is permitted, an ordinary loopback forward is sufficient.
`core` currently prohibits it. The optional standard-library
`tools/pi/ssh_relay.py` uses ordinary SSH command execution instead. Copy that
helper to a dedicated remote qualification directory first, then run:

```sh
python3 tools/pi/ssh_relay.py local \
  --port 18080 --key-file /external/qualification-api-key \
  --ssh-host core \
  --remote-helper /external/qualification/ssh_relay.py \
  --remote-port 8080 \
  --remote-key-file /external/qualification-api-key
```

Point the supervisor at `http://127.0.0.1:18080/v1`. Both key files refer to the
same ephemeral qualification credential, provisioned for the isolated test
server. The relay accepts only the qualification health/metrics/model/chat paths,
forwards JSON/SSE bytes without adapting the protocol, binds only loopback, and
propagates early client EOF even before upstream response headers arrive. It does
not change SSH configuration. Stop it after qualification. It is test plumbing,
not an application server, deployment mechanism or supported public gateway.

## Regression coverage and limits

`make serving-tools-check serving-http-check` runs credential-free CPU regressions
for captured Pi payload admission, checkpoint framing, Unicode/control-token
boundaries, malformed/unsupported content parts, allocation faults, real sockets,
relay UTF-8 and cancellation before headers. Existing lifecycle, transport,
sanitizer and installed-consumer checks remain separate.

See [the native receipt](validation/pi-2026-11-30.md). This small synthetic project
proves interoperability and cancellation/recovery for the recorded configuration;
it does not qualify arbitrary repositories, long autonomous sessions, every Pi
extension, other GPU architectures or general coding-agent quality. A broader
prompt encountered a tool loop during discovery. Keep the bounded failure check;
do not hide it by changing kernels, goldens or numerical defaults.

The separate [multi-turn reliability suite](pi-reliability.md) adds fixed multi-file tasks, independent private acceptance tests, error recovery and tool-loop limits; use `--suite reliability`.
