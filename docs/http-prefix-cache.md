# Opt-in HTTP prefix reuse

Prefix reuse caches native computation for an exact token prefix, not finished
answers. It remains **off by default**. Keel, CUDA, inference ABI, numerical
defaults and native cache algorithms are unchanged. The scheduler uses the
existing provider request scope; HTTP remains independent of network backends.

## Enable explicitly

For the existing credential-file service configuration:

```dotenv
INKLEBERRY_SERVE_PREFIX_CACHE=1
INKLEBERRY_SERVE_HOST_BUDGET_MIB=2048
```

Keep the existing private `INKLEBERRY_API_KEY_FILE` or systemd credential. Validate
with the paired server's `--check-config` before activation. Invalid boolean,
missing credential or missing/nonpositive budget fails closed. The budget limits
the provider's owned host allocations through its existing allocator, including
model/child-session/cache allocations. It is not a process-RSS, mapped-file,
vendor-memory or GPU-memory limit. Size it for the model/context and workload;
insufficient memory can make the worker unready and require restart with a
corrected budget. There is no hidden fallback, retry or answer cache.

The example's one credential identifies one trust domain (`configured-key`).
Sharing that credential shares its cache domain; it is not multi-user
authentication. Embedded servers can supply `ifn_http_config.authorize` to map
credentials to stable, distinct verified principals. Prefix-enabled HTTP requires
this policy and nonempty credentials. Do not derive principals from an unverified
header/body/tenant claim. Principal IDs may not be reassigned to another trust
domain during the model/session lifetime.

## Boundaries and lifetime

- The core's `prefix_cache` flag is 0/1 and opt-in. It copies admitted principal
  bytes and derives a worker-local request scope from that copy. Submitted
  `cache_scope` remains forbidden, including for trusted-envelope callers; HTTP
  rejects client scope options. Prefix-enabled envelopes require the current
  exact request-record size so copying cannot discard unknown input tails.
- Model/session ownership provides the model/configuration boundary; native cache
  state cannot move between those handles. Scope changes invalidate reuse before
  native execution. The existing native implementation retains one bounded
  current cache, not a per-user cache registry, shared disk cache or distributed
  service. Switching principals can evict useful work.
- Active cancellation/error follows the provider's existing invalidation rules.
  The next same-principal request must recover cold; later requests may warm it.
  A queued cancellation has executed no native work and need not evict an otherwise
  safe cache. Authentication/input rejection likewise creates no native cache work.
- Bind checks compiled/model-supported prefix capability, rather than requiring
  it already enabled in a newly prepared session. Unsupported providers fail bind.
  The inference function table, transport vtable and ordinary response bodies are
  unchanged. Optional serving headers/static libraries must be rebuilt together.
- Reused-token metadata is accepted only with cache policy enabled and only up to
  the reported input-token count. Invalid provider accounting is a worker error;
  it cannot inflate authoritative metrics.

Authenticated, fixed-cardinality metrics:

| Metric | Meaning |
| --- | --- |
| `ifn_serving_prefix_cache_enabled` | Configured policy, not proof a cache is populated. |
| `ifn_serving_prefix_reused_tokens_total` | Valid provider-reported reused input tokens, counted once at retirement, including valid partial/cancelled work. |
| `ifn_serving_prefix_reuse_requests_total` | Retired requests with a nonzero valid reused-token count. |

No principal, credential, prompt or cache key becomes a metric label. Total prompt
usage remains the complete input length; reused tokens do not reduce that value.
Short or different prefixes can legitimately miss; identical answers alone do
not establish a cache hit. Compare actual reused-token counters and first-output
latency for the same workload.

## Verification

CPU tests cover authenticated-principal handoff/copy lifetime, forged scopes,
principal changes, capability refusal, invalid reuse counts, cancellation recovery,
single retirement accounting, credential/budget validation and default-off behavior.
They use provider doubles and do not establish native cache correctness.

`tools/qualify_prefix_http.py` reuses the frozen native/HTTP tasks and bounded
compiler grader. An isolated epoll worker first cancels active native work before
each case, requires the following request to miss, then measures five warm repeats
over collected/SSE. Long-context warm requests must report actual reuse and all
responses must match the uncached native baseline. Quality gates remain separate
from parity (the known prose length failures must remain visible). It checks
clean shutdown, reconciled metrics and post-warmup memory/descriptor/thread growth.
The script owns its server and never targets an existing service.

Use the [held-out qualification](heldout-http-qualification.md#reproduce) build and
arguments with `tools/qualify_prefix_http.py` and a new external output directory;
add `--host-budget-mib 2048`. It uses the same explicit idle-RTX UUID guard,
source manifest and offline compiler image. No completion backend is used.
The CLI flags do not install/restart a service or enable caching globally.

Real native cross-scope hit/miss and cancellation coverage also lives in the
installed-ABI [worker lifetime suite](worker-lifetime-qualification.md). HTTP
principal policy and native scope isolation are separate contracts; test both.
Different devices/profiles require their own qualification before broader claims.

The [RTX HTTP qualification report](validation/http-prefix-cache-2026-12-01.md)
records exact native parity, real reuse, cancellation recovery, latency and
resource measurements, including the remaining quality and coverage limits.
