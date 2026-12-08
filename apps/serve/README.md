# Serving application composition

`serve.c` is the production native server entry point. `serve_options.*` owns
application configuration/credential policy; `serve_log.*` owns the bounded log
sink. Worker/thread and service-supervision composition belongs here, outside
library/provider code. Protocol, lifecycle, model-tool and transport implementations
remain separate under `src/serving/` and use their existing public interfaces.

Build with `make serving-native`; configure and package using the existing
[serving guide](../../docs/serving-package.md). Executable names, environment
variables and deployment paths are unchanged. This directory contains no model,
credential or geographic/customer data. Embedding examples remain in `examples/`.

Optional `INKLEBERRY_SERVE_POLICY=throughput` selects fixed B2 greedy MMA, with
`INKLEBERRY_SERVE_COHORT_WAIT_MS=1..100` (default 2). It requires `ar` and no prefix
cache. `latency` preserves existing singleton profiles. See
[the complete policy and ownership contract](../../docs/fixed-cohort-serving.md).

Throughput requires the optional provider incremental lifecycle. A finished HTTP
member completes and retires before peers; newly admitted requests remain queued
until the fixed cohort's shared owner closes. Singleton latency serving is unchanged.

Opt-in `INKLEBERRY_SERVE_REFILL=1` allows FIFO queued work to enter a retired
physical lane while a peer keeps decoding. It requires throughput policy and the
provider refill extension; the default is `0`. Prefill is sequential and can pause
a peer. Request arithmetic remains `grouped-mma-v1`; no model, quantization or
kernel policy changes with lane membership. See the [refill contract](../../docs/design/http-lane-refill.md).

`POLICY=throughput`, `PROFILE=mtp1` selects the explicit one-proposal provider
profile. It requires verified draft weights and disables refill, sliced prefill
and prefix reuse. The composition root supplies the opaque profile identity to
lifecycle/HTTP; those layers do not interpret model arithmetic. See
[fixed-cohort serving](../../docs/fixed-cohort-serving.md).
