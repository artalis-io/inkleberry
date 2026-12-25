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

## Startup profiles

The CLI and packaged service resolve the profile once through
[`ifn_serve_profile_find`](serve_options.c). The [linked profile table](serve_profiles.c)
keeps the production descriptors together. Each descriptor supplies
artifact requirements, allowed policies, the HTTP alias and the batch profile.
Each provider still verifies its artifacts and must implement the selected
extensions before the worker becomes ready.

| Profile | HTTP alias | Serving policy | Requirements |
| --- | --- | --- | --- |
| `ar` (default) | `inkling-mini` | Latency or throughput | Vision requires latency with prefix caching off |
| `fixed`, `adaptive` | `inkling-mini` | Latency | Verified MTP weights |
| `mtp1` | `inkling-mini` | Fixed throughput | Verified MTP weights |
| `small-vision` | `inkling-small` | Singleton latency | [Separate vision build](../../docs/serving-vision.md#small-singleton-pilot), one image up to 512 cells, no tools or cache |
| `small` | `inkling-small` | Throughput with refill | [Experimental source build](../../experimental/small/README.md), text only, no host prefill slices, context up to 8,704 |

The packaged service accepts Mini profiles only. Small requires the explicit
CLI provider path and either a backend key or gateway-managed loopback mode.
Changing models requires replacing the worker.

## Model input and output

Each model descriptor selects an internal [adapter](serve_tokenizer.h) before
the provider worker starts. Mini and Small share the [Inkling implementation](serve_tokenizer.c).
It owns the verified tokenizer, chat counts, distinct loop and worker scratch,
optional tool and image handlers and the storage backing draft request
extensions. The worker takes the checkpoint format from the same adapter.
The host releases the adapter after worker join and HTTP destruction on
normal shutdown. Provider text generation still owns stop detection and
reasoning channels. Batch request extensions remain a host policy.

A new family must supply its own format and opener. Do not select a tokenizer
by filename or alias, or borrow Inkling token IDs. Keep packaged file checks
specific to the supported distribution. There is no Mistral serving profile.

## Mini throughput

Set `INKLEBERRY_SERVE_POLICY=throughput` for two lanes. The cohort wait is
`INKLEBERRY_SERVE_COHORT_WAIT_MS=1..100` (default 2). All throughput profiles
disable prefix caching. See [the policy and ownership contract](../../docs/fixed-cohort-serving.md).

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
