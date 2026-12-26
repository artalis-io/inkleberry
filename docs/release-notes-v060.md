# Inkleberry Finn v0.6.0

## What ships

The Linux serving packages run Inkling-2-Mini. Choose the CUDA archive
matching the host architecture and GPU profile. Verify the archive against
`SHA256SUMS` and check `qualification.json` for the precise build and
validation scope. Deployment remains a separate operator action.

- The inference ABI stays at major 1. Model-specific state now lives in
  provider-owned handles. Session planning, checkpoint storage and image
  feature placement have separate ownership and validation paths.
- The HTTP host uses Keel 3.6.9. Changing the event backend rebuilds the
  transport archive. The Messages sampling ceiling comes from the model
  adapter. Older HTTP configuration records retain the 200058 limit.
- The source includes CPU reference inference and scalar, AVX2 and NEON
  operator paths. See the [CPU guide](design/cpu-reference-backend.md)
  for tested configurations and numerical limits.

## Experimental Small provider

The repository offers separate dual-GPU builds for paired text and
singleton vision. Small requires its own provider and companion libraries.
Use the [Small guide](../README.md#small-vision-pilot) at this tag.
The Mini binaries and embedding distribution do not include Small weights
or the experimental worker.

The standard cache policy remains in place. In a separate Small diagnostic,
both policies scored 60/60 on direct photo prompts and 57/60 on padded
prompts with a 256-token limit. Those results do not qualify Mini packages.

## Operational limits

Use the default Linux epoll backend. The [axis audit](audits/2026-12-26-axis-audit.md)
records cancellation failures on Darwin poll and pollcomp and teardown
failures on pollcomp. Neither optional backend is qualified for serving.
The [C audit](audits/2026-12-26-c-audit.md) records the pre-release checks
and findings on the original vision PR. Consult the release qualification
asset for the final revision. Build and configuration checks alone do not
establish model quality, latency or sustained service reliability.
