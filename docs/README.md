# Documentation index

Start with the [README](../README.md) for a first request. Check the
[readiness matrix](release-readiness.md) before relying on a measured
result. Each server process loads one model and one provider build.

Using a source archive? It includes selected guides. For repository-only
links such as the Small pilot runbook, experimental builds and model
boundary notes, open the [repository](https://github.com/artalis-io/inkleberry)
at the matching revision. See [release contents](releases.md).

## Choose a worker

| Workload | Start here | Limits and evidence |
| --- | --- | --- |
| Mini text and tools | [Packaged server](serving-package.md), [operations](serving-operations.md), [tools](long-context-tools.md) | [Throughput and refill](fixed-cohort-serving.md), [prefix reuse](http-prefix-cache.md), [profile benchmarks](serving-profile-benchmarks.md) |
| Mini images | [Enable vision](serving-vision.md#explicit-deployment-profile), [C API](provider-vision.md) | [Image pairs](serving-vision.md#before-and-after-screenshots), [native 4K](serving-vision.md#native-4k-uhd), [worker isolation](serving-vision.md#keep-interactive-text-responsive) |
| Small paired text | [Build](../experimental/small/README.md), [isolated pilot](performance/small-decode/small-pilot.md) | [Gateway measurements](performance/small-decode/provider-gateway.md), [HS handover](performance/small-decode/hs-integration-handover.md) |
| Small singleton vision | [Build and launch](serving-vision.md#small-singleton-pilot), [C API](design/small-vision-contract.md#s-v3-singleton-provider) | [Quality and latency](design/small-vision-contract.md#s-v5-transition-and-quality-measurements), [retention experiment](design/small-vision-retention.md#s-v8-result) |

## Use the server

- [OpenAI chat and endpoints](serving-contract.md), [Anthropic Messages](anthropic-messages.md), [HTTP examples](../examples/http/).
- [Context limits](serving-context.md), [lifecycle](serving-lifecycle.md), [transport](serving-transport.md), [gateway trust boundary](gateway-managed-serving.md).
- [Metrics](serving-qualification.md), [client and gateway tests](validation/client-gateway-2026-12-08.md), [Pi integration](pi-qualification.md), [Pi reliability](pi-reliability.md).

## Build and embed

- [Build and validation](build.md), [library integration](library-integration.md), [embedding](embedding.md), [storage](storage.md), [conversation streaming](conversation-streaming.md).
- [Inference ABI](inference-abi.md), [batching](provider-batching.md), [incremental lifecycle](provider-incremental-lifecycle.md), [prefill slices](provider-batching.md#bounded-prompt-admission-optional-id7).
- [Project map](project-structure.md), [model boundaries](design/model-boundaries.md), [numerical profiles](design/numerical-execution-profiles.md), [engineering guide](../AGENTS.md).
- [Windows portability](design/windows-portability.md), [experimental Ampere](experimental-ampere.md), [CPU reference](design/cpu-reference-backend.md).

## Validate and release

- [Release procedure](releases.md), [Mini checklist](mini-release-checklist.md), [runtime package](runtime-package.md), [v0.6.0 notes](release-notes-v060.md), [changelog](../CHANGELOG.md).
- [Semantic acceptance](semantic-acceptance.md), [worker lifetime](worker-lifetime-qualification.md), [prefill cancellation](prefill-cancellation.md), [task evaluation](https://github.com/artalis-io/inkleberry/blob/main/eval/README.md).
- [AR endurance](validation/cohort-endurance-2026-12-07.md), [MTP1 endurance](validation/mtp-fixed-soak-2026-12-08.md), [recovery](serving-endurance.md).
- [Formal verification by protocol](formal-verification.md), [continuous batching](formal-continuous-lifecycle.md), [logger](formal-logger.md), [deadline ordering](deadline-timer-ordering.md), [audits](audits/README.md).

## Research and evidence

Designs in [design/](design/) include proposals and experiments. Check
their implementation status before using them as operating instructions.
[Validation records](validation/) apply to the recorded revision,
hardware, checkpoint and workload.

- [Architecture assessment](audits/2026-12-23-architecture.md), [consistency design](design/architecture-and-numerical-consistency.md), [Experimental Mistral Nano](design/mistral-nano.md), [Nano integration record](design/nano-port.md), [Nano-150 checkpoint](design/nano-125.md#nano-150-checkpoint).
- [Small development log](design/inkling2-small.md), [optimization plan](design/inkling2-small-optimization.md), [accelerated numerical contract](performance/small-decode/accelerated-numerical-contract.md).
- [Mini vision design](design/vision-input.md), [model](vision-model.md), [encoder](vision-encoder.md), [decoder handoff](vision-native-handoff.md).
- [Batched decode](design/batched-decode.md), [speculative verification](design/batched-speculative-decode.md), [prefill fairness](design/chunked-prefill-fairness.md).
- [Phase benchmarks](phase-benchmarks.md), [reference comparison](phase-hf-reference.md), [precision](precision-tradeoff.md), [layer traces](layer-traces.md), [quantization diagnosis](quantization-diagnosis.md).
