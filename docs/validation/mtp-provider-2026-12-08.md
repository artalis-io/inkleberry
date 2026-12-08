# Explicit MTP1 public provider qualification — 8 December 2026

The shared provider at `21c121b1cb3217c54af4fc31b007c38f33aa5091` passed the frozen
B2 short and long corpora through the installed public inference tables on core-1.
The client linked the public shared provider; it did not call a private executor.

| Campaign | Cohorts | Member results | Result |
| --- | ---: | ---: | --- |
| Existing AR control | 24 | 40 | Pass |
| Explicit MTP1 | 24 | 40 | Pass |
| ID5 MTP1 retirement | 24 | 40 | Pass, 14 early retirements |
| Long-output MTP1 | 12 | 20 | Pass |

Greedy tokens matched unchanged frozen MMA references across membership/order,
solo occupancy, cancellation and repeated cohorts. Terminal profile identity and
usage matched the selected request. Each campaign verified unchanged source and
binary hashes and recorded target, tokenizer and draft identities. The long
campaign took 204.35 seconds; that is total test time, not decode throughput.

CPU provider tests reject missing/mismatched profiles, incompatible weights,
cache scopes, sampling and conflicting tuning in either extension order. They
also check explicit speculation requirements, retained attachments and refusal
of unsupported ID6/ID7 MTP modes. Installed C and C++ consumers execute one-shot
and incremental cancellation/retirement with the public headers; their native
boundary is explicitly mocked and is not numerical evidence.

vLLM was restored via hsctl with HTTP 200, active/running and zero restarts.
[Full receipts](mtp-provider-2026-12-08.json) retain the separate source identity;
the subsequent MSVC boolean-normalization fix changes no admitted configuration.
HTTP integration is qualified separately. No kernels, goldens or quantization
changed; no throughput or fresh eight-hour MTP endurance claim is made here.
