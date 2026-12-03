# Native B=2 MMA task quality and request latency — 3 December 2026

Both profiles pass **16/16 scored request/profile outputs**: seven task types,
with arithmetic repeated in another pair, for eight outputs per profile. Generated
C from both profiles compiled and passed the independent runtime tests. The
long-budget MMA isolation campaign also passed all 36 trials and eight legacy
replays. This clears this functional task smoke; it is not broad model-quality
certification or production serving qualification.

## Independent task checks

Only prompt text enters the native client. Expected answers stay in Python; no
engine or kernel implements task-specific scoring. New arithmetic, JSON, copy,
retrieval and prose prompts were frozen before their first execution. The C
interface/checker and prose structural checker reuse the existing semantic suite.
These instances are regression data after this run, not fresh reserve evidence.

| Task | External check | Legacy eager | Grouped MMA |
| --- | --- | --- | --- |
| Arithmetic | (83 × 47) − 1296 = 2605 | Pass | Pass |
| Negative arithmetic | −29 × 8 + 73 = −159 | Pass | Pass |
| Extraction | Exact JSON fields, values and integer/boolean types | Pass | Pass |
| C11 code | Compile with warnings as errors; max-array runtime tests including negative values and integer limits | Pass | Pass |
| Copy | Exact case/punctuation of `Rk9-582_mQ` | Pass | Pass |
| Retrieval | Exact `TALON-4826` from a distractor-filled prompt | Pass | Pass |
| Prose | Complete EOS framing, 40–70 words, paragraph structure, repetition/diversity checks | Pass | Pass |

Every request has a 2,048-token budget and must finish at EOS; truncation, invalid
framing and runaway repeated eight-word sequences fail assessment. Actual outputs
range from 70 to 1,428 tokens including reasoning. Prose used 1,187 legacy versus
1,428 MMA tokens; both final paragraphs were coherent winter-harbor descriptions
on assistant inspection. That is not independent human coherence certification;
the receipt retains `manual_review_required: prose`. Code used 223 / 208 tokens
and both implementations passed the compiler/runtime harness. Different output
lengths are reported rather than reclassified as kernel speed changes.

Generated code executes only in the existing pinned local sandbox image, as an
unprivileged user, offline, with a read-only root/input, dropped capabilities,
bounded CPU/memory/processes and an execution timeout. No host execution fallback,
Docker socket or GPU mount is used. Image ID is retained in the receipt; no
packages or services were installed on the host.

## Profile-local isolation

A separate test-only target builds the existing native client with a 2,048-token
output budget. It preserves the 96-token performance target. Each workload saves
legacy outputs separately, captures independent fixed-width MMA solo references,
then checks repeated collocation, physical lane/head swaps, peer masking and
padded-solo recovery against those references. Both legacy outputs are replayed
at the end. Three full collocated repetitions plus the solo/mask probes give
nine trials per pair, four pairs, for 36 trials and eight legacy replays.

All tokens match within the MMA profile under the tested occupancy changes,
including the 1,428-token output. The first-generation legacy/MMA tasks are graded
by expected results, not cross-profile token equality. No public ABI, provider,
serving, production dispatch, precision default or CUDA body changes.

## Per-request latency matters

The client records native token-ready timestamps. Legacy observations come from
its actual generation callback; MMA timestamps are recorded when the shared step
returns tokens to the host. These are native observations, not HTTP/SSE latency,
queueing latency or a monitored latency-promotion benchmark. vLLM remained
resident under explicit correctness-only admission.

| Request | Legacy steady p50 ITL | MMA p50 ITL while peer active, approximately |
| --- | ---: | ---: |
| Arithmetic | 4.26–4.27 ms | 7.0 ms |
| Negative arithmetic | 4.26 ms | 7.0 ms |
| JSON | 4.28 ms | 7.0 ms |
| Copy | 4.27 ms | 7.2 ms |
| Retrieval | 4.55 ms | 7.2 ms |

MMA padded-solo steady p50 was roughly 4.3 ms (4.55 ms on retrieval). After a peer
finishes, long code/prose replies return to about 4.3–4.4 ms per token. Thus higher
aggregate throughput comes with higher per-request ITL while both requests are
active. The separately monitored matched benchmark remains the throughput
qualification; natural-output rates here are observations, not an apples-to-apples
speedup comparison.

The JSON receipt retains p50/p95/p99 per request, interval counts, first-token gap,
steady intervals, peer-active/tail splits and aggregate decode rate for each
collocated repetition. The first MMA gap includes sequential peer prefill/handoff;
exclude it only when explicitly reporting steady decode, not from end-to-end
experience. Short responses have fewer than 100 intervals and their p99 is only
an observed tail estimate. Wider cohorts must report both aggregate throughput
and request latency; do not assume B=8 wins for interactive traffic.

## Execution and reproduction

Actual RTX PRO 6000 GPU 0 run: 83.21 seconds of native execution, exit zero. The
same pre-existing vLLM processes were explicitly admitted; initial free memory was
42,015 MiB. This was correctness-only admission, not contention-qualified timing.

```sh
python3 tools/run_batch2_tasks.py "$MODEL" \
  --gpu "$INKLEBERRY_TEST_GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" \
  --code-image "$EXISTING_PINNED_CODE_IMAGE" \
  --out "$EVIDENCE/mma-tasks"
```

Use a new evidence directory. The tool freezes prompt/image/source/model identities,
loads the model once, collects both profiles and retains all scores/failures.
Original collection/scorer hashes and later derived-latency source hashes are
separate. Raw streams and prompts remain external; the checked-in receipt contains
answers, metrics, artifact hashes and validation results.

Four new CPU regressions cover exact/type oracles, EOS/budget failure, latency
arithmetic/nonmonotonic timelines and required task/timing coverage. Existing
focused tests, both host-client configurations, lint and source packaging pass.
GPU generation and two isolated C compiler/runtime checks were actually executed.
The next scaling experiment is B=4/B=8 with matched work, profile/lane consistency,
resource accounting and per-request latency, before new MoE or graph optimization.

[Machine-readable evidence](mma-task-quality-2026-12-03.json).
