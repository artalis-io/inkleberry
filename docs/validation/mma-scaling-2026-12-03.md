# Fixed-cohort MMA scaling — 3 December 2026

The native experimental grouped path scales across two, four and eight independent
histories on one RTX PRO 6000 Blackwell. This is native decode qualification;
provider scheduling, HTTP latency and production promotion are outside this result.
The released singleton path, CUDA kernels, goldens and public ABI are unchanged.

## Executed results

Each width processes the same eight requests, with the same 644 teacher-forced
decode steps. Each of two independently monitored campaigns includes warm-up and
ten measured control/candidate/control repetitions per cohort. Controls execute
complete eager singleton forwards and heads. Candidate dense/controller/head
matrix operations are grouped; attention, recurrent state and experts remain
lane-local. Physical rows rotate and host iteration order alternates.

| Width | Aggregate decode steps/s, campaigns 1 / 2 | Gain against matched eager controls | Per-request steady p95 range | Max sampled additional VRAM |
|---|---:|---:|---:|---:|
| 2 | 273.01 / 273.34 | 16.95% / 16.90% | 7.01–7.34 ms | 17.73 GiB |
| 4 | 314.55 / 314.54 | 34.34% / 34.37% | 12.30–12.67 ms | 19.19 GiB |
| 8 | 346.00 / 346.27 | 48.09% / 48.12% | 22.89–22.95 ms | 22.12 GiB |

B=4 improves aggregate throughput approximately 15% over B=2. B=8 adds another
10%, at roughly 80% higher per-request p95 latency. These measurements favor B=4
as an interactive research target, without selecting a serving default.
The latency distributions pool twenty measured repetitions for each request.
First-token gaps, which include sequential peer prefill and handoff, are recorded
separately. Steady intervals are native token-ready intervals, not network or
admission latency. Sampled memory maxima are not guaranteed continuous peaks.

All campaigns passed the predeclared >10% median gain gate, bootstrap confidence
and timing-variation checks. Positive own-worker NVML samples and zero foreign
activity were required. Existing idle vLLM processes remained resident and were
not stopped. GPU 1, power limits, clocks and services were unchanged. Minimum
sampled free GPU memory was 23.30 / 21.84 / 18.91 GiB at widths 2 / 4 / 8.

## Correctness evidence

- The independent B=2 functional suite passed 16/16 scored profile/task outputs:
  arithmetic, strict JSON, compiled/tested C, exact copying, retrieval and bounded
  prose. Prose was also read for coherence. This is a small acceptance corpus.
- After generalizing the research client, its full B=2 task suite passed again;
  every saved answer was byte-identical to the earlier collection.
- Natural, unforced fixed-width isolation passed 68 / 46 / 35 trials at widths
  2 / 4 / 8. Each width additionally checked eight independent solo references
  and eight legacy singleton replays. Peer masking, solo recovery, row permutation
  and per-field allocation redzones passed.
- All measured teacher-forced argmax traces match across widths and row rotations
  for the eight requests. Natural solo outputs also match across widths within
  the 96-token scaling budget.

Width 4 and 8 retain separate experimental profile identities. Short natural
agreement and teacher-forced argmax agreement do not replace higher-precision
logit analysis or wider long-budget semantic qualification. No public batch ABI,
HTTP batching, CUDA cohort graphs, expert grouping or speculative batching is
introduced here.

## Reproduction

Use the pinned checkpoint, tokenizer, source/binary hashes, device identity,
monitoring receipts and per-request distributions in the companion
[machine-readable report](mma-scaling-2026-12-03.json). Full raw logs and token
traces remain under the external experiment directory recorded there.

```sh
make batch-width-check
# Repeat with N=2, N=4, and N=8; use a new output directory each time.
python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --queue-width "$N" --out "$NEW_OUTPUT"
python3 tools/run_batch2.py "$MODEL" --gpu "$GPU_UUID" --mode mma-profile \
  --shared-with-pids "$PID_A" "$PID_B" --queue-width "$N" --out "$NEW_ISOLATION_OUTPUT"
```

Resident-process admission is explicit. Without it, the existing idle-device
guard applies. Correctness shared admission does not authorize performance
claims; throughput requires the monitored runner. Model weights and raw answers
are outside the repository. No dependencies or container images were installed.
