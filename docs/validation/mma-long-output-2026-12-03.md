# Long-output fixed-cohort qualification — 3 December 2026

This experiment extends native state/task qualification to sustained natural
generation at widths two and four. It changes only research clients, their build
rules and validation tooling. The production singleton path, CUDA kernels,
public ABI and serving scheduler remain unchanged. B=4 remains a provisional
interactive target rather than a hard-coded scheduling policy.

## Executed results

| Width | Independent scored outputs | Exact profile-local trials | Solo baselines / final legacy replays | Native run duration |
|---|---:|---:|---:|---:|
| B=2 | 8/8 | 18/18 | 4 / 4 | 527.73 s |
| B=4 | 8/8 | 15/15 | 4 / 4 | 610.31 s |

These are four distinct task types, scored separately for the legacy and MMA
profiles at each width. All generations reached natural EOS. Legacy output
lengths were 2,145 / 5,235 / 3,088 / 3,733 tokens for JSON / copying / C /
extraction. MMA lengths were 3,411 / 5,247 / 2,720 / 3,733. The complete natural
MMA token sequences match exactly across B=2 and B=4 on this corpus, including
reasoning and framing. Occupancy changes, row permutations and late peer masking
also preserved each profile's complete expected sequence. Different legacy and
MMA reasoning lengths are allowed by their distinct numerical contracts.

The native profile trials emitted 94,770 / 125,008 lane-output tokens, including
padded first tokens. These totals exclude separate initial and final legacy
runs and are not performance denominators. Whole-run durations include loading,
prefill, solo baselines, repeated generation and cleanup; they are not decode
throughput. Per-request native timing distributions remain in the companion
[machine-readable receipt](mma-long-output-2026-12-03.json).

Both runs used GPU 0 on core-1 with the previously approved idle resident vLLM
processes. After cleanup, device memory returned to the resident baseline:
55,295 MiB on GPU 0 and 55,299 MiB on untouched GPU 1. No service, clock, power
limit, driver or model changes were made.

B=2 collection preceded two scorer tightenings: requiring long EOS baselines in
the replay validator and invoking all generated C helpers. Original sources and
binary were hash-verified before updating analysis tools; a separate final
assessment passed with the stricter scorer. Original collection and verification
receipts were preserved. B=4 collected and passed with the final scorer and
verified unchanged source/binary hashes.

Host `check`, install checks, reference-free checks, release checks, focused
long-output regressions, lint and source packaging passed. The first local fuzz
attempt could not link Apple's missing libFuzzer archive. With installed LLVM
18, sanitizer/fuzzer executables stalled at startup and were stopped; local
sanitizer/fuzz qualification is incomplete. Linux sanitizer/fuzz CI remains
required. No production source, CUDA kernel, golden or public ABI was changed.

## Frozen protocol

Four prompts are frozen before execution. They request an explicit 512-integer
JSON sequence, an exact copy of 256 unique records, 96 explicit C functions plus
an array maximum function, and ordered extraction of 256 marked records from
mixed input. Expected answers stay in Python; the native executable receives
only the prompts. No teacher forcing, EOS suppression or synthetic KV allocation
is used. The output cap is 8,192 tokens, with at least 2,048 tokens and natural
EOS required independently for every legacy and grouped output.

For each cohort, load the model once; retain separate singleton outputs and
capture each grouped lane alone in its fixed-width numerical profile. Replay
three collocated runs with row rotation and alternating host order, mask each
peer after its 1,024th output token, recover each lane alone, then replay each
legacy singleton. Exact token equality is required within a profile under all
these occupancy changes. Per-field device allocation redzones are checked by
the native client. Peer masking exercises the experimental executor, not an
unreleased public batched cancellation API.

The independent scorer verifies JSON types and every integer, every copied or
extracted record and its order, and all 96 generated C helper definitions. It
compiles the C in the existing offline restricted sandbox, invokes every helper,
and runs the existing negative/limit/input-immutability tests for array maximum.
There is no host-code execution fallback and no image pull. The compiler image,
checkpoint, tokenizer, binary, prompt and source identities are recorded.

An explicit GPU UUID, existing resident-PID snapshot, free-memory check and
exclusive experiment lock remain mandatory. GPU 0 on core-1 is the only target;
existing idle vLLM stays loaded and GPU 1 is untouched. These correctness-only
runs cannot qualify throughput or HTTP latency. Failure, truncation, incomplete
replay, short output, missing timeline or checksum drift fails qualification.
Original collection artifacts are retained rather than overwritten on retry.

## Reproduction

```sh
# N=2, then N=4, with a different new output directory for each run.
python3 tools/run_mma_long.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --width "$N" \
  --code-image "$EXISTING_RESTRICTED_COMPILER_IMAGE" --out "$NEW_OUTPUT"
```

This targets generated-output depth, state isolation and four bounded task
oracles. It does not establish full-logit accuracy, maximum context length,
broad coding-agent quality, serving cancellation behavior or HTTP throughput.
Explicit MoE grouping, cohort graphs, speculative batching and continuous
batching remain separate work.

## Next optimization boundary

Profile B=4 expert overlap and execution cost before introducing explicit expert
grouping. A grouped-expert candidate must preserve a fixed numerical policy
when only one lane selects an expert; another request's arrival must not choose
between legacy singleton arithmetic and MMA arithmetic. Re-run these long-output
checks for any new execution profile. Cohort graphs and speculative batching
remain subsequent independent changes.
