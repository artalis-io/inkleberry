# Context admission and HTTP qualification — 30 November 2026

## Result

Passed on one idle RTX PRO 6000 Blackwell Max-Q (`sm_120a`), CUDA 13.5.37,
driver 620.70.10. Native receipt source:
`67e3035829ad8f6b84cff5e967ec67d6795633f8`. Runtime binaries were built at
`e7f263f98ff3fecd0f7b08633e28305088c62f02`; subsequent changes touch only the
qualification runner and tests. Binary/model hashes and receipt checksums are in
the [machine-readable report](serving-context-2026-11-30.json).

The ordinary text AR adapter ran with zero temperature and disabled prefix reuse.
One loaded model, a 65,536-token session, three needle positions and five requests
per position/size: three collected and two streamed. Actual native usage matched
independent public tokenizer/chat counts on every request. All content was really
prefilled; no synthetic KV allocation substituted for inference.

| Target | Actual prompt tokens | Retrieval | Median first visible text |
| --- | --- | --- | --- |
| 512 | 517 | 15/15 | 71.2 ms |
| 2,048 | 2,041 | 15/15 | 190.9 ms |
| 8,192 | 8,191 | 15/15 | 780.1 ms |
| 16,384 | 16,387 | 15/15 | 1,606.2 ms |
| 32,768 | 32,761 | 15/15 | 3,449.7 ms |

Visible latency is client-measured over local HTTP, six streaming samples per
size across three positions. It describes this short exact-copy retrieval
workload, not sustained decode throughput or general long-context task quality.
Full per-position/mode distributions and synthetic prompts remain in the receipt.
No separate valid prefill/decode timing was exposed by this provider; the runner
records unavailable decode durations as null.

## Boundary, cancellation and lifetime evidence

A 20-token prompt with 65,516 output tokens reserved was admitted and completed
normally. Increasing the reservation by one returned JSON HTTP 400,
`context_length_exceeded`. Reservations of 65,536 and UINT64_MAX also returned
400, for collected and streaming requests: six rejections total. All six lifecycle
records confirm no native run and completed cleanup. No prompt or output budget
was silently reduced.

A large-context request was interrupted after worker activation; it retired as
cancelled, and an ordinary arithmetic probe subsequently returned the correct
answer. HTTP does not expose its exact native phase: this does not prove the
interrupt occurred inside prefill rather than request preparation or decode.

The complete receipt reconciles 85 unique final records: 78 completions, six
context rejections and one cancellation, all with cleanup complete. The server
exited zero. The selected GPU returned to 2 MiB usage; the other GPU stayed idle
at 26 MiB. No existing inference service was stopped or changed.

There were 207 resource samples, at nominal 0.5-second intervals. Maximum observed
device-wide VRAM was 17,184 MiB; process RSS was 578.18 MiB. These samples exclude
startup and can miss peaks. Session capacity was fixed throughout, so this is not
a comparison of KV allocation efficiency across context sizes.

## Executed validation

- Full host, installed static/shared and C/C++ consumer contracts passed.
- Provider budget tests cover exact-fit raw tokens and complete multibyte chat
  framing, one-token overflow, UINT64_MAX and recovery without mock GPU execution.
- 40 real-socket HTTP tests passed, including both output-budget spellings,
  streamed/collected rejection, tool-adapter input, metrics and recovery.
- Seven acceptance-oracle/supervisor tests passed. They reject wrong copies,
  incomplete streams, wrong usage, missing IDs and failed guard execution; output
  directories cannot be silently reused.
- LLVM 22 ASan/UBSan, modular/amalgamated fuzz smoke, Linux Clang 18 TSan and
  architecture/format audits passed. The final source's core/HTTP/log tests were
  rerun under TSan.
- Reference-free and deterministic extracted source/embedding/runtime release
  checks passed.

## Exact native command

From the isolated source export on core-1, with verified tokenizer/weights hashes
supplied through the existing environment interface:

```sh
python3 tools/qualify_context.py \
  --server .build/inkleberry-serve --provider libinkleberry_backend.so.1 \
  --counter .build/context-tokens \
  --model /data/models/safetensors/inkling-2-mini-c9d028302cd0 \
  --source-revision 67e3035829ad8f6b84cff5e967ec67d6795633f8 \
  --source-manifest ../source-qualified-manifest.json \
  --gpu GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05 \
  --output ../receipt-qualified
```

The controller retains raw receipts under
`/Users/mark/artalis.io/data/ifn-context-20261130`; core-1 retains them under
`/data/scratch/ifn-context-20261130`. No model weights or credentials are in Git.

## Earlier harness failures and remaining limits

Earlier attempts are preserved separately: an incorrect supplied source revision
was rejected before model loading; native JSON readiness was initially mistaken
for the CPU fixture's plain-text port; a later complete 75-request functional run
failed qualification because telemetry continued after normal server exit. The
runner now stops/joins telemetry before terminating its server. Only the final
fresh run is counted as passing qualification.

Defaults remain 8,192 tokens. Allocating 65,536 tokens does not qualify a
65,536-token prompt; demonstrated retrieval reaches 32,761 tokens. Long-context
tool/agent histories, concurrent long-context fairness, GB10, Ampere and larger
contexts remain unqualified. Kernels, sampling and numerical goldens are unchanged.
