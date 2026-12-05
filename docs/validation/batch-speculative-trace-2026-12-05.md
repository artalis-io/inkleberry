# Temporal attention divergence: isolated numerical cause

The observed B2 speculative mismatch starts with **different floating-point
partitioning in temporal attention**, rather than different KV contents at the
first divergent operation. Two native diagnostic reproductions and an isolated
singleton replay establish this for the recorded case. Exact-token qualification
still fails; full speculative task correctness has not been established.

## Evidence

Both runs reproduced the complete grouped-AR references of 3,411 / 5,247 tokens
exactly against the frozen long-output corpus, then reproduced the same
speculative failure: copying task, output index 30, second temporal row.

| Observation | Result |
| --- | --- |
| First different output position | 2 (zero-based output index) |
| First different visit/operator | Visit 0, local attention output |
| Attention half values differing | 139 / 3,072 |
| Maximum absolute difference | 0.00006103515625 |
| RMS difference | 0.0000036128868 |
| First differing greedy token | Output 30: `154281` → `149914` |

All recorded earlier operations—including embeddings, normalized attention input,
Q/R projections, K projection and V projection—match at this first divergence.
The initial probe omitted V capture; the second added it and reproduced the same
first difference.

The second probe captures the **entire 2.5 MiB local K cache and 2.5 MiB V cache**
after the first two causal inputs. Both are byte-identical between the AR and
temporal runs. With those same projections and KV bytes, calling the existing
singleton attention implementation for the second row reproduces the AR
half-precision attention vector **exactly**, while differing from the temporal
vector. The probe changes only scratch outputs and temporarily restores its
owned position scalar; it neither changes model weights/history nor feeds replay
outputs into inference. The same token mismatch still occurs afterward.

## Mechanism and token decision

The existing local tensor-core attention implementation anchors its 64-token
tiles to `pos0` (`win_start` in `ifn_cuda_local_tail_attn_tc_kernel`). A temporal
cohort's second row and a singleton call for that row therefore have different
tile boundaries. Both apply causal/window masks, but their partial softmax sums,
half-precision intermediates and reductions are partitioned differently. The
isolated replay with identical cache contents attributes the first observed
output difference to this numerical execution distinction. No kernel changes
were needed to diagnose it.

After propagation through subsequent computation, the two highest logits flip:

| Token | Grouped AR logit | Temporal logit |
| --- | ---: | ---: |
| `154281` (` appear`) | 27.676931 | 27.661665 |
| `149914` (` are`) | 27.641642 | 27.673458 |

The AR top-token margin is 0.035290; temporal margin is 0.011793. The surrounding
reference reasoning says “The records appear to be synthetic/generated data”.
The changed decision occurs in reasoning text. It does not by itself establish
an incorrect final copied record, nor prove that the completed answer remains
correct: the exact-token gate aborts at this point. Maximum full-vocabulary logit
difference at that position is 0.544950; this is not a logit-equivalence pass.

This explains the recorded mismatch without establishing accuracy against a
higher-precision attention oracle or excluding bugs in later, unexecuted
cancellation/rejection paths. The qualified non-speculative batching results
remain separate and unchanged.

## Engineering decision still required

Keep the current exact-token gate and goldens. A small next experiment can invoke
existing attention kernels per temporal row while retaining grouped dense,
controller and expert execution, then rerun the long gate and measure its cost.
That would test AR-compatible attention without modifying CUDA mathematics.
Alternatively, a separately declared temporal numerical profile would require
independent complete task-quality qualification and stable dispatch semantics;
the present evidence does not authorize that waiver automatically.

Do not start graphs, widen the cohort, or claim production speculative readiness
from this diagnosis alone.

## Reproduction, checks and operations

```sh
python3 tools/run_batch_spec.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline /data/scratch/ifn-mma-long-width2-20261203-01 \
  --learned --long-output --trace --out "$NEW_TRACE"
# Native exit 1 is the expected reproduced qualification failure, not a pass.
python3 tools/analyze_spec_trace.py "$NEW_TRACE" --out "$NEW_ANALYSIS_JSON"
```

The trace is bounded to the copy lane's first 32 output positions and is never
used by throughput targets or linked into the provider. Logits are materialized
using the existing greedy head's diagnostic setting. Normal kernels, singleton
defaults, serving, public ABI and goldens are unchanged. Existing >=32 GiB
pre-load admission and serialized GPU lock remain enabled.

Native revisions: `6b34d9a` (first probe), `223f24a` (KV/replay probe).
CPU analyzer: `7013b14`. Remote and controller-side analysis of the replay probe
agree. [Machine-readable evidence](batch-speculative-trace-2026-12-05.json)
pins source/model/sidecar/binary and trace hashes.

Executed host checks: focused trace/receipt tests, host/install/installed-contract,
lint, reference-free and extracted release checks. Trace regressions reject
nonfinite data, truncated vectors, duplicate records, missing KV counterparts,
and demonstrate that a matching replay cannot hide changed KV bytes. Native
qualification remains failed; no performance run was made.

vLLM stop/start used hsctl, with explicit operator authorization. Jobs were
`hs-job-service-stop-4e7f2cd8` / `hs-job-service-start-73f6ee0e` and
`hs-job-service-stop-6b658464` / `hs-job-service-start-9e0ee00e`.
No direct systemd mutations, kills, clock/power changes, or gateway changes.
Restoration was verified at port 8086: HTTP 200, active/running, zero restarts.

Raw artifacts: `/data/scratch/ifn-spec-trace-20261205/trace-01` and `trace-02`
on core-1, mirrored at `/Users/mark/artalis.io/data/ifn-spec-trace-2026-12-05`.


## Per-row attention follow-up

The private [per-row variant](batch-speculative-row-attention-2026-12-05.md) now passes 62/62 long-output trials
with exact frozen outputs and measured short/long gains of 14.2% / 28.2%.
The original temporal-attention failure is retained as historical evidence.
Provider/HTTP integration, graphs and broader context/sampling qualification remain
separate gates; this is not production promotion.
