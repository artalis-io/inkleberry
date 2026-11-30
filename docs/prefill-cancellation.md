# Completed-prefill progress and cancellation proof

`IFN_INFER_CAP_PREFILL_PROGRESS` advertises that the existing
`prompt_tokens_processed` field reports a synchronized (or verified cache-restored)
prompt prefix while a request runs. It is zero before work, monotonic, full before
decode, and retained at its actual partial value after a cancelled prefill. Model
and backend capability discovery expose the bit. Record/table layouts and ABI
versions are unchanged. Older providers do not advertise this guarantee.

A private borrowed engine-control callback publishes counts at existing safe
points. Both batched prefill and small forward chunks already synchronize; no
additional GPU synchronization, kernel, sampling, graph or scheduling change is
introduced. The provider callback only updates request-owned atomic storage.
Legacy low-level callers omit it. HTTP and Keel do not receive a model-phase API.
Cached prefixes count as available prompt work, so a test claiming real prefill
must disable reuse and check the result's reuse count.

A running state or zero emitted tokens alone does not prove prefill cancellation.
`test/prefill_cancel.c` is an installed public-ABI client. With cache reuse disabled,
it waits for at least 2048 completed prompt tokens, requests cancellation, then
requires **final** progress to remain below the complete prompt length with zero
generated tokens. That final check rejects a race in which decode started before
cancellation took effect. It also requires accepted cancellation, a cancelled
terminal result and return within five seconds. Cancellation remains cooperative
between synchronized chunks, never CUDA kernel preemption.

One model/session stays loaded through three repetitions each of AR, fixed-draft
and adaptive decoding. After every interruption, a recovery probe must match the
same-profile clean baseline token-for-token. No profile is required to match
another profile's arithmetic. The independent Python grader recomputes partial
progress, matrix completeness, bounded return and exact recovery from raw history.

```sh
make -j8 CUDA_ARCH=120a install-infer-backend PREFIX="$PWD/.build/prefill-sdk"
make prefill-cancel PREFIX="$PWD/.build/prefill-sdk"
python3 tools/qualify_prefill.py \
  --executable .build/prefill-cancel \
  --provider .build/prefill-sdk/lib/libinkleberry_backend.so.1 \
  --model /external/inkling-2-mini --gpu '<approved idle GPU UUID>' \
  --library-path /usr/local/cuda/lib64 --source-revision "$(git rev-parse HEAD)" \
  --output /external/new-prefill-receipt
```

Source/model/binary hashes and before/after input identity checks use existing
qualification helpers. The existing idle-GPU guard and process supervisor own the
worker group; failures are not hidden by recreating a session. CPU barriers verify
public progress semantics; fake-backend engine tests check synchronized-chunk
success, cancellation and failed-chunk suppression. These are not GPU evidence.
Native results must be recorded separately before claiming physical qualification.

Executed Blackwell results are in the
[dated qualification](validation/prefill-cancellation-2026-11-30.md). The count is
historical work observed in that request, not a guarantee that cancelled KV state
remains reusable; cancellation invalidation and result status remain authoritative.
