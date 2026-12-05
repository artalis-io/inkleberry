# Serving lifecycle core

This component is separate from inference and evaluation. Consume public
`ifn_infer.h` and its optional `ifn_infer_batch.h` extension only; never include model/private engine/CUDA headers or link eval
code. Use the negotiated provider table. Keep HTTP, JSON, Keel and thread creation
outside this core. Initial implementation is POSIX C11 with a private pthread
handle-lifetime mutex; do not advertise Windows serving support.

Loop operations are serialized by the caller. One caller-owned worker drives
bind/step/unbind. Only cancellation enters the provider from the loop, guarded
against request close. Owned input envelopes transfer only after admission;
callbacks/spans never become borrowed output storage. All allocations use the
injected allocator and output is preallocated before dispatch.

Run `make serving-check`, then ASan/UBSan and TSan variants. Barrier-controlled
fake-provider tests are lifecycle evidence, not GPU, HTTP or model-quality
qualification. Never change inference code, numerical defaults or goldens here.
