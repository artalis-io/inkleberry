# Model tool adapters

This is model framing and JSON canonicalization, outside the serving lifecycle
core and inference provider. Consume public `ifn_tools.h` / `ifn_infer.h`, the
injected host codec and pinned yyjson only. No private engine/CUDA, HTTP, Keel,
socket, scheduler or provider-execution calls belong here. The composition root
selects this optional adapter through the generic v-table.

All request-owned memory uses the injected allocator and is included in admission
accounting. Only worker preparation encodes input; decode/framing belongs to the
serialized loop. Separate trusted control tokens from client bytes. Preserve BPE
merges across neighboring ordinary spans, but never across a control boundary.
The server returns calls; it never executes them or promises strict JSON Schema.

Do not alter kernels, numerical policy, provider ABI or ordinary text behavior.
Run protocol/template, malformed/truncated UTF-8/JSON, history/ID, allocation,
HTTP, installed-consumer and ASan/UBSan/TSan checks. Actual tool-call/result
qualification on an approved idle GPU is separate from CPU fixture evidence.
