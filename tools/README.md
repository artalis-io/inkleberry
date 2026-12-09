# Developer tools

These are build-time or explicitly invoked qualification controllers, not a Python
runtime required by the inference library or packaged server. The root Makefile
remains the normal entry point. This index groups responsibilities without
renaming stable commands or breaking dated reproduction instructions.

| Responsibility | Entry points |
| --- | --- |
| Generate / verify distributions and ABI | `amalgamate.py`, `generate_cuda_abi.py`, `version.py`, `verify_upstream.py`, `native_namespace.py` |
| Build, package and model identity | `release.py`, `cuda_profile.py`, `model_release.py`, `run_model_release.py`, `qualification_source.py` |
| Source, ownership and dependency guards | `check_audit_boundaries.py`, `check_serving_boundaries.py`, `check_serving_dependencies.py`, `check_hardening.py`, `check_device_code.py`, `lint.py` |
| Owned-process and approved-device safety | `process_tree.py`, `run_cuda_smoke.py` |
| Native semantics and persistent provider | `semantic_acceptance.py`, `run_worker_lifetime.py`, `check_worker_lifetime.py` |
| HTTP lifecycle, context and metrics | `qualify_http.py`, `qualify_context.py`, `qualify_prefill.py`, `qualify_mixed_http.py`, `qualify_heldout_http.py`, `qualify_prefix_http.py` |
| Tool protocol / real client | `qualify_tools.py`, `qualify_long_tools.py`, `qualify_pi.py`, `grade_long_pi.py`, `pi/` |
| Packaged operations | `qualify_service.py`; application composition stays in `apps/serve/`, deployment payload in `deploy/` |
| Performance | `benchmark_serving.py`, `benchmark_phases.py`, `precision_tradeoff.py` |
| Vision CPU reference | `vision_reference.py`, `vision_handoff_reference.py`, `compare_vision_handoff.py` (explicit optional Torch/Pillow dependencies; no runtime/build dependency), `make vision-input-check` for dependency-free frozen fixtures |
| Numerical diagnosis | `compare_numerics.py`, `first_divergence.py`, `compare_boundary_logits.py`, `compare_phase_reference.py`, `qualify_precision.py`, `qualify_head_replay.py`, `qualify_layers.py`, `projection_reference.py`, `selective_cases.py`, `qualify_selective_http.py`, `quantization_diagnosis.py`, `qualify_projection_intervention.py` |

A controller's CPU acceptance tests live in `test/`; native C clients also live
there and consume the interface appropriate to the experiment. Internal diagnostic
clients are not public ABI promises. Qualification and diagnostic Make recipes
live in `mk/qualification.mk`; production source membership stays in
`config/sources.mk`. Native GPU invocations require an explicitly approved device,
the existing guard and external model/evidence paths. Never redirect a qualifier
at an existing service unless its documented interface explicitly supports that.

Optional independent task assessment has its own ownership under repository-only
[`eval/`](https://github.com/artalis-io/inkleberry/blob/main/eval/README.md).
Do not duplicate its graders, corpus or sandbox in this directory. New helpers
should reuse existing source identity, process supervision, counters and receipt
validation rather than introduce another orchestration layer.

See the [project map](../docs/project-structure.md),
[documentation index](../docs/README.md) and
[release-readiness matrix](../docs/release-readiness.md).

### Herding Sparks count contract

`qualify_gateway.py` executes only the selected count/refusal/framing definitions
from an externally supplied, reviewed HS gateway source. Require its SHA256;
never point it at unreviewed downloaded code. It calls a separately started
anonymous loopback test backend and writes a new payload-free receipt, refusing
to overwrite previous evidence. It does not configure or launch the gateway.

```sh
python3 tools/qualify_gateway.py --gateway-source /external/hs-gateway.py \
  --gateway-sha256 "$REVIEWED_SHA256" --base-url http://127.0.0.1:18080 \
  --output /external/new-gateway-receipt.json
```

Run against the CPU fixture for protocol compatibility and the installed native
server for model qualification; the receipt's count match alone does not establish
generation parity or authorization compatibility. See the [integration design](../docs/design/client-gateway-integration.md).

`qualify_tokenizer.py` checks exact count versus real generation usage on an
explicitly started loopback backend. Its synthetic cases cover named/multi-role
Unicode text, literal marker text, tool declarations, disabled tools and matched
tool-result history. It also checks untruncated over-context counts, authenticated
access, and counts while an SSE generation is running against an undisturbed
deterministic baseline. It saves fresh receipts and never starts/stops a server.

```sh
python3 tools/qualify_tokenizer.py --base-url http://127.0.0.1:18080 \
  --key-file /private/qualification-key --source-revision "$RUNTIME_REVISION" \
  --output /external/new-native-count-parity.json
```

The operator supplies the runtime revision; join this receipt to the binary/model
artifact hashes and server launch manifest. CPU grader tests are separate from
real native qualification. Use packaged serving with `INKLEBERRY_SERVE_TOOLS=1`
for the tool cases; positional mode does not consume that service setting.
