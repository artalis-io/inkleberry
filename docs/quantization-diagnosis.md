# Frozen first-projection quantization audit

This CPU-only diagnostic extends the [prepared-operand reference](projection-reference.md).
It checks quantizer choices against the original BF16 operands, rather than
repeating the GPU decoder or GEMM experiment. It does not change model loading,
kernels, precision defaults, goldens or the serving stack.

Use the immutable capture directory produced by the predecessor campaign:

```sh
python3 tools/quantization_diagnosis.py \
  --matrix /external/projection-reference/matrix \
  --output /external/new-quantization-audit.json
make precision-probe-check
```

The output must not already exist. Raw BF16 weights, packed codes and captured
inputs belong outside Git. The tool reads only the captured first projection
from `state-0` (NVFP4/FP8 KV) and `state-2` (BF16/FP8 KV), checks geometry and
operator identity, requires identical input bytes, and records input hashes.
Inputs changing during analysis cause failure. Synthetic tests need no checkpoint.

The independent scalar calculation checks:

- Global scale: binary32 `max(amax(BF16)/(448*6), 1e-12)`.
- Block scale: nearest finite nonnegative E4M3, even-code midpoint ties, applied
  to `min(bmax/(6*global_scale),448)` using binary32 intermediates.
- FP4 codes: nearest E2M1 magnitude, **midpoint ties away from zero**, matching
  the explicitly inspected threshold policy in `cuda/cuda_abi.cu`.
- Represented-weight error relative to source BF16, and the error's dot product
  with the actual first-token FP16 input, including per-Q/R/G/S summaries.

The FP4 tie rule is an explicit current policy; this audit does not claim it is
round-to-nearest-even or endorse it as optimal. Binary32 emulation uses Python
`struct`; a mismatch would be diagnostic evidence requiring inspection, not proof
that an alternative scalar implementation is the intended device algorithm.
Counts remain visible in the report rather than being hidden behind a pass badge.

Values exceeding a represented block's range count source magnitudes above
`6*decoded_block_scale*global_scale`. Rounding a block scale down can cause this
without a scale-packing defect. This is different from overflow or nonfinite
values. Nonzero-to-zero counts similarly measure quantization loss, not crashes.

Before attributing results to the original checkpoint, independently verify
that its four BF16 tensors concatenate byte-for-byte to the `state-2` source.
The [dated receipt](validation/rtx-quantization-diagnosis-2026-12-01.json)
records tensor names/order, shapes, original tensor hashes and the concatenation
hash. On a controller with the checkpoint available, this read-only snippet
reproduces that source check (no CUDA or model load):

```sh
python3 - "$CHECKPOINT" "$MATRIX/state-2/projection-1.source.bin" <<'PY'
import hashlib, json, struct, sys
from pathlib import Path
receipt = json.loads(Path('docs/validation/rtx-quantization-diagnosis-2026-12-01.json').read_text())
identity = receipt['original_checkpoint']
combined = hashlib.sha256()
with open(sys.argv[1], 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    if n > 16*1024*1024: raise ValueError('Oversized checkpoint header')
    header = json.loads(f.read(n))
    for name, shape, checksum in zip(identity['concatenation_order'], identity['shapes'], identity['tensor_sha256']):
        tensor = header[name]
        assert tensor['dtype'] == 'BF16' and tensor['shape'] == shape
        start, end = tensor['data_offsets']
        assert 0 <= start < end and end-start == shape[0]*shape[1]*2
        f.seek(8+n+start)
        data = f.read(end-start)
        assert len(data) == end-start and hashlib.sha256(data).hexdigest() == checksum
        combined.update(data)
assert combined.hexdigest() == identity['concat_sha256']
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() == combined.hexdigest()
print('Checkpoint/capture identity verified')
PY
```

Use ordinary Python without optimization flags so assertions remain enabled.
This bounded source check does not rehash unrelated checkpoint tensors. Whole-file
identity in the receipt is inherited from the earlier model-backed capture.

This audit covers one operator and one input vector. It cannot establish that all
quantizers, later layers, contexts or generated answers are correct. See
[release readiness](release-readiness.md) for the separate task-quality failures.
