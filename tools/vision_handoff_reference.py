#!/usr/bin/env python3
"""Pinned CPU decoder reference using frozen features; no native encoder execution.

Run only after native qualification has produced its successful receipt. Optional
Torch reference dependencies, never an inference/build dependency. Differences
are diagnostics: this tool cannot qualify a quantization-mismatched backend.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import json
import os
from pathlib import Path
import sys
from vision_reference import digest, ROOT

FEATURE_SHA = 'ca518530799c9cdcc64724296aa862b74748367779a81ff899fbbefdf34bf3ea'


def selected(position):
    return position == 0 or 2046 <= position <= 2051 or 2060 <= position <= 2068


def chunks(count):
    at = 0
    while at < count:
        remaining = count-at
        n = min(2048, (remaining-1) & ~7) if remaining > 32 else min(8, remaining)
        yield at, n
        at += n


def native_layout(native):
    version = native.get('format_version')
    if type(version) is not int or version not in (1, 2):
        raise ValueError('unsupported native receipt version')
    controls = version == 2
    if (native.get('native_checks_passed') is not True or
        native.get('golden_checks') != (4 if controls else 3) or
        native.get('spans') != [2047, 2061] or native.get('prompt_tokens') != 2065 or
        native.get('teacher_forced') != [40,12,309,17] or native.get('graphs') is not False or
        native.get('mtp') is not False or native.get('seed') != 42 or
        type(native.get('mode')) is not int or native['mode'] not in (0,2) or
        type(native.get('kv_format')) is not int or native['kv_format'] not in (0,1) or
        native.get('text_control', False) is not controls or
        native.get('first_layer_trace', False) is not controls):
        raise ValueError('incomplete or incompatible native receipt')
    cases = [(0,2047),(1,2061)] + ([(2,None)] if controls else [])
    stages = {'embedding':2304,'final_norm':2304}
    if controls:
        stages.update(attention_input=2304,key_projection=1024)
    return cases, stages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--transformers-source', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dtype', choices=['bf16','fp32'], default='bf16',
                   help='Explicit reference precision control; never changes native execution')
    a = p.parse_args()
    native = json.loads((a.native/'native.json').read_text())
    cases, stages = native_layout(native)
    if a.output.exists() or sys.byteorder != 'little':
        p.error('need new output directory and little-endian host')
    if digest(a.features) != FEATURE_SHA or a.features.stat().st_size != 4*2304*2:
        p.error('frozen feature identity mismatch')
    pin = json.loads((ROOT/'docs/design/vision-reference.json').read_text())
    source = a.transformers_source.resolve()/'src'
    for item in pin['reference_sources'].values():
        if digest(source/item['url'].split('/src/', 1)[1]) != item['sha256']:
            p.error('reference source mismatch')
    for name, item in pin['checkpoint_metadata'].items():
        if digest(a.checkpoint/name) != item['sha256']:
            p.error('checkpoint metadata mismatch')
    # Conservative headroom for dequantization/loading; never swap out workloads
    # or change host memory settings to force the optional reference to fit.
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    if available < 192*1024**3:
        p.error('CPU reference requires at least 192 GiB currently available RAM')
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(source))
    import torch
    import transformers
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
    if Path(transformers.__file__).resolve() != source/'transformers/__init__.py':
        p.error('wrong Transformers import')
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(format_version=1, completed=False, feature_sha256=FEATURE_SHA,
        reference_revision=pin['transformers_revision'], checkpoint_revision=pin['checkpoint_revision'],
        native_receipt_sha256=digest(a.native/'native.json'), collector_sha256=digest(Path(__file__)),
        torch=torch.__version__, transformers=transformers.__version__, device='cpu',
        decoder_dtype=a.dtype,
        native_format_version=native['format_version'], captures_per_case=len(stages)*16+4,
        attention='eager', representation='Original checkpoint expanded to '+a.dtype+' by pinned official conversion. '
        'NOT quantization-matched to native mixed expert/dense weights or FP8 KV.', rows=[])
    config = Inkling2LoopConfig.from_pretrained(a.checkpoint, local_files_only=True)
    report['ignored_quantizer_envelope'] = getattr(config, 'quantization_config', None)
    if hasattr(config, 'quantization_config'):
        delattr(config, 'quantization_config')
    (a.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    model, loading = Inkling2LoopForConditionalGeneration.from_pretrained(
        a.checkpoint, config=config, dtype=torch.bfloat16 if a.dtype=='bf16' else torch.float32, local_files_only=True,
        trust_remote_code=False, use_kernels=False, attn_implementation='eager',
        experts_implementation='eager', output_loading_info=True)
    (a.output/'loading.json').write_text(json.dumps(loading, default=str, indent=2)+'\n')
    if any(loading.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']):
        raise ValueError('incomplete pinned reference load')
    model.eval()
    feature_bytes = bytearray(a.features.read_bytes())
    features = torch.frombuffer(feature_bytes, dtype=torch.bfloat16).reshape(4, 2304).clone()
    current = dict(case=0, start=0, span=2047, injected=0)

    def capture(stage, output):
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[-1] != stages[stage]:
            raise ValueError('unexpected reference hidden-state shape')
        for row in range(output.shape[1]):
            position = current['start']+row
            if selected(position):
                values = output[0, row].detach().float().contiguous().numpy().astype('<f4')
                if not torch.isfinite(output[0, row]).all():
                    raise ValueError('nonfinite reference state')
                name = f"case-{current['case']}-p{position}-{stage}.f32"
                (a.output/name).write_bytes(values.tobytes())

    def embedding_hook(module, args, output):
        output = output.clone()
        for row in range(output.shape[1]):
            position = current['start']+row
            if current['span'] is not None and current['span'] <= position < current['span']+4:
                if position-current['span'] != current['injected']:
                    raise ValueError('duplicate or out-of-order reference image row')
                output[0, row] = features[position-current['span']]
                current['injected'] += 1
        capture('embedding', output)
        return output

    def norm_hook(module, args, output):
        capture('final_norm', output)

    language = model.model.language_model
    embedding_handle = language.embed_tokens.register_forward_hook(embedding_hook)
    norm_handle = language.norm.register_forward_hook(norm_hook)
    control_handles = []
    if len(cases) == 3:
        control_handles = [
            language.layers[0].input_layernorm.register_forward_hook(
                lambda module,args,out: capture('attention_input',out)),
            language.layers[0].self_attn.k_proj.linear.register_forward_hook(
                lambda module,args,out: capture('key_projection',out))]
    try:
        with torch.inference_mode():
            for case, span in cases:
                current.update(case=case, span=span, injected=0)
                ids = [40]*2065
                if span is not None:
                    ids[span:span+4] = [200054]*4
                cache = None
                for start, n in chunks(2065):
                    current['start'] = start
                    out = model(input_ids=torch.tensor([ids[start:start+n]], dtype=torch.long),
                                cache=cache, use_cache=True, logits_to_keep=1)
                    cache = out.cache
                if current['injected'] != (4 if span is not None else 0):
                    raise ValueError('reference feature coverage mismatch')
                for i, token in enumerate([40, 12, 309, 17]):
                    current['start'] = 2065+i
                    out = model(input_ids=torch.tensor([[token]], dtype=torch.long), cache=cache,
                                use_cache=True, logits_to_keep=1)
                    cache = out.cache
                    values = out.logits[0, -1].float()
                    if values.shape != (200058,) or not torch.isfinite(values).all():
                        raise ValueError('invalid reference logits')
                    (a.output/f'case-{case}-p{2065+i}-logits.f32').write_bytes(
                        values.contiguous().numpy().astype('<f4').tobytes())
    finally:
        embedding_handle.remove()
        norm_handle.remove()
        for handle in control_handles:
            handle.remove()
    report['completed'] = True
    report['qualification'] = 'DIAGNOSTIC ONLY; numerical differences require profile-aware review before V1'
    report['files'] = {f.name: digest(f) for f in sorted(a.output.glob('*.f32'))}
    (a.output/'reference.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report['qualification'])


if __name__ == '__main__':
    main()
