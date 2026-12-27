# SPDX-License-Identifier: Apache-2.0
"""Offline, single-worker Mistral capture. Launch through tools/run_cuda_smoke.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = '16916ca8d880553d3fa46e40715654c1b6d2f2c3'
TOKENS = (1, 42, 17, 42, 2047)


def install(model):
    # This closure runs in the isolated worker after all warmup calls.
    import torch

    if hasattr(model, '_ifn_capture'):
        raise RuntimeError('capture already active')
    records = []
    forced = (42, 17, 42, 2047)

    def intercept(module, inputs, output):
        if len(records) >= 5 or tuple(output.shape) != (1, 262144):
            raise ValueError('unexpected logits batch')
        actual = output.detach().float().cpu()
        if not torch.isfinite(actual).all():
            raise ValueError('nonfinite logits')
        records.append(actual.numpy().astype('<f4').tobytes())
        if len(records) <= len(forced):
            choice = torch.full_like(output, -torch.inf)
            choice[0, forced[len(records)-1]] = 0
            return choice
        return output

    decoder = getattr(model, 'language_model', model)
    model._ifn_capture = records, decoder.logits_processor.register_forward_hook(intercept)
    return type(model).__name__


def collect(model):
    records, handle = model._ifn_capture
    handle.remove()
    del model._ifn_capture
    if len(records) != 5:
        raise ValueError('incomplete capture')
    return b''.join(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='new private directory')
    args = parser.parse_args()
    gpu = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not gpu.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
        parser.error('use the repository single-GPU idle guard')
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
    from mistral_inventory import inventory
    evidence = inventory(args.checkpoint, full=True)
    import torch
    import vllm
    repo = Path(vllm.__file__).resolve().parents[1]
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if rev != REVISION or subprocess.call(['git', 'diff', '--quiet', 'HEAD', '--', 'vllm'], cwd=repo):
        raise ValueError('expected unmodified pinned editable Mistral source')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() not in (
            (9, 0), (10, 0), (10, 3)):
        raise ValueError('unsupported official packed MoE device')
    args.output.mkdir(mode=0o700)
    options = dict(config_format='mistral', load_format='mistral', tokenizer_mode='mistral',
                   dtype='bfloat16', max_model_len=8192, max_num_seqs=1, tensor_parallel_size=1,
                   enable_prefix_caching=False, enforce_eager=True, seed=0, speculative_config=None)
    engine = vllm.LLM(model=str(args.checkpoint.resolve()), **options)
    names = engine.apply_model(install)
    if len(names) != 1:
        raise ValueError('expected one model')
    params = vllm.SamplingParams(temperature=0, max_tokens=5, ignore_eos=True, detokenize=False)
    response, = engine.generate([dict(prompt_token_ids=[TOKENS[0]])], params, use_tqdm=False)
    data, = engine.apply_model(collect)
    sampled = list(response.outputs[0].token_ids)
    if (list(response.prompt_token_ids) != [TOKENS[0]] or len(sampled) != 5 or
            sampled[:-1] != list(TOKENS[1:]) or len(data) != 5242880):
        raise ValueError('teacher forcing failed')
    import numpy as np
    if sampled[-1] != int(np.frombuffer(data, '<f4').reshape(5, -1)[-1].argmax()):
        raise ValueError('unexpected final greedy decision')
    driver = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).strip()
    meta = dict(driver=driver, checkpoint=evidence, vllm=rev, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=gpu, name=torch.cuda.get_device_name(), model=names[0], options=options,
                inputs=TOKENS, last=sampled[-1], sha256=hashlib.sha256(data).hexdigest())
    (args.output/'logits.f32').write_bytes(data)
    (args.output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
