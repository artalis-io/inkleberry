# SPDX-License-Identifier: Apache-2.0
"""Run reviewed Mistral Triton kernels on private traces under the GPU guard."""
import argparse
import ast
import hashlib
import os
from pathlib import Path

import numpy as np

from nano_connected import bf, mix, norm, pairwise_norm, reader
from nano_profile_delta import capture


def load(directory):
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), flush=True)
    env = dict(torch=torch, triton=triton, tl=tl, tldevice=libdevice, RouterBiasSpace=str,
               _INT64_MIN=tl.constexpr(-(2**63)), __name__='ifn_mistral_reference')
    for file, digest, names in [
        ('moe.py', '4a1eeb196129d38ae5d60f25ab56096e0ea967b0be123df62cde865e15f0c620',
         {'_sigmoid_bias_topk_kernel', 'sigmoid_bias_topk'}),
        ('wide_residual.py', '205ecdd61cec3f3367ffc29d70ae45471ff813d023942a2a001a738d3cf8faea',
         {'_rms_norm_store', '_fused_wide_read_rms_norm_kernel'}),
        ('mlp.py', 'fa90acbee467dc966ccf4ae367a70ad4b2ea9d43ef04d0fba81ef44ae6dbc1a7',
         {'_clamped_relu2_kernel'}),
    ]:
        path = directory/file
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError('unreviewed Mistral source')
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if len(tree.body) != len(names):
            raise ValueError('missing Mistral definitions')
        exec(compile(tree, str(path), 'exec'), env)
    return env


def replay_routes(folder, select):
    """Check capture serialization and one-row replay against prior mixed-worker selections."""
    import torch
    from nano_official_capture import pack_routes
    from nano_real import TURN_TOKENS

    detail = folder/'router.f32'
    routes = folder/'routes.i32'
    count, rest = divmod(detail.stat().st_size, 1034*4)
    if rest or count not in (5*28, len(TURN_TOKENS)*28) or routes.stat().st_size != count*10*4:
        raise ValueError('invalid route capture extent')
    rows = torch.from_numpy(np.fromfile(detail, '<f4').reshape(count, 1034))
    ids = torch.from_numpy(np.fromfile(routes, '<i4').reshape(count, 10))
    records = [(row[:512].reshape(1, 512), row[512:1024], expert.reshape(1, 10))
               for row, expert in zip(rows, ids, strict=True)]
    actual, replay = pack_routes(records, select, 'cuda')
    if actual != routes.read_bytes() or replay != detail.read_bytes():
        raise ValueError('router replay differs from saved selections or weights')
    print('router groups', count, 'exact IDs and weights', flush=True)


def packed_sum(mixed):
    # Reconstruct the observed SM120a PTX reduction, not a portable Triton
    # promise. Each thread loads eight adjacent BF16 values. Packed FP32
    # additions combine even and odd squares separately before the shuffles.
    if mixed.shape != (3072,):
        raise ValueError('unexpected residual width')
    lanes = np.pad(np.square(mixed, dtype=np.float32), (0, 1024)).reshape(16, 32, 4, 2)
    pairs = lanes[:, :, 0]+lanes[:, :, 1]+(lanes[:, :, 2]+lanes[:, :, 3])
    sums = pairs[:, :, 0]+pairs[:, :, 1]
    for width in (16, 8, 4, 2, 1):
        sums = sums[:, :width]+sums[:, width:]
    for width in (8, 4, 2, 1):
        sums = sums[:width]+sums[width:]
    return sums[0, 0]


def aggregate(individual, weights):
    # Reuse the same rounded W2 outputs for both interventions. This
    # models the ordered lane, not FlashInfer's fused atomic finalizer.
    rows = individual.reshape(10, 768)
    if weights.shape != (10,):
        raise ValueError('unexpected expert count')
    terms = np.multiply(rows, weights[:, None], dtype=np.float32)
    return bf(np.cumsum(terms, axis=0, dtype=np.float32)[-1])


def compare(read, ops, trace):
    import torch

    def gpu(x, dtype=torch.float32):
        return torch.tensor(x, device='cuda', dtype=dtype)

    def host(x):
        return x.float().cpu().numpy()

    blocks, digest = capture(trace)
    print(digest, flush=True)
    totals = {}

    def record(name, actual, expected, limit=0):
        if not np.isfinite(actual).all() or actual.shape != expected.shape:
            raise ValueError(name)
        diff = abs(actual.astype(np.float64)-expected)
        misses = np.flatnonzero(diff > limit)
        count, errors, peak = totals.get(name, (0, 0, 0))
        if len(misses) and not errors:
            print('first', name, pos, layer, misses[0], float(diff.max()), flush=True)
        totals[name] = count+diff.size, errors+len(misses), max(peak, float(diff.max()))

    for (pos, layer), x in blocks.items():
        if layer == 'final':
            continue

        def param(name, index=layer, dtype=torch.float32):
            return gpu(read(f'layers.{index}.'+name), dtype)

        if 'ids' in x:
            weights, ids = ops['sigmoid_bias_topk'](
                gpu(x['gate']).reshape(1, 512), param('router_biases'), 10, 3.16, 'score')
            record('ids', host(ids[0]), x['ids'])
            if not np.array_equal(host(ids[0]), x['ids']):
                raise ValueError('cannot compare weights across different ordered expert IDs')
            official = host(weights[0])
            record('weights', official, x['weights'], 2e-7)
            record('weight bits', official, x['weights'])
            baseline = aggregate(x['individual'], x['weights'])
            np.testing.assert_array_equal(baseline, x['sum'])
            record('official weight intervention', aggregate(x['individual'], official), baseline)
            # Keep the selected IDs fixed. Separate normalization order
            # from sigmoid and division precision on the same ten scores.
            selected = x['gate'][host(ids[0]).astype(np.int64)].astype(np.float64)
            exact = 1/(1+np.exp(-selected))
            reference = 3.16*exact/exact.sum()
            record('FP64 weight intervention', aggregate(x['individual'], reference), baseline)
            record('native vs FP64 weights', x['weights'], reference, 2e-7)
            record('official vs FP64 weights', official, reference, 2e-7)
            small = np.exp(-abs(selected)).astype(np.float32)
            scores = np.where(selected < 0, small, np.float32(1))/(1+small)
            for label, row in [('stable', scores), ('direct', host(torch.sigmoid(gpu(selected))))]:
                tree = np.pad(row, (0, 6))
                for width in (8, 4, 2, 1):
                    tree = tree[:width]+tree[width:]
                for method, total in [('serial', np.cumsum(row)[-1]), ('tree', tree[0])]:
                    candidate = np.float32(3.16)*(row/total)
                    record(label+' '+method, candidate, official, 2e-7)
                    if label == 'stable' and method == 'serial':
                        record('weight replay', candidate, x['weights'])
            if np.any(abs(official.astype(np.float64)-x['weights']) > 2e-7):
                print('weight boundary', pos, layer,
                      [(int(x['ids'][i]), float(x['weights'][i]), float(official[i]),
                        float(reference[i])) for i in np.flatnonzero(
                            abs(official.astype(np.float64)-x['weights']) > 2e-7)], flush=True)

        if layer == 0:
            previous = read('tok_embeddings.weight', (1, 42, 17, 42, 2047)[pos])
            previous = np.tile(previous, 3)
        streams = gpu(previous, torch.bfloat16)
        previous = x['streams']
        # Reconstruct each block from the captured incoming streams and
        # branch updates. Disable PDL and optional FP8 output packing.
        for branch in (('attention', 'ffn') if 'feed' in x else ('attention',)):
            feed = branch == 'ffn'
            index = layer + int(feed and 'ids' not in x)
            base = branch+'_connection.'
            update = gpu(x['shared' if feed else 'update'], torch.bfloat16)
            extra = gpu(x['up'], torch.bfloat16) if feed and 'up' in x else None
            out = torch.empty_like(update)
            new = torch.empty_like(streams)
            logit = param(base+'reader.read_logit', index)
            gain = param(branch+'_norm.weight', index, torch.bfloat16)
            # Read captured streams before any branch write. Compare
            # independently of the fused writer below.
            ops['_fused_wide_read_rms_norm_kernel'][(1,)](
                streams, logit, gain, out, streams, streams, logit, gain, out, streams, streams,
                update, update, logit, logit, new, 1, 9216, 3072, 3072, 3072, 0,
                1e-5, 1e-5, 0.1, NUM_STREAMS=3, HIDDEN_SIZE=3072, BLOCK_SIZE=4096,
                STORE_NORMED=True, QUANTIZE=False, READ2=False, STORE_NORMED2=False,
                QUANTIZE2=False, WRITE=False, EXTRA_UPDATE=False, launch_pdl=False,
                num_warps=16, enable_fp_fusion=False)
            actual = host(out)
            record('feed read' if feed else 'read', actual, x['feed' if feed else 'input'])
            if not feed:
                # Change only the order of the FP32 sum, keeping the
                # captured residuals, BF16 mix, sqrt and products fixed.
                mixed = mix(host(streams).reshape(3, 3072).astype(np.float64),
                            host(logit).astype(np.float64))
                weight = host(gain).astype(np.float64)
                serial = norm(mixed, weight)
                record('serial replay', serial, x['input'])
                pairwise = pairwise_norm(mixed, weight)
                precise = bf(mixed*weight/np.sqrt(np.mean(mixed**2)+1e-5))
                record('pairwise vs official', pairwise, actual)
                record('FP64 vs official', precise, actual)
                variance = packed_sum(mixed)/np.float32(mixed.size)+np.float32(1e-5)
                for mode, inv in [('sqrt then divide', np.float32(1)/np.sqrt(variance)),
                                  ('rsqrt', host(torch.rsqrt(gpu([variance])))[0])]:
                    candidate = bf((mixed*inv).astype(np.float32)*weight)
                    record('packed '+mode, candidate, actual)
                if pos == 0 and layer == 0:
                    squares = np.square(mixed, dtype=np.float32)
                    print('first sums serial, FP64', float(np.cumsum(squares)[-1]),
                          float(mixed @ mixed))
                    print('first read vs pairwise', np.count_nonzero(actual != pairwise))
                    print('first read vs FP64', np.count_nonzero(actual != precise))
                    print('first read vs native', [(int(i), float(actual[i]), float(x['input'][i]))
                                                    for i in np.flatnonzero(actual != x['input'])[:8]])
            ops['_fused_wide_read_rms_norm_kernel'][(1,)](
                streams, logit, gain, out, streams, streams, logit, gain, out, streams, streams,
                update, update if extra is None else extra, param(base+'writer.write_logit', index),
                param(base+'writer.discount.retention_logit', index), new,
                1, 9216, 3072, 3072, 3072, 0 if extra is None else 3072, 1e-5, 1e-5, 0.1,
                NUM_STREAMS=3, HIDDEN_SIZE=3072, BLOCK_SIZE=4096, STORE_NORMED=True,
                QUANTIZE=False, READ2=False, STORE_NORMED2=False, QUANTIZE2=False,
                WRITE=True, EXTRA_UPDATE=extra is not None, launch_pdl=False, num_warps=16,
                enable_fp_fusion=False)
            streams = new
        record('streams', host(streams), x['streams'])
        if pos == 0 and layer in (38, 52):
            i = 1254 if layer == 38 else 4932
            print('writer', layer, i, float(streams[i]), float(x['streams'][i]), flush=True)
    print(totals, flush=True)
    return any(row[1] for row in totals.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('traces', nargs='*', type=Path)
    parser.add_argument('--router-replay', type=Path, action='append', default=[],
                        help='prior mixed capture with observed router details')
    parser.add_argument('--curve', type=Path, help='new private FP32 activation table')
    args = parser.parse_args()
    if not args.traces and not args.curve and not args.router_replay:
        parser.error('specify a trace, --curve or --router-replay')
    gpu_id = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not gpu_id.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu_id:
        parser.error('launch through tools/run_cuda_smoke.py')
    import torch
    with torch.inference_mode():
        kernels = load(args.source)
        for folder in args.router_replay:
            replay_routes(folder, kernels['sigmoid_bias_topk'])
        domain = torch.arange(32640, dtype=torch.int32, device='cuda').short().view(torch.bfloat16)
        observed = torch.empty_like(domain)
        kernels['_clamped_relu2_kernel'][(32,)](domain, observed, 32640, 16., 1/16.,
                                                BLOCK_SIZE=1024, launch_pdl=False, num_warps=4)
        from nano_ordered import activate
        expected = activate(domain.float().cpu().numpy())
        errors = np.flatnonzero(observed.float().cpu().numpy() != expected)
        print('activation misses', len(errors), 'first codes', errors[:10], flush=True)
        if args.curve:
            with args.curve.open('xb') as f:
                observed.float().cpu().numpy().astype('<f4').tofile(f)
        weights = reader(args.checkpoint) if args.traces else None
        failed = [compare(weights, kernels, path) for path in args.traces]
        if len(errors) or any(failed):
            raise SystemExit('official operator differential failed')
