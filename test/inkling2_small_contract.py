# SPDX-License-Identifier: Apache-2.0
"""SM120a Small qualification. Run under the CUDA smoke guard with pinned fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from inkling2_small_fp64 import attention, errors, expert, expert_reference
from inkling2_small_nvfp4 import E4M3, FP4, PROVENANCE, activate, inputs, projection
from inkling2_small_text import (EXPERTS, HIDDEN, PADDED_VOCAB, PIN, Shards, TOP_K,
                                 VOCAB, checkpoint_identity)

PROFILE = "small-bf16-nvfp4x4-review-v1"


# Freeze the numerical inputs independently of timing and machine metadata.
ROUTED = {
    0: '9de5a4f3dda72e5e841ed260e1564c949ad79fdfa9b4f0f2210390ef5afa0ba4',
    19: 'f993378eb391be0a58a704177b23e5edb1f98aa14b937748dc29be20e0a16e95',
    39: '95a216eb09e585cb7ee77f54c4527df48d228cd1349c4c44517152b33f63cddb',
}
RESIDUALS = {
    0: '2833a813827f5ab6d6b64d8ef94ca5c3b09238e7619ba623b32df22bb9680651',
    19: 'a0aed815b4cca90b9f63fbec396f15c7a3c0914485356df2894b9d9bd75d546a',
    39: '1b96ecb1f182df63293a094c3d3edee981e3a2b046e0a6e4502baae20e16b123',
}
PROMPTS = (
    '8e84ace043b0d0d6acaace09f60e8994dbabcc4f0382abd655a46b982b2b2de3',
    '71a21a607d1c0f65195066233276d4a8e9b29fb5ebcd8cd7153a6e272f92decc',
)


def gamma(n):
    return n / (2**24 - n)


def stats(x):
    return np.percentile(x, [50, 95, 99, 100]).tolist()


def budget(actual, target, limit):
    error = abs(actual.astype(float) - target)
    if not np.isfinite(error).all() or not np.isfinite(limit).all():
        raise ValueError("Nonfinite review data")
    return dict(outside=int(np.sum(error > limit)), fraction=stats(error / limit))


def bf16(x):
    # Round in real-value space, independently of the bit-cast CUDA converter.
    step = np.exp2(np.maximum(np.frexp(x)[1] - 8, -133))
    return np.rint(x / step) * step


def inspect_attention(case):
    ref, scalar, grouped, evidence = case
    n = np.arange(1, len(ref)+1)[:, None]
    magnitude = n / (2*(n+1)*np.sqrt(1+5e-6))
    base = gamma(n + 32) * magnitude
    bound = base + (abs(ref) + base) / 256 + 2.**-134
    wide = slice(36, None)
    a, y = ref[wide], grouped[wide]
    lower, upper = bf16(a-base[wide]), bf16(a+base[wide])
    trunc = np.trunc(np.frexp(a)[0]*256) * np.exp2(np.frexp(a)[1]-8)
    return dict(evidence=evidence, exact_analytic=int(np.sum(y == bf16(a))),
                ambiguous=int(np.sum(lower != upper)),
                scalar=budget(scalar, ref, base), wide=budget(y, a, bound[wide]),
                errors=errors(y, a), truncation_mismatches=int(np.sum(trunc != bf16(a))))


def codes(x, levels):
    mid = (levels[1:] + levels[:-1]) / 2
    low = np.searchsorted(mid, x)
    return (low + ((low % 2 == 1) & (x == mid[low.clip(max=len(mid)-1)])
                   & (low < len(mid)))).astype(np.uint8)


def pack(x):
    residual = x.reshape(-1, 16).copy()
    packed, scales, planes = [], [], []
    for gain in (16, 128, 1024, 8192):
        peak = abs(residual).max(axis=1, keepdims=True)
        s = codes(peak * np.float32(gain/6), E4M3)
        scale = E4M3[s].astype('f')
        inv = np.divide(gain, scale, out=np.zeros_like(scale), where=scale != 0)
        v = residual * inv
        q = codes(abs(v), FP4) | (np.signbit(v).astype('B') << 3)
        packed.append(q[:, ::2] | (q[:, 1::2] << 4))
        scales.append(s)
        # Exact dyadic products. Round only the next residual to float32.
        component = np.r_[FP4, -FP4][q] * scale / gain
        residual -= component
        planes.append(component.reshape(x.shape))
    return (np.stack(packed).ravel(), np.stack(scales).reshape(4*len(x), -1),
            np.stack(planes))


def tile(s):
    return s.reshape(-1, 4, 32, s.shape[1]//4, 4).transpose(0, 3, 2, 1, 4).ravel()


def capture(probe, data, x):
    n, k = x.shape
    if n % 32 or not np.isfinite(x).all() or abs(x).max() > 168:
        raise ValueError("Expected complete tiles of finite in-range activations")
    cmd = [probe, str(n), str(k), '4', '--fixed-128' if n <= 128 else '--fixed-1024', '--capture']
    raw = subprocess.check_output(cmd, input=data + x.astype('<f4').tobytes())
    offset = 0

    def read(dtype, *shape):
        nonlocal offset
        a = np.frombuffer(raw, dtype, int(np.prod(shape)), offset).reshape(shape)
        offset += a.nbytes
        return a

    result = (read('B', 2*n*k), read('B', n*k//4), read('B', HIDDEN*k//16),
              read('<f4', 4, n, HIDDEN), read('<f4', n, HIDDEN))
    if offset != len(raw):
        raise ValueError("Unexpected capture length")
    return result


def compare(probe, data, weights, x):
    q, s, ws, raw, merged = capture(probe, data, x)
    expected, scales, parts = pack(x)
    n, k = x.shape
    sw = np.frombuffer(data, 'B', offset=HIDDEN*k//2).reshape(HIDDEN, -1)
    target = x.astype(float) @ weights.T
    ideal = parts @ weights.T
    mag = abs(parts) @ abs(weights).T
    # FP32 engineering budget for 16-term blocks and a serial block reduction.
    # Include the FP64 reference roundoff separately.
    bound = (gamma(16+k//16) + k*2.**-52) * mag + 2.**-126
    terms = raw / np.array([1, 8, 64, 512], dtype='f')[:, None, None]
    summed = terms[0] + terms[1] + terms[2] + terms[3]
    reconstructed = parts.sum(axis=0)
    loss = abs(x - reconstructed) @ abs(weights).T
    dot = bound.sum(axis=0)
    limit = (loss + dot + gamma(3)*(abs(ideal).sum(axis=0) + dot)
             + k*2.**-52 * (abs(x.astype(float)) @ abs(weights).T))

    def diff(a, b):
        return int(np.count_nonzero(a != b))

    result = dict(rows=n, k=k, bytes=int(len(q)), packing=diff(q, expected),
                scales=diff(s, tile(scales)), weight_scales=diff(ws, tile(sw)),
                merge=diff(merged, summed), plane_max=float(abs(terms-ideal).max()),
                planes=budget(terms, ideal, bound),
                total=budget(merged, target, limit), errors=errors(merged, target),
                zeroed=int(np.sum((x != 0) & (reconstructed == 0))),
                nonzero=int(np.count_nonzero(x)), residual=stats(abs(x-reconstructed)),
                negative=dict(swapped=diff((q >> 4) | (q << 4), expected),
                              wrong_scale=diff(s ^ 1, tile(scales)),
                              wrong_gain=budget(terms*2, ideal, bound)['outside'],
                              dropped=diff(summed, terms[0]+terms[1]+terms[2]),
                              reversed=diff(summed, terms[3]+terms[2]+terms[1]+terms[0])))
    return result, target, merged.astype(float)


def stress(probe):
    # Every E4M3 midpoint at all four gains, with its adjacent FP32 values.
    boundaries = np.concatenate([(E4M3[1:]+E4M3[:-1])*3/g for g in (8192, 1024, 128, 16)]).astype('f')
    peaks = np.stack([np.nextafter(boundaries, np.float32(0)), boundaries,
                      np.nextafter(boundaries, np.float32(np.inf))], axis=1).ravel()
    x = np.zeros((32, HIDDEN//2), 'f')
    blocks = x[:16].reshape(-1, 16)
    blocks[:len(peaks)] = peaks[:, None] * np.linspace(-1, 1, 16)
    x[16:19] = peaks[:3, None]
    x[19] = np.nextafter(np.float32(0), np.float32(1))
    x[20:24] = np.array([1e-8, 1e-7, 1e-6, 1e-5], 'f')[:, None]
    x[24:] = np.arange(1, 9)[:, None] * np.tile([1., -1., 1e-6, -1e-6], HIDDEN//8)
    # Retain a small unmatched term between large opposing sums.
    x[31, :1024] = 128
    x[31, 1024:-1024] = np.float32(1e-5)
    x[31, -1024:] = -128
    weights = np.ones((HIDDEN, x.shape[1]))
    data = b'\x22'*(weights.size//2) + b'\x38'*(weights.size//16)
    result, target, actual = compare(probe, data, weights, x)
    reconstructed = pack(x)[2].sum(axis=0)
    result.update(cancellation=[float(target[31, 0]), float(actual[31, 0])],
                  boundary_count=len(peaks), tiny=list(zip(x[16:24, 0].tolist(),
                                                          reconstructed[16:24, 0].tolist())))
    return result

def downstream(shards, args, cases, projections):
    """Fixed additive perturbations in a common residual basis. No generation."""
    def tensor(key, shape, dtype="BF16"):
        path, offset, _ = shards.extent(key, dtype, shape)
        return np.memmap(path, mode='r', dtype='<f4' if dtype == 'F32' else '<u2',
                         offset=offset, shape=shape)

    def decode(x):
        return (x.astype(np.uint32) << 16).view(np.float32).astype(float)

    vectors, names, sources = [], [], {}

    def add(name, v):
        if v.shape != (HIDDEN,) or not np.isfinite(v).all():
            raise ValueError("Invalid residual vector")
        names.append(name)
        vectors.append(v)

    for layer in (0, 19, 39):
        path = args.residuals / f'one_token_prompt.prefill.layer-{layer:02d}.f32'
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if sources[path.name] != RESIDUALS[layer]:
            raise ValueError("Unexpected captured residual")
        add(f'layer{layer}', np.fromfile(path, '<f4').astype(float))
    embedding = tensor("embed.weight", (PADDED_VOCAB, HIDDEN))
    for path, digest in zip(args.family, PROMPTS, strict=True):
        report = json.loads(path.read_text())
        if any(report.get(k) != v for k, v in PROVENANCE.items()):
            raise ValueError("Unpinned input")
        if hashlib.sha256(json.dumps(report['prompts']).encode()).hexdigest() != digest:
            raise ValueError("Expected reviewed code and held-out prompt sets, in order")
        name = path.parents[1].name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for i, prompt in enumerate(report['prompts']):
            ids = np.asarray(prompt[::64])
            if ids.min() < 0 or ids.max() >= VOCAB:
                raise ValueError("Invalid input ID")
            v = decode(embedding[ids]).mean(axis=0)
            add(f'{name}/{i}', v / np.sqrt(np.mean(v*v)))
    count = len(vectors)
    add('first', np.eye(1, HIDDEN)[0])
    add('even', (np.arange(HIDDEN) % 2 == 0).astype(float))
    add('odd', (np.arange(HIDDEN) % 2 == 1).astype(float))
    for layer, (target, observed) in projections.items():
        add(f'w2-{layer}-target', target)
        add(f'w2-{layer}-observed', observed)
    basis = np.stack(vectors, axis=1)
    gram = basis.T @ basis / HIDDEN

    def project(key, rows, gain):
        weights = tensor(key, (rows, HIDDEN))
        scaled = basis * decode(tensor(gain, (HIDDEN,)))[:, None]
        out = np.empty((rows, len(vectors)))
        for i in range(0, rows, 1024):
            out[i:i+1024] = decode(weights[i:i+1024]) @ scaled
        return out

    pairs, labels = [], []
    for i in range(count):
        for factor in (.125, 1., 8.):
            for name, (ref, _, observed, _) in cases.items():
                sample = set(np.linspace(0, len(ref)-1, 8, dtype=int))
                sample.add(int(abs(observed-ref).max(axis=1).argmax()))
                for row in sorted(sample):
                    pair = np.zeros((2, len(vectors)))
                    pair[:, i] = factor
                    start = count if name == 'attention' else count+1
                    pair[:, start:start+ref.shape[1]] = [ref[row], observed[row]]
                    pairs.append(pair)
                    labels.append([names[i], factor, name, int(row)])
            for j, layer in enumerate(projections):
                pair = np.zeros((2, len(vectors)))
                pair[:, i] = factor
                pair[:, count+3+2*j:count+5+2*j] = np.eye(2)
                pairs.append(pair)
                labels.append([names[i], factor, 'w2', layer])

    def normalize(x):
        return x / np.sqrt(((x @ gram)*x).sum(axis=-1, keepdims=True) + 1e-6)

    def analyze(weights, bias=None):
        k = TOP_K if bias is not None else 1

        def ranks(raw):
            return raw if bias is None else 1/(1+np.exp(-raw)) + bias

        def chosen(row):
            return tuple(sorted(np.argpartition(-row, k)[:k]))

        diffs, gaps, flips, orders = [], [], [], 0
        for start in range(0, len(pairs), 16):
            raw = normalize(np.array(pairs[start:start+16])) @ weights.T
            for j, (a, b) in enumerate(raw):
                diffs.append(float(abs(a-b).max()))
                r, s = ranks(a), ranks(b)
                top = np.partition(-r, [k-1, k])
                gaps.append(float(top[k]-top[k-1]))
                if chosen(r) != chosen(s):
                    flips.append(start+j)
                if k > 1:
                    orders += int(not np.array_equal(np.argsort(-r, kind='stable')[:k],
                                                     np.argsort(-s, kind='stable')[:k]))
        # Bisect transitions along lines between real inputs. No bias edits.
        # Maintain the same perturbation on both ends of each line.
        ties = []
        delta = pairs[int(np.argmax(diffs))][1] - pairs[int(np.argmax(diffs))][0]
        for i in range(count-1):
            ends = np.eye(len(vectors))[i:i+2]
            projected = weights[:, i:i+2]
            def at(t):
                x = (1-t)*ends[0] + t*ends[1]
                return ranks(projected @ normalize(x)[i:i+2])
            initial = chosen(at(0))
            if initial == chosen(at(1)):
                continue
            lo, hi = 0., 1.
            for _ in range(36):
                mid = (lo+hi)/2
                if chosen(at(mid)) == initial:
                    lo = mid
                else:
                    hi = mid
            for t in (lo, hi):
                a = at(t)
                b = ranks(weights @ normalize((1-t)*ends[0]+t*ends[1]+delta))
                top = np.partition(-a, [k-1, k])
                ties.append([i, t, float(top[k]-top[k-1]), chosen(a) != chosen(b)])
        return dict(count=len(pairs), delta=stats(diffs), worst=labels[int(np.argmax(diffs))],
                    closest=[min(gaps), labels[int(np.argmin(gaps))]], changes=len(flips),
                    examples=[labels[i] for i in flips[:5]], order_changes=orders if k>1 else None,
                    tie_delta=labels[int(np.argmax(diffs))], constructed=ties)

    result = dict(sources=sources, labels=names)
    result['logits'] = analyze(project('unembed.weight', PADDED_VOCAB, 'norm.weight')[:VOCAB])
    for layer in (1, 20, 40):
        key = f'layers.{layer}.mlp'
        result[str(layer)] = analyze(project(key+'.gate.weight', EXPERTS, key+'_norm.weight'),
                                     tensor(key+'.gate.bias', (EXPERTS,), 'F32'))
    return result


def qualify(report):
    """Enforce both contracts. Check all groups so failures remain diagnosable."""
    failures = []

    def require(ok, label):
        if not ok:
            failures.append(label)

    def within(result, label):
        require(result['outside'] == 0 and result['fraction'][-1] <= 1, label)

    a = report['attention']
    evidence = a['evidence']
    require(evidence['first_36_equal'], 'attention narrow equality')
    require(a['exact_analytic'] == evidence['bf16_matches'] == evidence['wide_count'] == 65,
            'attention BF16 fidelity')
    require(a['truncation_mismatches'] > 0, 'truncation control')
    within(a['scalar'], 'attention scalar')
    within(a['wide'], 'attention FP64')
    for key in ('fidelity', 'total'):
        within(report['expert'][key], 'synthetic expert ' + key)

    stress_case = report['stress']
    threshold = 6 * 2.**-10 / 8192
    require(stress_case['boundary_count'] == 1512, 'scale grid')
    require([v for _, v in stress_case['tiny']] ==
            [0., 0., threshold, 0., 0., 0., 2.**-20, 42 * 2.**-22], 'underflow boundary')
    require(all(v > 0 for v in stress_case['cancellation']), 'cancellation residual')
    probes = {'stress': stress_case}
    for layer in ('0', '19', '39'):
        for bank in ('up', 'down'):
            probes[layer + '/' + bank] = report[layer][bank]
    for name, result in probes.items():
        for key in ('packing', 'scales', 'weight_scales', 'merge'):
            require(result[key] == 0, name + ' ' + key)
        for key in ('planes', 'total'):
            within(result[key], name + ' ' + key)
    for fault in ('swapped', 'wrong_scale', 'wrong_gain', 'dropped', 'reversed'):
        require(any(p['negative'][fault] > 0 for p in probes.values()), fault + ' control')

    for key in ('logits', '1', '20', '40'):
        d = report['downstream'][key]
        require(d['count'] == 1071 and d['changes'] == 0 and d['order_changes'] in (None, 0),
                key + ' ordinary decisions')
        ties = d['constructed']
        require(len(ties) == 32 and all(ties[i][0] == ties[i+1][0] == i//2 and
                ties[i][3] != ties[i+1][3] for i in range(0, 32, 2)), key + ' decision boundary')
    return failures


def main():
    if not __debug__:
        raise RuntimeError("Qualification requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('library', 'model', 'receipt', 'probe', 'capture', 'residuals'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--family', type=Path, action='append', required=True)
    args = parser.parse_args()
    identity = checkpoint_identity(args.model)
    receipt = json.loads(args.receipt.read_text())
    if receipt['files'] != identity or receipt['sha256'] != PIN['sha256']:
        raise ValueError("Unverified checkpoint")
    report = dict(profile=PROFILE, revision=PIN['revision'],
                  library=hashlib.sha256(args.library.read_bytes()).hexdigest())
    cases = dict(attention=attention(args.library), expert=expert(args.library))
    report['attention'] = inspect_attention(cases['attention'])
    ref, _, grouped, evidence = cases['expert']
    model = expert_reference(True)
    allowance = abs(model)*gamma(32+16+144) + 2.**-126
    report['expert'] = dict(evidence=evidence, errors=errors(grouped, ref),
                            fidelity=budget(grouped, model, allowance),
                            total=budget(grouped, ref, abs(model-ref)+allowance))
    probe = args.probe.resolve()
    report['stress'] = stress(probe)
    projections = {}
    for layer, n in [(0, 32), (19, 64), (39, 160)]:
        e, x = inputs(args.capture, layer, n)
        if hashlib.sha256(x.tobytes()).hexdigest() != ROUTED[layer]:
            raise ValueError(f"Unverified expert input at layer {layer}")
        data, w, scale = projection(args.model, layer, e, 'w13')
        up, target, _ = compare(probe, data, w, x)
        data, w, outer = projection(args.model, layer, e, 'w2')
        down, correct, actual = compare(probe, data, w, activate(target, scale).astype('f'))
        row = int(abs(correct-actual).max(axis=1).argmax())
        projections[layer] = (correct[row]*outer, actual[row]*outer)
        report[str(layer)] = dict(expert=e, row=row, outer=outer, up_outer=scale, up=up, down=down)
    report["downstream"] = downstream(Shards(args.model), args, cases, projections)
    if checkpoint_identity(args.model) != identity:
        raise RuntimeError("Checkpoint changed during probe")
    report['failures'] = qualify(report)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report['failures']:
        raise SystemExit(PROFILE + ' failed: ' + ', '.join(report['failures']))


if __name__ == '__main__':
    main()
