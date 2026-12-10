#!/usr/bin/env python3
"""Qualify the explicit FP32 vision profile; never replaces the BF16 verdict."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse
import hashlib
import json
import statistics
from pathlib import Path
from compare_vision_encoder import metadata
from vision_block_reference import load_reference
from vision_patch_reference import pinned_inventory
from vision_composed import gamma
ROOT = Path(__file__).resolve().parents[1]


def fp32_metadata(n, r, policy, policy_sha256):
    metadata(n, r, policy)
    if policy.get('dtype') != 'float32' or policy.get('profile') != 'inkling2-vision-fp32-v1' or r.get('policy_sha256') != policy_sha256 or r.get('environment', {}).get('vision_dtype') != 'float32':
        raise ValueError('unpinned FP32 reference profile')


def fp32_reference_pin(data, policy_sha256, pin):
    if pin.get('format_version') != 1 or pin.get('profile') != 'inkling2-vision-fp32-v1' or pin.get('policy_sha256') != policy_sha256 or pin.get('reference_receipt_sha256') != hashlib.sha256(data).hexdigest():
        raise ValueError('FP32 reference receipt differs from the checked-in pin')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['transformers-source', 'checkpoint', 'v0', 'native', 'reference', 'output']:
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): p.error('preserve existing qualification')
    policy_path = ROOT / 'test/fixtures/vision-encoder-fp32-policy.json'
    policy = json.loads(policy_path.read_text())
    n = json.loads((a.native / 'native.json').read_text())
    reference_data=(a.reference / 'reference.json').read_bytes()
    reference_pin=json.loads((ROOT/'test/fixtures/vision-encoder-fp32-reference.json').read_text())
    fp32_reference_pin(reference_data,hashlib.sha256(policy_path.read_bytes()).hexdigest(),reference_pin)
    r = json.loads(reference_data)
    fp32_metadata(n, r, policy, hashlib.sha256(policy_path.read_bytes()).hexdigest())
    if n['weight_sha256'] != {k: v['sha256'] for k, v in pinned_inventory(a.v0 / 'vision-tensors.json').items()}:
        raise ValueError('wrong original checkpoint weights')
    torch, np, model, _, _, _, environment, _, _ = load_reference(a.transformers_source, a.checkpoint, a.v0, full=True)
    report = dict(format_version=1, profile=policy['profile'], policy=policy, environment=environment,
                  scope='complete private FP32 encoder; no decoder/provider/HTTP qualification',
                  reference_receipt_sha256=hashlib.sha256((a.reference / 'reference.json').read_bytes()).hexdigest(),
                  native_receipt_sha256=hashlib.sha256((a.native / 'native.json').read_bytes()).hexdigest(),
                  passed=False, results=[], failures=[])
    expected = set()
    def fail(ok, label):
        if not ok: report['failures'].append(label)
    def raw(folder, name, size, digest):
        data = (folder / name).read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('wrong capture identity/shape: ' + name)
        array = np.frombuffer(data, dtype='<f4').copy()
        if not np.isfinite(array).all(): raise ValueError('nonfinite FP32 capture')
        return data, torch.from_numpy(array)
    def metrics(x, y, width):
        x = x.double().reshape(-1, width); y = y.double().reshape(-1, width); d = x - y
        xx = torch.sum(x*x, dim=1); yy = torch.sum(y*y, dim=1)
        return dict(relative_rmse=float(torch.sqrt(torch.sum(d*d)/torch.clamp(yy.sum(), min=1e-30))),
                    worst_row_relative_rmse=float(torch.sqrt(torch.sum(d*d,dim=1)/torch.clamp(yy,min=1e-30)).max()),
                    minimum_row_cosine=float((torch.sum(x*y,dim=1)/torch.sqrt(torch.clamp(xx*yy,min=1e-60))).min()),
                    maximum_absolute_error=float(d.abs().max()))
    with torch.inference_mode():
        for case, entry in enumerate(n['cases']):
            tokens, positions = entry['tokens'], entry['positions']; stages=[]; captures={}
            name=f'case-{case:02}.pixels'
            if hashlib.sha256((a.reference/name).read_bytes()).hexdigest()!=entry['input_sha256'] or entry['input_sha256']!=r['files'].get(name):
                raise ValueError('different input image')
            for boundary in range(28):
                name=f'case-{case:02}-stage-{boundary:02}.f32'; expected.add(name)
                width=1024 if boundary<=23 else (2304 if boundary==27 else 4096)
                count=positions if boundary<=23 else tokens; size=count*width*4
                binary,x=raw(a.native,name,size,entry['captures'][boundary])
                _,y=raw(a.reference,name,size,r['files'].get(name))
                m=metrics(x,y,width);stages.append(m)
                fail(m['relative_rmse']<=policy['paired_layer_relative_rmse_max'],f'case {case} boundary {boundary} aggregate')
                if boundary>=23: captures[boundary]=(binary,x.reshape(-1,width))
            fail(captures[24][0]==captures[23][0][4096:],f'case {case} merger class exclusion')
            fail(entry['feature_sha256']==entry['captures'][27],f'case {case} final feature identity')
            final=stages[27]
            fail(final['worst_row_relative_rmse']<=policy['composed_feature_relative_rmse_max'] and final['minimum_row_cosine']>=policy['composed_feature_cosine_min'],f'case {case} final rows')
            projections=[]
            for src,weight,actual,label in [(captures[24][1],model.merger.linear_1.weight,captures[25][1],'in'),(captures[26][1],model.merger.linear_2.weight,captures[27][1],'out')]:
                source=src.double();weights=weight.double();exact=source@weights.T;absolute=source.abs()@weights.abs().T
                bound=(gamma(8194,2**-24)+gamma(8194,2**-53))*absolute+8194*2**-149
                bound+=(exact.abs()+bound)*2**-24+2**-149
                error=(actual.double()-exact).abs()
                fail(bool(torch.all(error<=bound)),f'case {case} projector {label} FP64 bound')
                projections.append(dict(operation=label,max_bound_ratio=float((error/torch.clamp(bound,min=1e-300)).max())))
                del source,weights,exact,absolute,bound,error
            activation=torch.nn.functional.gelu(captures[25][1],approximate='none').double()
            actual=captures[26][1].double();_,e=torch.frexp(torch.maximum(actual.abs(),activation.abs()))
            ulp=torch.exp2(torch.clamp(e.double()-1,min=-126)-23)
            fail(bool(torch.all((actual-activation).abs()<=policy['activation_ulps']*ulp+policy['activation_absolute_floor'])),f'case {case} GELU')
            times=[x/1e6 for x in entry['elapsed_ns']]
            report['results'].append(dict(case=case,tokens=tokens,boundaries=stages,projector=projections,final=final,latency_ms=dict(samples=times,median=statistics.median(times),minimum=min(times),maximum=max(times))))
            print('FP32 evaluated',case,'worst feature-row RMSE',final['worst_row_relative_rmse'],flush=True)
    if {p.name for p in a.native.glob('*.f32')}!=expected or list(a.native.glob('*.bf16')):
        raise ValueError('unexpected/incorrectly typed captures')
    report['passed']=not report['failures']
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise SystemExit('FP32 encoder qualification failed; preserved report')


if __name__ == '__main__':main()
