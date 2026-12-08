#!/usr/bin/env python3
"""Check one serving ownership lifecycle against C decisions, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/retirement'


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          encoding='utf-8', timeout=180, **kwargs)


def require(result):
    if result.returncode:
        print((result.stdout + result.stderr)[-30000:])
        result.check_returncode()


def generated(driver):
    result = run([driver])
    require(result)
    data = json.loads(result.stdout)
    # Full domains are independent of observed exports, not inferred from them.
    if [r[0] for r in data['retirement']] != list(range(8)):
        raise ValueError('Missing retirement guard input')
    if [r[0] for r in data['lookup']] != list(range(4)):
        raise ValueError('Missing lookup guard input')
    if data['retirement_domain'] != list(range(8)) or data['lookup_domain'] != list(range(4)):
        raise ValueError('Exported full guard domains changed')
    lean = 'import Std\nnamespace InkleberryRetirement\n'
    lean += 'def retirementDomain : List Nat := ' + str(data['retirement_domain']) + '\n'
    lean += 'def lookupDomain : List Nat := ' + str(data['lookup_domain']) + '\n'
    for key, typ in [('retirement', 'Nat × Nat × Nat'), ('lookup', 'Nat × Nat')]:
        lean += 'def ' + key + ' : List (' + typ + ') := ['
        lean += ', '.join('(' + ', '.join(map(str, row)) + ')' for row in data[key]) + ']\n'
    lean += 'end InkleberryRetirement\n'
    tla = '----------------------- MODULE RetireData -----------------------\nEXTENDS Naturals\n'
    for key, name in [('retirement', 'ReleaseDecision'), ('lookup', 'LookupDecision')]:
        tla += name + '(s) == CASE ' + '\n [] '.join(
            's = ' + str(row[0]) + ' -> ' + str(row[1]) for row in data[key]) + '\n'
    tla += '==================================================================\n'
    return {'RetireData.lean': lean, 'RetireData.tla': tla}


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review retirement source/model mapping: ' + file)


def proofs(args):
    # Reuse the repository's existing tool pin, not a second version inventory.
    pins = json.loads((ROOT / 'formal/cancellation/tools.json').read_text(encoding='utf-8'))
    jar = Path(os.environ['IFN_TLA_JAR']).resolve()
    lean = os.environ['IFN_LEAN']
    java = os.environ.get('IFN_JAVA', 'java')
    if hashlib.sha256(jar.read_bytes()).hexdigest() != pins['tlc']['sha256']:
        raise ValueError('Wrong TLC artifact checksum')
    version = run([lean, '--version'])
    require(version)
    if not version.stdout.startswith('Lean (version ' + pins['lean']['version'] + ','):
        raise ValueError('Wrong Lean toolchain')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'lean_version': version.stdout.strip(),
              'tlc_sha256': pins['tlc']['sha256'],
              'driver_sha256': hashlib.sha256(args.driver.resolve().read_bytes()).hexdigest(),
              'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_mapping': json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8')),
              'inputs': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in MODEL.iterdir() if p.is_file()}, 'checks': []}

    def recorded(name, command, **kwargs):
        result = run(command, **kwargs)
        (output / (name + '.log')).write_text(result.stdout + result.stderr,
                                             encoding='utf-8', newline='\n')
        return result

    require(recorded('lean-data', [lean, '-o', output / 'RetireData.olean', MODEL / 'RetireData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, MODEL / 'Retirement.lean'], env=env)
    require(result)
    if result.stdout.count('does not depend on any axioms') != 6:
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': 6, 'axioms': []})
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'RetireData.lean').read_text(encoding='utf-8')
    mutated = text.replace('(7, 1, 1)', '')  # last row: remove its leading comma too
    mutated = mutated.replace(', ]', ']')
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'RetireData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '-o', folder / 'RetireData.olean',
                                         folder / 'RetireData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, MODEL / 'Retirement.lean'],
                      env=dict(env, LEAN_PATH=str(folder)))
    if not result.returncode or "tactic 'decide' proved that the proposition" not in result.stdout:
        raise ValueError('Lean missing-row proof did not fail as intended')
    report['checks'].append({'name': 'Lean missing row', 'rejected': True})
    for case in json.loads((MODEL / 'checks.json').read_text(encoding='utf-8')):
        name = case['name']
        start = time.monotonic()
        result = recorded(name, [java, '-Xmx1g', '-XX:+UseParallelGC', '-cp', jar, 'tlc2.TLC',
                                '-workers', '1', '-seed', '20261202', '-fp', '0', '-metadir',
                                output / name, '-config', MODEL / (name + '.cfg'),
                                MODEL / 'Retirement.tla'])
        log = result.stdout + result.stderr
        if case['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('TLC incomplete: ' + name + '\n' + log[-20000:])
        elif result.returncode != 12 or 'Invariant ' + case['expect'] + ' is violated' not in log:
            raise ValueError('Wrong mutation/witness disposition: ' + name + '\n' + log[-20000:])
        if name == 'MC_Buggy_Early':
            if not (0 <= log.find('event = "CloseFailure"') < log.find('event = "Poll"')):
                raise ValueError('Early-release counterexample did not cross failed cleanup')
        if name == 'MC_Buggy_Stale':
            events = re.findall(r'event = "([^"]+)"', log)
            admissions = [i for i, e in enumerate(events) if e == 'Admit']
            if len(admissions) < 2 or not (events.index('Poll') < admissions[-1] < events.index('StaleEffect')):
                raise ValueError('Stale counterexample did not cross retirement and reuse')
        match = re.search(r'([\d,]+) states generated, ([\d,]+) distinct states found', log)
        report['checks'].append({'name': name, 'expected': case['expect'],
                                 'seconds': time.monotonic() - start,
                                 'distinct_states': int(match[2].replace(',', '')) if match else None})
    report['passed'] = True
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


def lane_guards(args):
    if not args.driver:
        raise ValueError('--driver is required for lane C guards')
    result=run([args.driver.resolve(),'--guards']);require(result)
    rows=json.loads(result.stdout)
    text='import Std\nnamespace InkleberryLanes\n'
    for key in ('retire','lookup','admit'):
        if [row[0] for row in rows[key]]!=list(range(8)):
            raise ValueError('Missing lane guard domain')
        text+='def '+key+'Rows : List (Nat × Nat) := ['+','.join('('+str(a)+','+str(b)+')' for a,b in rows[key])+']\n'
    text+='end InkleberryLanes\n'
    if text!=(MODEL/'LaneGuards.lean').read_text():
        raise ValueError('Lane C/Lean decision drift')


def lane_lean(args,output,report):
    pins=json.loads((ROOT/'formal/cancellation/tools.json').read_text())
    lean=os.environ['IFN_LEAN']
    version=run([lean,'--version']);require(version)
    if not version.stdout.startswith('Lean (version '+pins['lean']['version']+','):
        raise ValueError('Wrong pinned Lean version')
    report['lean_version']=version.stdout.strip()
    result=run([lean,'-o',output/'LaneGuards.olean',MODEL/'LaneGuards.lean']);require(result)
    env=dict(os.environ,LEAN_PATH=str(output))
    result=run([lean,MODEL/'LaneRetirement.lean'],env=env)
    (output/'lean.log').write_text(result.stdout+result.stderr);require(result)
    if result.stdout.count('does not depend on any axioms')!=8:
        raise ValueError('Unexpected lane proof dependencies')
    # A missing row must break completeness, not silently shrink the domain.
    mutant=output/'missing-row';mutant.mkdir()
    (mutant/'LaneGuards.lean').write_text((MODEL/'LaneGuards.lean').read_text().replace(',(7,1)',''))
    result=run([lean,'-o',mutant/'LaneGuards.olean',mutant/'LaneGuards.lean'],cwd=mutant);require(result)
    result=run([lean,MODEL/'LaneRetirement.lean'],env=dict(env,LEAN_PATH=str(mutant)))
    (output/'lean-mutant.log').write_text(result.stdout+result.stderr)
    if not result.returncode or "tactic 'decide' proved that the proposition" not in result.stdout:
        raise ValueError('Lane missing-row mutation was not rejected')
    report['checks'].append({'name':'Lean lane guards','theorems':8,'axioms':[],'missing_row_rejected':True})


def provider_refill_lean(args,output,report):
    if not args.driver:raise ValueError('--driver is required for provider refill C guards')
    result=run([args.driver.resolve(),'--refill-guards']);require(result)
    rows=json.loads(result.stdout)['lookup']
    if [r[0] for r in rows]!=list(range(8)):raise ValueError('Missing provider lookup domain')
    text='import Std\nnamespace InkleberryProviderRefill\n'
    text+='def lookupRows : List (Nat × Nat) := ['+','.join('('+str(a)+','+str(b)+')' for a,b in rows)+']\n'
    text+='end InkleberryProviderRefill\n'
    if text!=(MODEL/'ProviderRefillGuards.lean').read_text():raise ValueError('Provider lookup C/Lean drift')
    pins=json.loads((ROOT/'formal/cancellation/tools.json').read_text())
    lean=os.environ['IFN_LEAN'];version=run([lean,'--version']);require(version)
    if not version.stdout.startswith('Lean (version '+pins['lean']['version']+','):raise ValueError('Wrong pinned Lean version')
    report['lean_version']=version.stdout.strip()
    result=run([lean,'-o',output/'ProviderRefillGuards.olean',MODEL/'ProviderRefillGuards.lean']);require(result)
    result=run([lean,MODEL/'ProviderRefill.lean'],env=dict(os.environ,LEAN_PATH=str(output)))
    (output/'lean.log').write_text(result.stdout+result.stderr);require(result)
    if result.stdout.count('does not depend on any axioms')!=2:raise ValueError('Unexpected provider proof dependencies')
    mutant=output/'missing-row';mutant.mkdir()
    (mutant/'ProviderRefillGuards.lean').write_text(text.replace(',(7,1)',''))
    result=run([lean,'-o',mutant/'ProviderRefillGuards.olean',mutant/'ProviderRefillGuards.lean'],cwd=mutant);require(result)
    result=run([lean,MODEL/'ProviderRefill.lean'],env=dict(os.environ,LEAN_PATH=str(mutant)))
    (output/'lean-mutant.log').write_text(result.stdout+result.stderr)
    if not result.returncode or "tactic 'decide' proved that the proposition" not in result.stdout:raise ValueError('Provider missing row was not rejected')
    report['checks'].append(dict(name='Lean provider ticket guard',theorems=2,axioms=[],missing_row_rejected=True))


def cohort_proofs(args):
    pins=json.loads((ROOT/'formal/cancellation/tools.json').read_text())
    jar=Path(os.environ['IFN_TLA_JAR']).resolve()
    if hashlib.sha256(jar.read_bytes()).hexdigest()!=pins['tlc']['sha256']:
        raise ValueError('Wrong pinned TLC artifact')
    prefix = 'serving-prefill' if args.serving_prefill else 'provider-prefill' if args.provider_prefill else 'prefill-slices' if args.prefill_slices else 'serving-refill' if args.serving_refill else 'provider-refill' if args.provider_refill else 'refill' if args.refill else 'provider-lanes' if args.provider_lanes else 'lanes' if args.lanes else 'serving-cohort' if args.serving else 'provider' if args.provider else 'cohort'
    model = 'ServingPrefill.tla' if args.serving_prefill else 'ProviderPrefill.tla' if args.provider_prefill else 'PrefillSlices.tla' if args.prefill_slices else 'ServingRefill.tla' if args.serving_refill else 'ProviderRefill.tla' if args.provider_refill else 'LaneRefill.tla' if args.refill else 'ProviderLanes.tla' if args.provider_lanes else 'LaneRetirement.tla' if args.lanes else 'ServingCohort.tla' if args.serving else 'ProviderCohort.tla' if args.provider else 'Cohort.tla'
    mapping=json.loads((MODEL/(prefix+'-source-map.json')).read_text())
    for file,wanted in mapping['files'].items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=wanted:
            raise ValueError('Review cohort source/model mapping: '+file)
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    if args.serving_prefill:
        cases=[('serving-prefill',None),('serving-prefill-buggy-decode','DecodeOpportunity'),('serving-prefill-buggy-turn','RoundRobin'),('serving-prefill-witness','NoTwoPendingWitness'),('serving-prefill-buggy-shutdown','NoAdmissionAfterDrain'),('serving-prefill-buggy-stale','StaleRejected'),('serving-prefill-drain-pending','NoDrainPendingWitness'),('serving-prefill-drain-recovery','NoDrainRecoveryWitness'),('serving-prefill-drain-reuse','NoDrainReuseWitness')]
    elif args.provider_prefill:
        cases=[('provider-prefill',None),('provider-prefill-buggy','PendingUnpublished'),('provider-prefill-witness','NoTwoPendingWitness'),('provider-prefill-recovery','NoProviderSliceRecoveryWitness')]
    elif args.prefill_slices:
        cases=[('prefill-slices',None),('prefill-slices-buggy','NoPartialTerminal'),('prefill-slices-witness','NoInterleavedSliceWitness'),('prefill-slices-recovery','NoSliceRecoveryWitness')]
    elif args.serving_refill:
        cases=[('serving-refill',None),('serving-refill-buggy-drop','NoLostHandoff'),('serving-refill-buggy-visit','NoStaleInput'),('serving-refill-witness','NoServingRefillWitness'),('serving-refill-close','NoServingCloseWitness')]
    elif args.provider_refill:
        cases=[('provider-refill',None),('provider-refill-buggy-detach','NativeBorrowsRetained'),('provider-refill-buggy-ticket','StalePublicRejected'),('provider-refill-witness','NoPublicRefillWitness'),('provider-refill-accepted-failure','NoAcceptedFailureWitness'),('provider-refill-recovery','NoProviderRefillRecoveryWitness')]
    elif args.refill:
        lane_guards(args)
        cases=[('refill',None),('refill-buggy-occupied','AdmissionSafe'),('refill-buggy-boundary','AdmissionSafe'),('refill-buggy-peer','PeerPreserved'),('refill-witness','NoRefillWitness'),('refill-recovery','NoRefillRecoveryWitness')]
    elif args.provider_lanes:
        cases=[('provider-lanes',None),('provider-lanes-buggy','NativeBorrowsRetained'),('provider-lanes-independent','NoPublicIndependentWitness'),('provider-lanes-abort','NoPublicAbortWitness'),('provider-lanes-recovery','NoPublicRecoveryWitness')]
    elif args.lanes:
        lane_guards(args)
        cases=[('lanes',None),('lanes-buggy-release','SafeRelease'),('lanes-buggy-ticket','StaleRejected'),('lanes-independent','NoIndependentWitness'),('lanes-reuse','NoReuseWitness'),('lanes-recovery','NoRecoveryWitness')]
    elif args.serving:
        cases=[('serving-cohort',None),('serving-cohort-buggy','ReleasedSafe'),('serving-cohort-buggy-reuse','NoStaleWorker'),('serving-cohort-buggy-dispatch','NoOverlap'),('serving-cohort-peer','NoPeerProgressWitness'),('serving-cohort-recovery','NoServingRecoveryWitness'),('serving-cohort-lease','NoOwnerLeaseWitness')]
    elif args.provider:
        cases=[('provider',None),('provider-reject',None),('provider-buggy-detach','AttachmentsRetained'),('provider-buggy-profile','ProfileExplicit'),('provider-witness','NoDetachedRecoveryWitness')]
    else:
        cases=[('cohort',None),('cohort-buggy','NoEarlyFree'),('cohort-witness','NoFailureRecoveryWitness'),('cohort-mtp-witness','NoMTPAllocationWitness')]
    inputs={model,'Cohort.tla','RetireData.tla',prefix+'-source-map.json',*(name+'.cfg' for name,_ in cases)}
    if args.serving_prefill: inputs.update({'ProviderPrefill.tla','PrefillSlices.tla','LaneRefill.tla','LaneRetirement.tla'})
    if args.provider_prefill: inputs.update({'PrefillSlices.tla','LaneRefill.tla','LaneRetirement.tla'})
    if args.prefill_slices: inputs.update({'LaneRefill.tla','LaneRetirement.tla'})
    if args.serving_refill: inputs.update({'ProviderRefill.tla','LaneRefill.tla','LaneRetirement.tla'})
    if args.provider_refill: inputs.update({'LaneRefill.tla','LaneRetirement.tla','ProviderRefill.lean','ProviderRefillGuards.lean'})
    if args.serving: inputs.update({'ProviderLanes.tla','LaneRetirement.tla'})
    if args.lanes or args.refill: inputs.update({'LaneGuards.lean','LaneRetirement.lean'})
    if args.refill: inputs.add('LaneRetirement.tla')
    if args.provider_lanes: inputs.add('LaneRetirement.tla')
    report={'passed':False,'scope':mapping['scope'],
            'source_mapping':mapping,'tlc_sha256':pins['tlc']['sha256'],
            'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'inputs':{name:hashlib.sha256((MODEL/name).read_bytes()).hexdigest() for name in sorted(inputs)},
            'checks':[]}
    for name,wanted in cases:
        result=run([os.environ.get('IFN_JAVA','java'),'-Xmx1g','-cp',jar,'tlc2.TLC',
                    '-workers','1','-seed','20261205','-fp','0','-metadir',output/name,
                    '-config',MODEL/(name+'.cfg'),MODEL/model])
        log=result.stdout+result.stderr;(output/(name+'.log')).write_text(log)
        if wanted is None:
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('Cohort TLC incomplete: '+log[-5000:])
        elif result.returncode!=12 or 'Invariant '+wanted+' is violated' not in log:
            raise ValueError('Wrong cohort mutation/witness disposition: '+log[-5000:])
        match=re.search(r'([\d,]+) states generated, ([\d,]+) distinct states found',log)
        report['checks'].append({'name':name,'expected':wanted or 'ok',
                                'distinct_states':int(match[2].replace(',','')) if match else None})
    if args.lanes or args.refill: lane_lean(args,output,report)
    if args.provider_refill: provider_refill_lean(args,output,report)
    report['passed']=True
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path)
    parser.add_argument('--provider-lanes',action='store_true',help='Incremental provider attachment refinement (TLC only)')
    parser.add_argument('--serving-prefill',action='store_true',help='Worker bounded prefill/decode policy (TLC only)')
    parser.add_argument('--provider-prefill',action='store_true',help='Provider bounded-prefill ownership refinement (TLC only)')
    parser.add_argument('--prefill-slices',action='store_true',help='Private pending-prefill lane and bounded slice lifecycle (TLC only)')
    parser.add_argument('--serving-refill', action='store_true', help='HTTP FIFO handoff, input reuse and closed-owner refinement (TLC only)')
    parser.add_argument('--provider-refill', action='store_true', help='Provider generation-scoped refill and retained admission failures')
    parser.add_argument('--refill', action='store_true', help='Native partial-cohort lane admission')
    parser.add_argument('--lanes', action='store_true', help='M4 incremental lane retirement and generation reuse')
    parser.add_argument('--serving', action='store_true', help='Independent HTTP input retirement and job-slot reuse (TLC only)')
    parser.add_argument('--provider', action='store_true', help='M2 provider attachment extension (TLC only)')
    parser.add_argument('--cohort', action='store_true', help='M1 bounded native cohort retirement extension (TLC only)')
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--proofs', action='store_true')
    parser.add_argument('--output', default=os.environ.get('IFN_FORMAL_OUTPUT', '.build/formal-retirement-proof'))
    args = parser.parse_args()
    if args.cohort or args.provider or args.serving or args.lanes or args.provider_lanes or args.refill or args.provider_refill or args.serving_refill or args.prefill_slices or args.provider_prefill or args.serving_prefill:
        cohort_proofs(args)
        return
    if not args.driver:
        parser.error('--driver is required unless --cohort is selected')
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated retirement decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('Serving retirement/lookup C decision exports and source mapping match')


if __name__ == '__main__':
    main()
