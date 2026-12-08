#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""M1 native consumer: exact frozen profile outputs and full isolation schedule."""
from qualify_batch2 import require

def assess(rows, run, expected, long_output=False, profile=1):
    require(type(profile) is int and profile in (1,2), "Unknown executor profile")
    require(type(run.get('exit_code')) is int and run['exit_code'] == 0 and run.get('source_unchanged') is True,
            'failed native run or changed source')
    pairs = 2 if long_output else 4
    require(len(expected) == pairs * 2 and len(rows) == pairs * 11,
            'incomplete corpus or isolation schedule')
    offset = 0
    for pair in range(pairs):
        for scenario in range(6):
            members = 1 if scenario in (2, 3) else 2
            for member in range(members):
                row = rows[offset]; offset += 1
                slot = 1 - member if scenario == 1 else 1 if scenario == 3 else member
                tokens = expected[pair * 2 + member]
                cutoff = 1024 if long_output else 4
                cancelled = scenario == 4 + member and len(tokens) > cutoff
                if cancelled: tokens = tokens[:cutoff]
                require(all(type(row.get(k)) is int for k in
                            ('pair','scenario','member','slot','profile','status','finish')) and
                        (row['pair'],row['scenario'],row['member'],row['slot'],row['profile']) ==
                        (pair,scenario,member,slot,profile), 'wrong membership, slot or profile')
                require(row['status'] == (11 if cancelled else 0) and
                        row['finish'] == (3 if cancelled else 1 if tokens[-1] == 200006 else 0),
                        'wrong cancellation or terminal result')
                require(isinstance(row.get('tokens'),list) and
                        all(type(t) is int for t in row['tokens']) and row['tokens'] == tokens,
                        'executor differs from frozen MMA output')
        row = rows[offset]; offset += 1
        require(type(row.get('pair')) is int and row['pair'] == pair and row.get('singleton_replay') is True and
                type(row.get('tokens')) is int and row['tokens'] > 0,
                'missing singleton restoration probe')
    return {'passed':True,'cohorts':pairs*6,'member_results':pairs*10,
            'singleton_replays':pairs,'long_output':long_output,
            'scope':'Internal fixed B2 greedy MMA '+('MTP1' if profile==2 else 'AR')+' executor; no provider/HTTP promotion',
            'promotion_ready':False}


def assess_provider(rows, run, expected, long_output=False, profile=1):
    require(type(profile) is int and profile in (1, 2), "unknown provider profile")
    require(type(run.get('exit_code')) is int and run['exit_code'] == 0 and run.get('source_unchanged') is True,
            'failed provider run or changed source')
    pairs = 2 if long_output else 4
    require(len(expected) == pairs * 2 and len(rows) == pairs * 10, 'incomplete provider schedule')
    offset = 0
    for pair in range(pairs):
        for scenario in range(6):
            count = 1 if scenario in (2,3) else 2
            for slot in range(count):
                member = 1-slot if scenario == 1 else 1 if scenario == 3 else slot
                row = rows[offset]; offset += 1
                tokens = expected[pair*2+member]
                cutoff = 1024 if long_output else 4
                cancelled = scenario == 4+member and len(tokens) > cutoff
                if cancelled: tokens = tokens[:cutoff]
                require(all(type(row.get(k)) is int for k in ('pair','scenario','member','slot','profile','status','finish')) and
                        tuple(row[k] for k in ('pair','scenario','member','slot','profile')) ==
                        (pair,scenario,member,slot,profile), 'wrong provider membership/profile')
                # Provider finish enum differs from the native engine enum.
                require(row['status'] == (11 if cancelled else 0) and
                        row['finish'] == (5 if cancelled else 1 if tokens[-1] == 200006 else 2),
                        'wrong provider terminal result')
                require(isinstance(row.get('tokens'),list) and all(type(t) is int for t in row['tokens']) and
                        row['tokens'] == tokens, 'provider differs from frozen MMA output')
    return {'passed':True,'cohorts':pairs*6,'member_results':pairs*10,'long_output':long_output,
            'scope':'Optional public provider fixed B2 greedy MMA '+('MTP1' if profile==2 else 'AR')+'; no HTTP promotion'}


def assess_incremental(rows, run, expected, long_output=False, profile=1):
    require(rows and type(rows[-1].get('early_retirements')) is int and
            rows[-1]['early_retirements'] > 0 and rows[-1].get('incremental') is True,
            'missing independent retirement witness')
    result=assess(rows[:-1],run,expected,long_output,profile)
    result.update(scope='Internal incremental fixed B2 MMA '+('MTP1' if profile==2 else 'AR')+' lifecycle; reuse between empty cohorts, no dynamic admission/provider/HTTP',
                  early_retirements=rows[-1]['early_retirements'],persistent_owners=2 if long_output else 4)
    return result


def assess_provider_lifecycle(rows, run, expected, long_output=False, profile=1):
    require(rows and rows[-1].get('lifecycle') is True and
            type(rows[-1].get('early_retirements')) is int and rows[-1]['early_retirements']>0,
            'missing provider independent retirement witness')
    result=assess_provider(rows[:-1],run,expected,long_output,profile)
    result.update(scope='Optional public provider incremental lifecycle, fixed B2 MMA, no dynamic admission/HTTP',
                  early_retirements=rows[-1]['early_retirements'])
    return result


def assess_provider_prefill(rows, run, expected, long_output=False):
    slices=[r for r in rows if 'provider_prefill' in r]
    pairs=2 if long_output else 4
    require(len(slices)==pairs*6,'incomplete provider slice schedule')
    for i,r in enumerate(slices):
        members=1 if i%6 in (2,3) else 2
        require(r.get('provider_prefill') is True and type(r.get('members')) is int and r.get('members')==members and
                type(r.get('slices')) is int and members<=r['slices']<=128,
                'invalid provider slice receipt')
    cancels=[r for r in rows if 'provider_pending_cancel' in r]
    require(len(cancels)==2,'missing partial provider cancellation')
    for slot,r in enumerate(cancels):
        require(r.get('provider_pending_cancel') is True and type(r.get('slot')) is int and r.get('slot')==slot and
                type(r.get('processed')) is int and r['processed']>0 and
                r.get('tokens')==[expected[-1][:32],expected[-1][:32]],
                'partial cancel/slot reuse changed peer output')
    result=assess_provider_lifecycle([r for r in rows if 'provider_prefill' not in r and
                                     'provider_pending_cancel' not in r],run,expected,long_output)
    result.update(scope='ID7 bounded provider prefill, independent pending prompts and decode interleaving; no HTTP',
                  prefill_slices=sum(r['slices'] for r in slices),deferred_cohorts=len(slices),partial_cancellations=2)
    return result


def assess_refill_rows(extra, expected, long_output, cancel_finish, length_finish):
    pairs=2 if long_output else 4
    require(len(extra)==pairs*8,'incomplete refill schedule')
    offset=0
    for pair in range(pairs):
        for slot in range(2):
            for stage in range(4):
                r=extra[offset];offset+=1
                tokens=expected[pair*2+(1 if stage==3 else 0)]
                if stage in (0,1):tokens=tokens[:1]
                require(all(type(r.get(k)) is int for k in ('pair','scenario','member','slot','profile','status','finish')) and
                        tuple(r[k] for k in ('pair','scenario','member','slot','profile'))==
                        (pair,6+slot,stage,1-slot if stage==3 else slot,1),'wrong refill membership/profile')
                require(r['status']==(11 if stage==1 else 0) and
                        r['finish']==(cancel_finish if stage==1 else 1 if tokens[-1]==200006 else length_finish),
                        'wrong refill terminal result')
                require(isinstance(r.get('tokens'),list) and all(type(t) is int for t in r['tokens']) and
                        r['tokens']==tokens,'refill changed frozen profile output')


def assess_refill(rows, run, expected, long_output=False):
    # Keep the entire established incremental corpus as an independent gate.
    extra=[r for r in rows if type(r.get('scenario')) is int and r['scenario'] in (6,7)]
    witnesses=[r for r in rows if 'refill' in r]
    core=[r for r in rows if r not in extra and r not in witnesses]
    result=assess_incremental(core,run,expected,long_output)
    pairs=2 if long_output else 4
    require(len(witnesses)==1 and witnesses[0].get('refill') is True and
            type(witnesses[0].get('active_refills')) is int and
            witnesses[0]['active_refills']>=pairs*4, 'missing active-peer refill witnesses')
    assess_refill_rows(extra,expected,long_output,3,0)
    result.update(scope='Native boundary lane refill, fixed B2 MMA; no provider/HTTP/fairness promotion',
                  refill_member_results=len(extra),active_refills=witnesses[0]['active_refills'])
    return result


def assess_provider_refill(rows, run, expected, long_output=False):
    extra=[r for r in rows if type(r.get('scenario')) is int and r['scenario'] in (6,7)]
    witnesses=[r for r in rows if 'provider_refill' in r]
    core=[r for r in rows if r not in extra and r not in witnesses]
    result=assess_provider_lifecycle(core,run,expected,long_output)
    pairs=2 if long_output else 4
    require(len(witnesses)==1 and witnesses[0].get('provider_refill') is True and
            type(witnesses[0].get('active_refills')) is int and
            witnesses[0]['active_refills']>=pairs*4, 'missing provider refill witnesses')
    assess_refill_rows(extra,expected,long_output,5,2)
    result.update(scope='Public provider generation-scoped refill, fixed B2 MMA; no HTTP/fairness promotion',
                  refill_member_results=len(extra),active_refills=witnesses[0]['active_refills'])
    return result


def assess_sliced(rows, run, expected, long_output=False):
    slices=[r for r in rows if 'prefill_slices' in r]
    pairs=2 if long_output else 4
    require(len(slices)==pairs*4, 'missing bounded-prefill schedules')
    require(all(type(r.get('prefill_slices')) is int and r['prefill_slices']>0 and
                type(r.get('prompt_tokens')) is int and r['prompt_tokens']>0 for r in slices),
            'invalid prefill slice witness')
    require([(r.get('pair'),r.get('scenario')) for r in slices]==
            [(pair,scenario) for pair in range(pairs) for scenario in (0,1,4,5)],
            'wrong bounded-prefill membership/order')
    require(all(type(r.get(k)) is int for r in slices for k in ('pair','scenario','slot')) and
            {r['slot'] for r in slices}=={0,1}, 'missing physical prefill lane coverage')
    if not long_output:
        require(any(r['prompt_tokens']>2048 and r['prefill_slices']>1 for r in slices),
                'no multi-slice prompt tested')
    cancel=[r for r in rows if r.get('prefill_cancel') is True]
    if not long_output:
        require(len(cancel)==2 and {r.get('slot') for r in cancel}=={0,1}, 'missing partial-prefill cancellations')
        for r in cancel:
            require(all(type(r.get(k)) is int for k in ('processed','input_tokens','pair','slot')) and
                    r.get('processed')==2048 and r.get('input_tokens',0)>2048 and
                    type(r.get('pair')) is int and 0<=r['pair']<pairs and
                    isinstance(r.get('peer_tokens'),list) and
                    all(type(t) is int for t in r['peer_tokens']) and r.get('peer_tokens')==expected[r['pair']*2+1], 'cancelled prefill changed peer or was not partial')
    result=assess_incremental([r for r in rows if 'prefill_slices' not in r and 'prefill_cancel' not in r],run,expected,long_output)
    result.update(scope='Private bounded prefill cursor, unchanged chunk geometry; no provider/HTTP promotion',
                  sliced_schedules=len(slices),partial_prefill_cancellations=len(cancel),slice_calls=sum(r['prefill_slices'] for r in slices),
                  longest_prompt=max(r['prompt_tokens'] for r in slices))
    return result
