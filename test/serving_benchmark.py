#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import unittest
import subprocess
import tempfile
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_serving import native_grade,quality,measure,analyze,NAMES
PROGRAM=Path(sys.argv.pop(1)).resolve() if len(sys.argv)>1 else None

class Benchmark(unittest.TestCase):
    def rows(self):
        return [dict(case=c,run=r,workload_revision='native-serving-v1',profile='fixed',warmup=r==0,
                     generated=2,tokens=[1,2],first_token_ns=10,elapsed_ns=20,accepted=1,drafts=4,steps=1,
                     input_sha256=f'{c:064x}',config_sha256='f'*64,prompt_tokens=29,finish=1,lookup_steps=0) for c in range(7) for r in range(6)]
    def test_complete_repetitions(self):self.assertEqual(len(native_grade(self.rows(),'fixed')),42)
    def test_invalid_or_incomplete_repetitions(self):
        rows=self.rows()
        for bad in [rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]]]:
            with self.assertRaises(ValueError):native_grade(bad,'fixed')
    def test_timing_usage_acceptance_and_profile_fail_closed(self):
        for key,value in [('generated',3),('accepted',5),('first_token_ns',0),('elapsed_ns',1),('profile','ar'),('warmup',True)]:
            rows=self.rows();rows[1][key]=value
            with self.assertRaises(ValueError):native_grade(rows,'fixed')
    def test_mutated_input_or_configuration_rejected(self):
        for key in ['input_sha256','config_sha256']:
            rows=self.rows();rows[2][key]='changed'
            with self.assertRaises(ValueError):native_grade(rows,'fixed')
    def test_invalid_native_types_hashes_tokens_and_finish_rejected(self):
        for key,value in [('case',True),('config_sha256','not-a-hash'),('tokens',[-1,2]),('finish',2),('lookup_steps',2)]:
            rows=self.rows();rows[0][key]=value
            with self.assertRaises(ValueError):native_grade(rows,'fixed')
    def test_ar_cannot_report_speculation(self):
        rows=self.rows()
        for r in rows:r.update(profile='ar')
        with self.assertRaises(ValueError):native_grade(rows,'ar')
        for r in rows:r.update(drafts=0,accepted=0,steps=0)
        native_grade(rows,'ar')
    def test_quality_does_not_hide_truncation_or_wrong_answers(self):
        self.assertFalse(all(quality('arithmetic',{'content':'18'},'stop').values()))
        self.assertFalse(all(quality('arithmetic',{'content':'17'},'length').values()))
        self.assertTrue(all(quality('extraction',{'content':'{"name":"Acme","quantity":17}'},'stop').values()))
        self.assertFalse(all(quality('code-edit',{'content':'def add(x, items=[]): pass'},'stop').values()))
    @unittest.skipIf(PROGRAM is None,'export consumer not supplied')
    def test_public_fixture_export_is_complete_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            command=[str(PROGRAM),'--export-serving-workloads',directory]
            subprocess.run(command,check=True,timeout=10)
            files={p.name:p.read_bytes() for p in root.iterdir()}
            self.assertEqual(set(files),{str(i)+'.txt' for i in range(7)})
            self.assertIn(b'COBALT-7319',files['6.txt'])
            self.assertNotEqual(subprocess.run(command,timeout=10).returncode,0)
            self.assertEqual(files,{p.name:p.read_bytes() for p in root.iterdir()})
    def requests(self):
        return [dict(case=name,repetition=r,warmup=r==0,usage=dict(prompt_tokens=29,completion_tokens=2),quality=dict(exact=True)) for name in [*NAMES,'tool-call','tool-result'] for r in range(6)]
    def test_analysis_uses_matched_repetitions_and_weighted_acceptance(self):
        a=analyze(self.rows(),self.requests(),'fixed')['cases']['code']
        self.assertEqual(a['accepted_candidate_ratio'],.25);self.assertEqual(a['accepted_candidates_per_verification'],1)
        self.assertEqual(a['native_post_first_token_tps']['p50'],100000000)
        requests=self.requests();requests[0]['usage']['completion_tokens']=1
        with self.assertRaises(ValueError):analyze(self.rows(),requests,'fixed')
        with self.assertRaises(ValueError):analyze(self.rows(),self.requests()[:-1],'fixed')
    def test_quality_failures_are_reported_and_ar_acceptance_is_unavailable(self):
        rows=self.rows()
        for r in rows:r.update(profile='ar',drafts=0,accepted=0,steps=0)
        requests=self.requests();requests[0]['quality']['exact']=False
        a=analyze(rows,requests,'ar');self.assertFalse(a['quality_checks_passed'])
        self.assertIsNone(a['cases']['code']['accepted_candidate_ratio'])
    def connection(self,status=200,content=True,done=True):
        chunks=[dict(choices=[dict(delta=dict(role='assistant'))])]
        if content:chunks.append(dict(choices=[dict(delta=dict(content='17'))]))
        chunks.append(dict(choices=[dict(delta={},finish_reason='stop')],usage=dict(prompt_tokens=29,completion_tokens=3)))
        lines=[('data: '+json.dumps(c)+'\n').encode() for c in chunks]
        if done:lines.append(b'data: [DONE]\n')
        class Response:
            def getheaders(self):return [('x-request-id','fixture-request')]
            def readline(self):return next(self.lines,b'')
        response=Response();response.status=status;response.lines=iter(lines)
        class Connection:
            closed=False
            def getresponse(self):return response
            def close(self):self.closed=True
        connection=Connection()
        class Client:
            def open(self,body):return connection
        return Client(),connection
    def test_ttft_ignores_role_only_delta_and_closes_connection(self):
        client,connection=self.connection()
        with patch('benchmark_serving.time.monotonic_ns',side_effect=[1000,4000,11000]):r=measure(client,{})
        self.assertEqual(r['ttft_seconds'],.000003);self.assertEqual(r['elapsed_seconds'],.000010)
        self.assertEqual(r['message']['content'],'17');self.assertTrue(connection.closed)
    def test_http_errors_empty_and_incomplete_streams_are_not_measurements(self):
        for options in [dict(status=500),dict(content=False),dict(done=False)]:
            client,connection=self.connection(**options)
            with self.assertRaises(ValueError):measure(client,{})
            self.assertTrue(connection.closed)
if __name__=='__main__':unittest.main()
