#!/usr/bin/env python3
"""CPU regressions for the qualification oracle itself, plus a persistent socket run."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import qualify_http as q

PROGRAM=str(Path(sys.argv.pop(1)).resolve())


class Qualification(unittest.TestCase):
    def test_metrics_and_percentiles_are_strict(self):
        self.assertEqual(q.metrics('a 2\n# comment\nb{v="x"} 3\n')['a'],2)
        for text in ['a 1\na 2\n','a NaN\n','a -1\n','a Inf\n']:
            with self.assertRaises(ValueError):q.metrics(text)
        self.assertEqual(q.summary([3,1,2])['p50'],2)
        self.assertEqual(q.summary([]),dict(count=0))

    def test_explicit_errors_and_wrong_answers_cannot_pass_as_recovery(self):
        client=q.Client(1,'ephemeral')
        for status,text in [(503,b''),(200,json.dumps(dict(choices=[dict(message=dict(content='WRONG'),finish_reason='stop')],usage={})).encode())]:
            response=mock.Mock(status=status)
            response.read.return_value=text
            connection=mock.Mock()
            connection.getresponse.return_value=response
            with mock.patch.object(client,'open',return_value=connection):
                with self.assertRaises(ValueError):client.probe('ALPHA')
            connection.close.assert_called_once()

    def test_short_persistent_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'campaign'
            subprocess.run([sys.executable,str(ROOT/'tools/qualify_http.py'),'--fixture',
                '--server',PROGRAM,'--steps','16','--seed','31','--checkpoint-every','8',
                '--output',str(output)],check=True,timeout=90)
            report=json.loads((output/'summary.json').read_text())
            self.assertTrue(report['passed'])
            self.assertEqual(report['server_loads'],1)
            self.assertEqual(set(report['actions']),set(q.ACTIONS))
            m=report['final_metrics']
            self.assertGreater(m['ifn_serving_jobs_total{outcome="cancelled"}'],0)
            self.assertGreater(m['ifn_serving_jobs_total{outcome="rejected"}'],0)
            self.assertGreater(m['ifn_http_errors_total{status="401"}'],0)
            self.assertGreater(m['ifn_http_errors_total{status="429"}'],0)
            self.assertEqual(m['ifn_serving_jobs_admitted_total'],m['ifn_serving_jobs_retired_total'])
            events=[json.loads(line) for line in (output/'history.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['event']=='submit' for e in events))
            self.assertTrue(any(e['event']=='generation' for e in events))
            self.assertNotIn('Bearer',(output/'history.jsonl').read_text())


if __name__=='__main__':unittest.main()
