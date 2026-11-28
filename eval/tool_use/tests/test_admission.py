"""Qualification must fail before inference on missing coverage or evidence drift."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run


class Admission(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((HERE/'cases.json').read_text())

    def test_inventory_schema_and_required_coverage(self):
        self.assertEqual(run.load_cases(json.dumps(self.cases)), self.cases)
        bad = [[], self.cases[:-1], self.cases + [self.cases[0]], {}]
        for field, value in [('id', 'unknown'), ('scope', '../unsafe'), ('prompt', ''),
                             ('minimum_calls', True), ('minimum_calls', 0), ('expected', True),
                             ('expected', {'answer': float('nan')})]:
            cases = copy.deepcopy(self.cases); cases[0][field] = value; bad.append(cases)
        cases = copy.deepcopy(self.cases); cases[1]['id'] = cases[0]['id']; bad.append(cases)
        cases = copy.deepcopy(self.cases); cases[2]['minimum_calls'] = 1; bad.append(cases)
        cases = copy.deepcopy(self.cases)
        for c in cases: c['scope'] = 'only-one'
        bad.append(cases)
        for cases in bad:
            with self.assertRaises(ValueError, msg=str(cases)[:100]):
                run.load_cases(json.dumps(cases))
        raw = json.dumps(self.cases).replace('"id": "multiply"', '"id":"multiply","id":"multiply"', 1)
        with self.assertRaises(ValueError): run.load_cases(raw)

    def test_empty_inventory_never_loads_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'cases.json').write_text('[]')
            args = SimpleNamespace(gpu='GPU-fixture', output=root/'out')
            with patch.object(run, 'HERE', root), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu), patch.object(run, 'Client') as client:
                with self.assertRaisesRegex(ValueError, 'inventory'): run.execute(args)
                client.assert_not_called()
            self.assertFalse(args.output.exists())

    def test_frozen_cases_do_not_follow_file_edits(self):
        data = json.dumps(self.cases).encode()
        frozen = run.load_cases(data)
        self.cases[0]['expected'] = -1
        self.assertEqual(frozen[0]['expected'], 493)

    def test_all_evidence_changes_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); suite = root/'suite'; suite.mkdir(); model = root/'model'; model.mkdir()
            case = suite/'cases.json'; case.write_text(json.dumps(self.cases))
            source = suite/'protocol.py'; source.write_text('fixture')
            worker = root/'worker'; worker.write_bytes(b'worker')
            provider = root/'provider'; provider.write_bytes(b'provider')
            for name in ('weights', 'tokenizer'): (model/name).write_bytes(name.encode())
            with patch.object(run, 'HERE', suite):
                manifest = dict(worker_sha256=run.sha(worker), provider_sha256=run.sha(provider),
                    suite_sha256=run.suite_hashes(), model_sha256={p.name: run.sha(p) for p in model.iterdir()})
                run.verify_evidence(manifest, worker, provider, model)
                for path in (case, source, worker, provider, model/'weights', model/'tokenizer'):
                    old = path.read_bytes(); path.write_bytes(old+b'changed')
                    with self.assertRaises(RuntimeError, msg=str(path)):
                        run.verify_evidence(manifest, worker, provider, model)
                    path.write_bytes(old)
                added = suite/'new.py'; added.write_text('new')
                with self.assertRaises(RuntimeError): run.verify_evidence(manifest, worker, provider, model)
                added.unlink(); source.unlink()
                with self.assertRaises(RuntimeError): run.verify_evidence(manifest, worker, provider, model)
