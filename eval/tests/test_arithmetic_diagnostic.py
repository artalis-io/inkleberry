"""Diagnostic selection must not silently repair tasks or consume the reserve."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
from corpus import freeze

spec = importlib.util.spec_from_file_location('arithmetic_reference', EVAL / 'diagnostics/arithmetic_reference.py')
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
sha = diagnostic.sha


class ArithmeticDiagnostic(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.corpus = self.root / 'corpus'
        freeze(self.corpus, 'diagnostic-test-only')
        self.assessment = self.root / 'assessment'
        self.assessment.mkdir()
        tasks = [json.loads(line) for line in (self.corpus / 'assessment.jsonl').read_text().splitlines()]
        report = dict(execution_complete=True, cases=[dict(id=t['id'], passed=(i == 0)) for i, t in enumerate(tasks)])
        (self.assessment / 'report.json').write_text(json.dumps(report))
        manifest = dict(corpus=dict(splits=dict(assessment=dict(sha256=sha(self.corpus / 'assessment.jsonl')))))
        (self.assessment / 'manifest.json').write_text(json.dumps(manifest))

    def test_selection_preserves_original_and_reserve(self):
        files = [self.corpus / 'assessment.jsonl', self.corpus / 'reserve.jsonl', self.assessment / 'report.json']
        before = [f.read_bytes() for f in files]
        tasks = diagnostic.select(self.corpus, self.assessment)
        self.assertEqual(len(tasks), 20)
        self.assertEqual(sum(t['diagnostic_role'] == 'failed-assessment' for t in tasks), 19)
        self.assertEqual(before, [f.read_bytes() for f in files])

    def test_changed_or_incomplete_assessment_rejected(self):
        report = json.loads((self.assessment / 'report.json').read_text())
        report['execution_complete'] = False
        (self.assessment / 'report.json').write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            diagnostic.select(self.corpus, self.assessment)

    def test_oracle_is_independently_recomputed(self):
        path = self.corpus / 'assessment.jsonl'
        tasks = [json.loads(line) for line in path.read_text().splitlines()]
        tasks[0]['expected'] += 1
        path.write_text(''.join(json.dumps(t) + '\n' for t in tasks))
        manifest = json.loads((self.assessment / 'manifest.json').read_text())
        manifest['corpus']['splits']['assessment']['sha256'] = sha(path)
        (self.assessment / 'manifest.json').write_text(json.dumps(manifest))
        # Even a refreshed corpus manifest must not hide an incorrect oracle.
        source = json.loads((self.corpus / 'manifest.json').read_text())
        source['splits']['assessment']['sha256'] = sha(path)
        (self.corpus / 'manifest.json').write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, 'oracle'):
            diagnostic.select(self.corpus, self.assessment)

    def test_prefill_chunks_preserve_identical_tokens(self):
        for count in (1, 8, 32, 33, 45, 46, 2048, 4097):
            tokens = list(range(count))
            parts = list(diagnostic.chunks(tokens))
            self.assertEqual(sum(parts, []), tokens)
            self.assertTrue(all(0 < len(p) <= 2048 for p in parts))

    def test_loading_empty_sets_remain_empty_in_evidence(self):
        record = json.loads(json.dumps({'missing_keys': set()}, default=diagnostic.json_default))
        self.assertEqual(record, {'missing_keys': []})
        self.assertFalse(record['missing_keys'])


if __name__ == '__main__':
    unittest.main()
