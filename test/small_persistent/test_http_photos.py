# SPDX-License-Identifier: Apache-2.0
"""S-V19. Check image isolation, class balance and paired scoring."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import http_photos as study
import photo_sample


class Photos(unittest.TestCase):
    def test_schedule(self):
        pairs = list(study.pairs())
        self.assertEqual(len(set(pairs)), 120)
        for half in (pairs[:60], pairs[60:]):
            self.assertEqual(set(Counter((a, k) for a, k, _ in half).values()), {3})
        for (a, k, i), (b, l, j) in zip(pairs[:60], pairs[60:]):
            self.assertEqual((k, i), (l, j))
            self.assertNotEqual(a, b)
        plan = list(study.sequence())
        self.assertEqual(len(plan), 242)
        self.assertEqual(plan[3::2], [(a, 'essay', 96) for a, _, _ in pairs])

    def test_extended_changes_only_image_budget(self):
        for short, long in zip(study.sequence(), study.sequence(study.EXTENDED), strict=True):
            arm, key, budget = short
            self.assertEqual(long, (arm, key, 96 if key == 'essay' else 256))
            self.assertEqual(budget, 96 if key == 'essay' else 16)

    def test_manifest_and_asset_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = json.dumps({'n01440764-0': ['external', study.digest(b'original')]}).encode()
            (root/'manifest.json').write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'manifest'):
                next(study.assets(root))
            (root/'n01440764-0.jpg').write_bytes(b'changed')
            with patch.object(study, 'SAMPLE', study.digest(data)):
                with self.assertRaisesRegex(ValueError, 'JPEG'):
                    next(study.assets(root))

    def test_validation_only(self):
        with self.assertRaisesRegex(ValueError, 'label file'):
            photo_sample.select(b'')
        csv = 'path,noisy_labels_0,is_valid\n'
        for name in study.CLASSES:
            csv += f'train/{name}/ignore.JPEG,{name},False\n'
            for i in range(8):
                csv += f'val/{name}/{i}.JPEG,{name},True\n'
        with patch.object(photo_sample, 'CSV', study.digest(csv.encode())):
            selected = photo_sample.select(csv.encode())
        self.assertEqual(len(selected), 60)
        self.assertTrue(all('/val/' in s for s in selected))

    def test_budget_and_strict_outcomes(self):
        from photos_report import outcome
        from prompts_report import verify_case
        block = [200001, 200004, 7, 200010]
        for text, ids, result in [('Tench', block*5+[200006], 'exact'),
                                  ('tench', block*64, 'limited'),
                                  ('fish: tench', block*5+[200006], 'non_label'),
                                  ('chainsaw', block*5+[200006], 'wrong_label')]:
            answer = dict(answer=text, passed=result == 'exact')
            grade = verify_case(answer, ids, 'tench', 256)
            steps = [(1, token) for token in ids]
            self.assertEqual(outcome(steps[:16], steps, text, grade), result)
            for changed in [(1, 9), (2, 200001)]:
                with self.assertRaisesRegex(ValueError, 'prefix'):
                    outcome([changed]+steps[1:16], steps, text, grade)
        for ids in [block*4, block*64+[200006]]:
            with self.assertRaisesRegex(ValueError, 'length'):
                verify_case(dict(answer='tench', passed=False), ids, 'tench', 256)

    def test_quality_separate_from_timing(self):
        from photos_report import summarize
        grades = {}
        runs = []
        for factor in (4, 3, 2):
            rows = []
            for arm, key, _ in study.sequence():
                if key != 'essay':
                    grades[key] = dict(passed=arm == 'direct', complete=arm == 'direct')
                phase = dict(ns=factor*(2 if key == 'essay' else 1)*1000000)
                rows.append(dict(arm=arm, key=key, prefill=phase, decode=phase))
            runs.append(rows)
        report = summarize(runs, grades)
        self.assertEqual(report['direct']['correct'], 60)
        self.assertEqual(report['padded']['limited'], 60)
        pair = report['padded']['timing']['pair']
        self.assertEqual(pair['ms']['candidate'], [18]*3)
        self.assertEqual(pair['delta_pct']['control1'], [-25]*3)
        self.assertEqual(pair['delta_pct']['control2'], [50]*3)
