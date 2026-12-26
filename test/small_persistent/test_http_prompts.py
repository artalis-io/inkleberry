# SPDX-License-Identifier: Apache-2.0
"""S-V18 trial balance and scoring boundaries."""
from collections import Counter
import itertools
import unittest

import http_prompts as study
from prompts_report import summarize, verify_case


class Prompts(unittest.TestCase):
    def test_order(self):
        cases = list(study.cases())
        self.assertEqual(len(set(cases)), 108)
        self.assertEqual(len(list(study.sequence())), 110)
        for task in study.TASKS:
            arms = [c[2:] for c in cases if c[0] == task]
            for i in range(0, 36, 6):
                self.assertCountEqual(arms[i:i+6], study.ARMS)
            self.assertEqual(Counter(zip(arms, arms[6:])), Counter(itertools.permutations(study.ARMS, 2)))

    def test_no_partial_or_last_section_credit(self):
        block = [200001, 200004, 7, 200010]
        for text, ids, passed in [('Blue', block+[200006], True),
                                  ('Answer: blue', block*2+[200006], False),
                                  ('blue', block*4, False), ('2', block+[200006], False)]:
            answer = dict(answer=text, passed=passed)
            self.assertEqual(verify_case(answer, ids, 'blue')['passed'], passed)
        with self.assertRaises(ValueError):
            verify_case(dict(answer='blue', passed=True), block, 'blue')

    def test_pair_by_image(self):
        runs, grades = [], {}
        for factor in (1, 2, 4):
            rows = []
            for arm, key, _ in study.sequence():
                n = 1+int(key.split('_')[1][-1])
                phase = dict(ns=factor*n*(3 if arm.endswith('brief') else 1))
                rows.append(dict(key=key, n=1024, m=5, prefill=phase, decode=phase))
                grades[key] = dict(passed=True, complete=True)
            runs.append(rows)
        report = summarize(runs, grades)['padded_brief']
        self.assertEqual(report['generated'], 90)
        self.assertAlmostEqual(report['total']['vs_original_pct']['candidate'][1], 200)
        self.assertEqual(report['decode']['vs_default_pct']['control2'], [-50]*3)

    def test_follow_up(self):
        import http_transfer as follow
        self.assertEqual(len(set(follow.cases())), 72)
        images = set()
        for task in study.TASKS:
            for alternate in (False, True):
                cases = [follow.study.scene(task, i, alternate=alternate) for i in range(6)]
                images.update(url for url, _ in cases)
                self.assertEqual(sorted(Counter(a for _, a in cases).values()), [2, 2, 2])
        self.assertEqual(len(images), 36)
