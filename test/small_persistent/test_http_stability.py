# SPDX-License-Identifier: Apache-2.0
"""Check S-V16 coverage, matched comparisons and pass boundaries."""
from collections import Counter
import unittest

import http_stability as study
from stability_report import compare, timings


class Stability(unittest.TestCase):
    def test_scenes(self):
        images = set()
        for task, targets in zip(study.TASKS, [('red', 'green', 'blue'), study.SHAPES,
                                              ('two', 'three', 'four')]):
            cases = [study.scene(task, i) for i in range(6)]
            self.assertCountEqual([answer for _, answer in cases], list(targets)*2)
            images.update(url for url, _ in cases)
        self.assertEqual(len(images), 18)

    def test_repeated_history(self):
        plan = list(study.sequence())[2:]
        self.assertEqual(plan[:60], plan[60:])
        self.assertEqual(Counter(k for _, k, _ in plan)['half'], 12)
        for i in range(0, 120, 10):
            self.assertEqual([(k, m) for _, k, m in plan[i+3:i+10]],
                             [('essay5', 96), ('chart5', 16), ('essay5', 96), ('half', 24),
                              ('full', 24), ('window', 512), ('essay0', 96)])

    def test_pass_drift_and_pair_boundaries(self):
        def row(n):
            return dict(prefill=dict(ns=n*1000000), decode=dict(ns=n*1000000))
        run = [row(100), row(100)] + [row(i+1) for i in range(10)]*12
        changed = [*run[:62], *[row(2*(i+1)) for i in range(10)]*6]
        data = timings([run, changed, run])
        self.assertEqual(data['half']['decode']['second_pass_pct']['candidate'], [100]*3)
        self.assertEqual(data['chart_pair']['ms']['control1'], [22]*3)
        self.assertEqual(data['window_pair']['ms']['control2'], [38]*3)
        self.assertEqual(data['cycle']['ms']['candidate'], [165, 110, 220])
        for bad in ([1]*11, [0]*12):
            with self.assertRaises(ValueError):
                compare([[1]*12, bad, [1]*12])

    def test_follow_up_preserves_padded_cases(self):
        import http_answers
        original = {key for _, key, _ in study.sequence() if key.startswith('visual_')}
        self.assertEqual(len(original), 18)
        plan = list(http_answers.sequence())
        self.assertCountEqual(plan[::2], [('extended', k, 256) for k in original])
        self.assertEqual(plan[1::2], [('direct', k+'_direct', 256) for _, k, _ in plan[::2]])
