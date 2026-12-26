# SPDX-License-Identifier: Apache-2.0
"""S-V8 fixture and evidence checks without a GPU or a checkpoint."""
import base64
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import http_holdout as study


class Holdout(unittest.TestCase):
    def test_answers_match_pixels(self):
        winners, positions = Counter(), Counter()
        for i in range(6):
            url, expected = study.chart(i)
            png = base64.b64decode(url.split(',')[1], validate=True)
            data = zlib.decompress(png[41:-16])
            stride = 1280*3+1
            self.assertEqual(len(data), stride*640)
            bars = []
            for x in (240, 640, 1040):
                start = 1+3*x
                pixels = [data[j:j+3] for j in range(start, len(data), stride)]
                color = pixels[570]
                bars.append((pixels.count(color), color))
            index = bars.index(max(bars))
            self.assertGreater(max(bars)[0], 450)
            self.assertEqual(max(bars)[1], bytes(study.COLORS[expected]))
            winners[expected] += 1
            positions[index] += 1
        self.assertEqual(winners, dict(red=2, green=2, blue=2))
        self.assertEqual(positions, {0: 2, 1: 2, 2: 2})

    def test_padding(self):
        def count(req):
            text = req['messages'][0]['content']
            return 15 + 6*text.count('\n') + text.count(' ok') - text.count('\n\n')
        for n in (1024, 4096, 8192):
            req = study.padded(count, n, 'Question', needle='AB-123')
            self.assertEqual(count(req), n)
            self.assertEqual(req['messages'][0]['content'].count('AB-123'), 1)
        with self.assertRaises(ValueError):
            study.padded(count, 1, 'Impossible')

    def test_schedule(self):
        seq = list(study.sequence())
        self.assertEqual(len(seq), 42)
        self.assertEqual(seq[0][1:], seq[-1][1:])
        self.assertEqual(seq[-2], ('stress', 'window', 512))
        trials = seq[2:-4]
        for i in range(0, len(trials), 3):
            primer, chart, follow = trials[i:i+3]
            self.assertEqual(chart[1], 'chart'+str(i//6))
            self.assertEqual(primer == follow, chart[0] == 'repeat')
        self.assertEqual(len({k for arm, k, _ in trials[2::3] if arm == 'novel'}), 6)

    def test_report_includes_failures_and_checks_stress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('complete', 'services.before', 'services.after'):
                (root/name).touch()
            (root/'exit-status').write_text('0')
            for name in study.RUNS:
                path = root/name
                path.mkdir()
                (path/'complete').touch()
                (path/'config.json').write_text(json.dumps(dict(name=name, provider=name[:3])))
                answers, samples, inputs = [], [], {}
                for arm, key, m in study.sequence():
                    n = 1024 if key.startswith('chart') else 32
                    if arm == 'stress' and key != 'essay0':
                        n = 4096 if key == 'half' else 8192
                    inputs[key] = [n, 'a'*64]
                    phase = dict(ns=1000000, uploads=3, bytes=123)
                    answers.append(dict(arm=arm, key=key, generated=m, passed=key != 'full'))
                    samples.append(dict(arm=arm, key=key, n=n, m=m, signature=key, prefill=phase,
                                        decode=phase, retained=1))
                for file, data in [('inputs', inputs), ('answers', answers), ('samples', samples)]:
                    (path/(file+'.json')).write_text(json.dumps(data))
            result = study.report(root)
            self.assertEqual(result['failures']['candidate'], ['full'])
            self.assertEqual(result['timing']['repeat']['pair_ms']['candidate'], [4]*3)
            self.assertEqual(result['stress']['control2']['window']['decode_ms'], 1)
            for field, value in [('signature', 'changed'), ('n', 8191)]:
                old = samples[-2][field]
                samples[-2][field] = value
                (path/'samples.json').write_text(json.dumps(samples))
                with self.assertRaises(ValueError):
                    study.report(root)
                samples[-2][field] = old
            (path/'samples.json').write_text(json.dumps(samples))
            (path/'inputs.json').write_text('{}')
            with self.assertRaises(ValueError):
                study.report(root)
            (path/'answers.json').write_text(json.dumps(answers[:-1]))
            with self.assertRaises(ValueError):
                study.plan(path)
