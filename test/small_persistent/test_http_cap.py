# SPDX-License-Identifier: Apache-2.0
"""S-V10 bracket validation and control label checks."""
import json
from pathlib import Path
import tempfile
import unittest

from cap_report import verify_order
from hot_report import compare
from http_hot import HOT_RUNS, schedule


class Cap(unittest.TestCase):
    def test_outer_controls(self):
        def samples(scale):
            phase = dict(ns=scale*1000000, bytes=20, uploads=1)
            return [dict(arm=a, key=k, m=m, n=25, signature=k, retained=1,
                         prefill=phase, decode=phase) for a, k, m in schedule()]
        values = compare([samples(4), samples(3), samples(2)], names=HOT_RUNS)
        pair = values['logo']['pair_ms']
        self.assertEqual(pair['delta_pct_hot1'], [-25]*3)
        self.assertEqual(pair['delta_pct_hot2'], [50]*3)
        self.assertNotIn('control1', pair)

    def test_order_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for name, policy in [('hot1', 'half-score'), ('control1', 'default'),
                                 ('candidate', 'absent-cap-3'), ('control2', 'default'),
                                 ('hot2', 'half-score')]:
                (root/name).mkdir()
                config = dict(name=name, policy=policy, context=8704, provider=policy[0]*64)
                (root/name/'config.json').write_text(json.dumps(config))
                rows.append(dict(**config, requests=42))

            def write(data):
                (root/'ledger.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
            write(rows)
            self.assertEqual(len(verify_order(root, True)), 3)
            with self.assertRaises(ValueError):
                verify_order(root, False)
            for bad in (rows[:-1], rows[::-1], [rows[0], rows[2], rows[1], *rows[3:]]):
                write(bad)
                with self.assertRaises(ValueError):
                    verify_order(root, True)
            config = json.loads((root/'candidate/config.json').read_text())
            config['provider'] = rows[0]['provider']
            (root/'candidate/config.json').write_text(json.dumps(config))
            rows[2]['provider'] = config['provider']
            write(rows)
            with self.assertRaises(ValueError):
                verify_order(root, True)
