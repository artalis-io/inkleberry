#!/usr/bin/env python3
"""Fail-closed regressions for the private vision-block qualification gate."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from compare_vision_block import compare, metrics, verified


class Qualification(unittest.TestCase):
    def test_metrics_identity_and_difference(self):
        self.assertEqual(metrics([1, 2], [1, 2])['relative_rmse'], 0)
        self.assertGreater(metrics([1, 3], [1, 2])['relative_rmse'], 0)
        with self.assertRaises(ValueError):
            metrics([], [])

    def test_receipt_requires_every_native_check(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'reference.json').write_text('{}')
            for field in ['repeat_exact', 'cancel_recovery', 'cleanup', 'attention_closed_form', 'gelu_closed_form', 'native_parent_handoff']:
                receipt = dict(format_version=1, cases=8, snapshots=120,
                               repeat_exact=True, cancel_recovery=True, cleanup=True,
                               attention_closed_form=True, gelu_closed_form=True,
                               native_parent_handoff=True)
                receipt[field] = False
                (root / 'native.json').write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, 'incomplete native'):
                    compare(root, root)

    def test_end_to_end_cannot_substitute_for_paired_oracle(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'native.json').write_text(json.dumps(dict(
                format_version=1, cases=8, snapshots=120, repeat_exact=True,
                cancel_recovery=True, cleanup=True, attention_closed_form=True,
                gelu_closed_form=True, native_parent_handoff=True)))
            (root / 'reference.json').write_text(json.dumps(dict(
                format_version=1, mode='end-to-end', layer=0,
                profile='inkling2-vision-bf16-v1')))
            with self.assertRaisesRegex(ValueError, 'paired block reference'):
                compare(root, root)

    def test_oracle_size_and_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'x').write_bytes(struct.pack('<f', 1))
            for size in [2, 4]:
                with self.assertRaisesRegex(ValueError, 'tampered'):
                    verified(root, {'files': {'x': 'wrong'}}, 'x', size)


if __name__ == '__main__':
    unittest.main()
