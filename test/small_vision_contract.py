#!/usr/bin/env python3
"""Small vision qualification checks using only synthetic descriptors."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import json
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile
import struct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import small_vision_reference as sv
import small_vision_native as native


class NativeComparison(unittest.TestCase):
    def test_require_complete_readback(self):
        record = dict(tokens=2, positions=9, input_sha256='a', captures=['b']*28,
                      feature_sha256='b', canonical_exact=True, repeat_exact=True,
                      shape_recovery=True, cancel_recovery=True, elapsed_ns=[1]*5)
        native.check_capture(record, 2, 'a')
        for change in (dict(captures=['b']*27), dict(feature_sha256='c'), dict(positions=5),
                       dict(cancel_recovery=False), dict(shape_recovery=False),
                       dict(repeat_exact=False), dict(elapsed_ns=[0]*5)):
            with self.assertRaises(ValueError):
                native.check_capture(dict(record, **change), 2, 'a')

    def test_file_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'capture'
            path.write_bytes(b'1234')
            expected = sv.digest(path)
            native.checked_file(path, 4, expected)
            for changed in (b'123', b'1235'):
                path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    native.checked_file(path, 4, expected)

    def test_row_screen(self):
        try:
            import numpy  # Optional for the offline comparison.
        except ImportError:
            self.skipTest('NumPy unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'cpu', Path(tmp) / 'native'
            a.write_bytes(struct.pack('<4f', 100, 0, 0, 1))
            self.assertTrue(native.screen(native.metrics(a, a, (2, 2))))
            b.write_bytes(struct.pack('<4f', 100, 0, 0, -1))
            self.assertFalse(native.screen(native.metrics(a, b, (2, 2))))
            for bad in (0, float('nan'), float('inf')):
                b.write_bytes(struct.pack('<4f', 100, 0, 0, bad))
                with self.assertRaises(ValueError):
                    native.metrics(a, b, (2, 2))


class SmallVision(unittest.TestCase):
    def setUp(self):
        self.specs = json.loads(subprocess.check_output([PROGRAM, '--small', '--schema']))
        self.header = {}
        pos = 0
        for item in self.specs:
            size = 2
            for n in item['shape']:
                size *= n
            self.header[item['name']] = dict(shape=item['shape'], dtype='BF16',
                                             data_offsets=[pos, pos + size])
            pos += size
        self.index = dict.fromkeys(self.header, sv.SHARD)
        self.out = sv.PREFIX + 'proj_out.weight'

    def validate(self):
        return sv.validate_inventory(self.header, self.index, self.specs)

    def test_inventory(self):
        self.header['model.llm.other'] = {}
        self.index['model.llm.other'] = 'another shard'
        roles, total = self.validate()
        self.assertEqual((len(roles), total), (422, 655386624))
        self.assertEqual(roles[self.out], [4608, 4096])

    def test_wrong_shard(self):
        self.index[self.out] = 'model-00001-of-00024.safetensors'
        with self.assertRaisesRegex(ValueError, 'shard'):
            self.validate()

    def test_overlap(self):
        self.header[self.out]['data_offsets'] = [0, 4608 * 4096 * 2]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.validate()

    def test_wrong_role(self):
        self.header[sv.PREFIX + 'unknown'] = self.header.pop(self.out)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.validate()

    def test_trace_extents(self):
        self.assertEqual(sv.stage_shape(23, 4), (17, 1024))
        self.assertEqual(sv.stage_shape(24, 4), (4, 4096))
        self.assertEqual(sv.stage_shape(27, 4), (4, 4608))
        with self.assertRaises(ValueError):
            sv.stage_shape(28, 4)


if __name__ == '__main__':
    PROGRAM = sys.argv.pop(1)
    unittest.main()
