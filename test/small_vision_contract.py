#!/usr/bin/env python3
"""Small vision qualification checks using only synthetic descriptors."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import small_vision_reference as sv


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
