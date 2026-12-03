#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('analyze_batch2_profile', Path(__file__).resolve().parents[1] / 'tools/analyze_batch2_profile.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ProfileTests(unittest.TestCase):
    def test_overlap_not_double_counted(self):
        self.assertEqual(module.union_ns([(10, 20), (12, 14), (18, 30), (40, 50)]), 30)
        with self.assertRaises(ValueError):
            module.union_ns([(10, 9)])

    def test_family(self):
        self.assertEqual(module.family('ifn_cuda_moe_up_tc_kernel<(int)0>'), 'MoE up')
        self.assertEqual(module.family('ifn_cuda_mega_controller_nvfp4_kernel'), 'Controllers')
        self.assertEqual(module.family('unknown_new_kernel'), 'Other')

    def test_expert_accounting(self):
        rows = []
        for pair in range(3):
            rows.append(dict(kind='workload', pair=pair))
            rows.append({'kind': 'pair', 'pass': True})
            rows.append({'kind': 'pair', 'pass': True})
            for step in range(8):
                rows.append(dict(kind='routing_overlap', step=step, visits=48, shared_experts=96,
                                 expert_union=672, histogram=[0, 0, 48, 0, 0, 0, 0, 0, 0]))
        result = module.routing(rows)
        self.assertEqual(result[0]['mean_shared_experts'], 2)
        self.assertEqual(result[0]['selection_redundancy_percent'], 12.5)
        rows[-1]['shared_experts'] = 95
        with self.assertRaises(ValueError):
            module.routing(rows)

    def test_incomplete_capture_rejected(self):
        with self.assertRaises(ValueError):
            module.routing([])


if __name__ == '__main__':
    unittest.main()
