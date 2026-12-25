# SPDX-License-Identifier: Apache-2.0
"""Freeze the matched S-V14 prefix and independent S-V15 comparison blocks."""
import unittest

import http_four
import http_replica


class Replica(unittest.TestCase):
    def test_replication(self):
        old = list(http_four.sequence())
        plan = list(http_replica.sequence())
        self.assertEqual(plan[:96], old)
        extra = plan[96:]
        self.assertEqual(len(extra), 54)
        for pos in range(3):
            self.assertCountEqual([arm for arm, _, _ in extra[3*pos::9]], list(http_replica.ARMS)*2)
        for arm, chart, primer, other in [('replica3', 'chart3', 'essay3', 'essay9'),
                                          ('replica6', 'chart6', 'essay0', 'essay6')]:
            rows = [(k, m) for a, k, m in extra if a == arm]
            self.assertEqual(rows[::3], [(primer, 96)]*6)
            self.assertEqual(rows[1::3], [(chart, 16)]*6)
            self.assertCountEqual(rows[2::3], [(primer, 96), (other, 96)]*3)
        self.assertEqual([(k, m) for a, k, m in extra if a == 'context'],
                         [('full', 24), ('window', 512), ('essay0', 96)]*6)

    def test_replication_ignores_only_duration(self):
        from replica_report import compare_prefix
        row = dict(arm='context', key='window', n=8192, m=1, signature='a')
        step = (1, 2, 8192, 77, 3, 42, 4)

        def group(event):
            return iter([(row, [event], 0)])

        for i in range(len(step)):
            changed = (*step[:i], step[i]+1, *step[i+1:])
            if i == 3:
                self.assertEqual(compare_prefix(group(step), group(changed), 1), 1)
            else:
                with self.assertRaises(ValueError):
                    compare_prefix(group(step), group(changed), 1)
