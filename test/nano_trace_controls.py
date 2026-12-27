# SPDX-License-Identifier: Apache-2.0
"""Optional NumPy negative controls. Never read or alter private captures."""
import contextlib
import io
import struct
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nano_state_rounding import evolve, nearest
from nano_logits import describe, rows

from nano_compare_device import PATTERN, Trace, compare, fields
from nano_trace_summary import summarize


class CaptureControls(unittest.TestCase):
    def test_decisions_and_arithmetic(self):
        offsets = {}
        size = 0
        for pos in range(2):
            for layer, field, count in fields(PATTERN, pos):
                offsets[f'{pos}.{layer}.{field}'] = size
                size += count*4
        self.assertEqual(size, 73601760)
        # Exact ties must choose lower IDs. Introduce independent faults
        # on both sides of the token boundary, including near-tie logits.
        data = bytearray(size)
        changes = {'0.0.conv': 1., '1.0.state': 3e-6, '0.5.weights': 3e-7,
                   '1.5.streams': 1., '1.5.selected': 1, '0.5.ids': 9,
                   '1.final.logits': 1e-8}
        for name, value in changes.items():
            skip = 4 if name.endswith('logits') else 0
            struct.pack_into('=I' if isinstance(value, int) else '=f', data,
                             offsets[name]+skip, value)
        device = Trace(data)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'failed'):
            compare(PATTERN, Trace(bytes(size)), device)
        self.assertEqual({k for k, v in device.results.items() if v['misses']},
                         set(changes) | {'1.top'})
        self.assertEqual(device.results['1.top']['misses'], 2)

    def test_weighted_summary(self):
        def row(n, error):
            return dict(count=n, max_abs=error, max_rel=error, mean_abs=error, misses=0)

        data = {'0.5.logits': row(3, 1), '1.5.logits': row(1, 3), '0.logits': row(2, 0)}
        totals = summarize(data)
        self.assertEqual(totals['gate']['mean_abs'], 1.5)
        self.assertEqual(totals['logits']['count'], 2)
        with self.assertRaises(ValueError):
            summarize({'0.logits': row(1, float('nan'))})

    def test_midpoint(self):
        with localcontext() as ctx:
            ctx.prec = 100
            step = Decimal(2)**-23
            half = 1+step/2
            tiny = Decimal(2)**-80
            for sign in (-1, 1):
                self.assertEqual(nearest(sign*half), sign)
                self.assertEqual(nearest(sign*(half+tiny)), sign*(1+2**-23))
                self.assertEqual(nearest(sign*(half-tiny)), sign)
                self.assertEqual(nearest(sign*(half+step)), sign*(1+2**-22))
            # Zero keys preserve the decayed bank even for nonzero targets.
            row = evolve([2., -4.], [[0., 0.]]*3, [1., 2., 3.], [0.]*3, 0., 0., 0.)
            self.assertEqual(list(map(nearest, row)), [1., -2.])

    def test_external_logits(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'logits'
            data = np.zeros((5, 262144), dtype='<f4')
            data[4, 10] = 1e-8
            data.tofile(path)
            trace = list(rows(path, raw=True))
            self.assertEqual(describe(trace[0], trace[0])['kl'], 0)
            result = describe(trace[0], trace[4])
            self.assertEqual(result['greedy'], [0, 10])
            self.assertEqual(result['overlap'], 9)
            self.assertEqual(result['ordered_matches'], 0)
            self.assertEqual(result['changed_zeros'], 1)
            trace[0][7] = np.inf
            with self.assertRaises(ValueError):
                describe(trace[0], trace[4])
            with path.open('ab') as stream:
                stream.write(b'x')
            with self.assertRaises(ValueError):
                list(rows(path, raw=True))

    def test_truncation(self):
        with self.assertRaises(ValueError):
            compare(PATTERN, Trace(b''), Trace(b''))


if __name__ == '__main__':
    unittest.main()
