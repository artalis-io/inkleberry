# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the Small HTTP qualification adapters."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from http_gateway import gateway
from http_refill import cancellation_ms


class Observation(unittest.TestCase):
    def test_disconnect_timing(self):
        def counters(count, ns):
            return {
                "ifn_http_disconnect_retirements_total": count,
                "ifn_http_disconnect_retirement_nanoseconds_total": ns,
            }

        before = counters(9, 1000000000)
        self.assertEqual(cancellation_ms(before, counters(10, 1025000000), 104), 25)
        for count, ns in (
            (9, 1025000000),
            (11, 1025000000),
            (10, 25),
            (10, 1110000000),
        ):
            with self.assertRaises(RuntimeError):
                cancellation_ms(before, counters(count, ns), 104)

    @patch.dict("os.environ", {"HS_ROOT": ""})
    def test_gateway_refuses_unrelocated_root(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(RuntimeError, "fixture root"),
            gateway(Path(tmp), []),
        ):
            self.fail("unexpected launch")


if __name__ == "__main__":
    unittest.main()
