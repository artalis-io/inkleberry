#!/usr/bin/env python3
"""Qualifier safety and source selection; not a substitute for real HS evidence."""
import asyncio
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ifn_gateway_qualifier', ROOT/'tools/qualify_gateway.py')
qualifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(qualifier)

SOURCE = '''
raise RuntimeError("top-level daemon entry must never run")
PROMPT_FIELDS = ("messages", "tools")
COUNT_TIMEOUT = 60.0
NONSTREAM_MAX = 4 * 1024 * 1024
NOT_LISTENING_RETRY_AFTER = 30
class Refusal(Exception): pass
def not_listening(alias=None): return Refusal(alias)
def dechunk(body): return body
async def read_to_end(reader, cap): return b""
async def count_prompt(port, alias, doc): return 42
'''


class Gateway(unittest.TestCase):
    def test_selected_definitions_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'gateway.py'; path.write_text(SOURCE)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            count, actual = qualifier.load_counter(path, digest)
            self.assertEqual(actual, digest)
            self.assertEqual(asyncio.run(count(8080, 'inkling-mini', {})), 42)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                qualifier.load_counter(path, '0'*64)

    def test_executable_constant_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'gateway.py'
            path.write_text(SOURCE.replace('COUNT_TIMEOUT = 60.0', 'COUNT_TIMEOUT = int("60")'))
            with self.assertRaisesRegex(ValueError, 'initializer'):
                qualifier.load_counter(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_missing_contract_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'gateway.py'; path.write_text('pass')
            with self.assertRaisesRegex(ValueError, 'layout'):
                qualifier.load_counter(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
