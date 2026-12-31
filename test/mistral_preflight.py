# SPDX-License-Identifier: Apache-2.0
"""Offline Nano preflight regressions using synthetic payloads only."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import mistral_inventory as check


def identity(data):
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


class Preflight(unittest.TestCase):
    def test_schedule(self):
        roles = check.layout()
        self.assertEqual(len(roles), 60861)
        self.assertIn('layers.1.ffn.ffn.w1.weight', roles)
        self.assertNotIn('layers.0.ffn.ffn.w1.weight', roles)
        self.assertIn('layers.5.attention.indexer.wk.weight', roles)
        self.assertEqual(roles['layers.5.experts.511.w1.weight_scale'], ('U8', (4096, 24)))
        self.assertNotIn('layers.6.gate.weight', roles)
        self.assertEqual(roles['layers.7.attention.wk.weight'], ('BF16', (9216, 3072)))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.shard = self.root/'test.safetensors'
        self.pins = self.root/'pins.json'
        self.header = dict(x=dict(dtype='U8', shape=[2, 4], data_offsets=[0, 8]))
        self.write_fixture()

    def write_fixture(self, owner='test.safetensors'):
        index = self.root/'consolidated.safetensors.index.json'
        data = json.dumps(dict(metadata=dict(total_size=8), weight_map=dict(x=owner))).encode()
        index.write_bytes(data)
        raw = json.dumps(self.header).encode()
        prefix = len(raw).to_bytes(8, 'little')+raw
        self.shard.with_suffix('.safetensors.header').write_bytes(prefix)
        payload = prefix+b'12345678'
        self.shard.write_bytes(payload)
        files = {index.name: identity(data), self.shard.name: dict(
            **identity(payload), header_bytes=len(prefix), header_sha256=identity(prefix)['sha256'])}
        self.pins.write_text(json.dumps(dict(files=files, revision='fixture')))

    def verify(self, full=True, **kwargs):
        with patch.object(check, 'PINS', self.pins), patch.object(
                check, 'layout', return_value={'x': ('U8', (2, 4))}):
            return check.inventory(self.root, full, **kwargs)

    def test_locations_only_after_verification(self):
        locations = {}
        with self.assertRaises(ValueError):
            self.verify(False, locations=locations)
        self.verify(locations=locations)
        self.assertEqual(locations['x'], (self.shard.name, self.shard.stat().st_size-8, 'U8', (2, 4)))
        locations.clear()
        self.shard.write_bytes(self.shard.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.verify(locations=locations)
        self.assertFalse(locations)

    def test_payload_identity(self):
        self.assertTrue(self.verify()['full_shards_verified'])
        original = self.shard.read_bytes()
        for data in (original[:-1], original+b'0', original[:-1]+b'0', b'0'+original[1:]):
            self.shard.write_bytes(data)
            with self.assertRaises(ValueError):
                self.verify()
            self.assertFalse(self.verify(False)['full_shards_verified'])

    def test_pinned_but_incompatible(self):
        self.write_fixture('other.safetensors')
        with self.assertRaisesRegex(ValueError, 'misplaced'):
            self.verify()
        for change in (dict(shape=[4, 2]), dict(shape=[2.0, 4]),
                       dict(dtype='BF16'), dict(data_offsets=[1, 9])):
            self.header['x'] = dict(dtype='U8', shape=[2, 4], data_offsets=[0, 8])
            self.header['x'].update(change)
            self.write_fixture()
            with self.assertRaisesRegex(ValueError, 'unexpected role|extent'):
                self.verify()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            json.loads('{"x":1,"x":2}', object_pairs_hook=check.unique)


if __name__ == '__main__':
    unittest.main()
