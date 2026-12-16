"""Model-free coverage for the pinned Small GGUF layout probe."""

from io import BytesIO
import struct
import unittest

from inkling2_small_gguf import directory, source_block, unpack


class LayoutTest(unittest.TestCase):
    def test_gate_up_row_permutation(self):
        for row, expected in ((0, 0), (1, 2), (2303, 4606), (2304, 1), (4607, 4607)):
            b = row * 72 + 33
            self.assertEqual(source_block("gate_up", b, 4608), expected * 72 + 33)
            self.assertEqual(source_block("down", b, 2304), b)

    def test_signed_nibbles(self):
        sequential = bytes.fromhex("10 32 54 76 98 ba dc fe") * 4
        interleaved = bytes.fromhex("80 91 a2 b3 c4 d5 e6 f7") * 4
        expected = list(range(16)) * 4
        self.assertEqual(unpack(sequential, False), expected)
        self.assertEqual(unpack(interleaved, True), expected)
        with self.assertRaises(ValueError):
            unpack(sequential[:-1], False)

    def test_split_identity_and_alignment(self):
        def name(s):
            return struct.pack("<Q", len(s)) + s

        header = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 4)
                  + name(b"general.architecture") + struct.pack("<I", 8) + name(b"inkling2")
                  + name(b"split.no") + struct.pack("<IH", 2, 1)
                  + name(b"split.count") + struct.pack("<IH", 2, 9)
                  + name(b"split.tensors.count") + struct.pack("<Ii", 5, 1172)
                  + name(b"test") + struct.pack("<IQQQIQ", 3, 2304, 4608, 384, 40, 128))
        base, entries = directory(BytesIO(header), 2)
        self.assertEqual(base, (len(header) + 31) & ~31)
        self.assertEqual(entries["test"], ((2304, 4608, 384), 40, 128))
        with self.assertRaisesRegex(ValueError, "Wrong Small split"):
            directory(BytesIO(header), 3)
