# SPDX-License-Identifier: Apache-2.0
"""Independent raw section checks for S-V17."""
import unittest

from vision_channels import END, EOS, MODEL, TEXT, THINK, sections


class Channels(unittest.TestCase):
    def test_two_text_sections_are_not_thinking(self):
        parts, complete = sections([MODEL, TEXT, 3, END, MODEL, TEXT, 4, END, EOS])
        self.assertTrue(complete)
        self.assertEqual(parts, [(TEXT, [3]), (TEXT, [4])])

    def test_limit_has_no_final_answer(self):
        parts, complete = sections([MODEL, THINK, 1, END, MODEL, TEXT, 2])
        self.assertFalse(complete)
        self.assertEqual(parts, [(THINK, [1]), (TEXT, [2])])

    def test_bad_boundaries(self):
        for ids in ([], [EOS], [MODEL], [MODEL, TEXT, EOS], [MODEL, TEXT, -1],
                    [MODEL, TEXT, END, EOS, 1], [MODEL, TEXT, 1, MODEL, THINK]):
            with self.assertRaises(ValueError):
                sections(ids)
