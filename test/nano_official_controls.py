# SPDX-License-Identifier: Apache-2.0
"""CPU-only hook checks for the optional external reference capture."""
import unittest

import numpy as np
import torch

from nano_official_capture import TOKENS, collect, install


class CaptureTest(unittest.TestCase):
    def test_forced_choices_preserve_real_logits(self):
        for wrapper in (False, True):
            model = torch.nn.Module()
            decoder = model
            if wrapper:
                model.language_model = decoder = torch.nn.Module()
            decoder.logits_processor = torch.nn.Identity()
            install(model)
            row = torch.arange(262144, dtype=torch.float32).reshape(1, -1)
            for i, choice in enumerate((*TOKENS[1:], 262143)):
                out = decoder.logits_processor(row+i)
                self.assertEqual(int(out.argmax()), choice)
            data = np.frombuffer(collect(model), '<f4').reshape(5, -1)
            for i in range(5):
                np.testing.assert_array_equal(data[i], row.numpy()[0]+i)
            self.assertIs(decoder.logits_processor(row), row)

    def test_incomplete(self):
        model = torch.nn.Module()
        model.logits_processor = torch.nn.Identity()
        install(model)
        with self.assertRaises(ValueError):
            model.logits_processor(torch.zeros(2, 262144))
        with self.assertRaises(ValueError):
            model.logits_processor(torch.full((1, 262144), float('nan')))
        with self.assertRaises(ValueError):
            collect(model)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
