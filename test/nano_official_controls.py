# SPDX-License-Identifier: Apache-2.0
"""CPU-only hook checks for the optional external reference capture."""
import unittest

import numpy as np
import torch

from nano_official_capture import TOKENS, collect, collect_blocks, install, install_blocks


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

    def test_block_sequence_and_snapshot(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(40))
        model.model.layers = layers
        self.assertEqual(install_blocks(model), 40)
        row = torch.zeros((1, 9216), dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            layers[1]((row, None))
        with self.assertRaises(ValueError):
            layers[0]((row.float(), None))
        with self.assertRaises(ValueError):
            layers[0]((row+float('nan'), None))
        for index in range(200):
            row.fill_(index)
            self.assertIs(layers[index % 40]((row, None))[0], row)
        data = np.frombuffer(collect_blocks(model), '<f4').reshape(200, 9216)
        np.testing.assert_array_equal(data[:, 0], np.arange(200))
        for layer in layers:
            self.assertIs(layer(row), row)
        install_blocks(model)
        with self.assertRaises(ValueError):
            collect_blocks(model)
        self.assertIs(layers[0](row), row)

    def test_conversation_eos_and_last_block(self):
        from nano_real import TURN_TOKENS
        model = torch.nn.Module()
        model.logits_processor = torch.nn.Identity()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(40))
        install(model, tokens=TURN_TOKENS)
        install_blocks(model, positions=len(TURN_TOKENS))
        logits = torch.zeros(1, 262144)
        hidden = torch.zeros(1, 9216, dtype=torch.bfloat16)
        for t, token in enumerate((*TURN_TOKENS[1:], 77)):
            for layer in model.model.layers:
                layer((hidden.fill_(t), None))
            logits[0, 77] = t+1
            self.assertEqual(int(model.logits_processor(logits).argmax()), token)
        with self.assertRaises(ValueError):
            model.logits_processor(logits)
        with self.assertRaises(ValueError):
            model.model.layers[0]((hidden, None))
        raw = np.frombuffer(collect(model), '<f4').reshape(26, 262144)
        np.testing.assert_array_equal(raw[:, 77], np.arange(1, 27))
        residual = np.frombuffer(collect_blocks(model), '<f4').reshape(26, 40, 9216)
        np.testing.assert_array_equal(residual[:, -1, 0], np.arange(26))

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
