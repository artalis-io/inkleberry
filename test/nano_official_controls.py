# SPDX-License-Identifier: Apache-2.0
"""CPU-only hook checks for the optional external reference capture."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from nano_official_capture import (TOKENS, collect, collect_blocks, collect_routes, install,
                                   install_blocks, install_routes, pack_routes)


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

    def test_literal_without_bos(self):
        from nano_real import LITERAL_TOKENS
        # Independently encoded with Mistral Common v15 (no BOS or EOS).
        self.assertEqual(LITERAL_TOKENS, (2599, 9056, 1398, 10188, 1460))
        model = torch.nn.Module()
        model.logits_processor = torch.nn.Identity()
        install(model, tokens=LITERAL_TOKENS)
        logits = torch.zeros(1, 262144, dtype=torch.bfloat16)
        for pos, expected in enumerate((9056, 1398, 10188, 1460, 13125)):
            logits[0, 13125] = pos + 1
            self.assertEqual(int(model.logits_processor(logits).argmax()), expected)
        raw = np.frombuffer(collect(model), '<f4').reshape(5, 262144)
        np.testing.assert_array_equal(raw[:, 13125], np.arange(1, 6))
        self.assertEqual(np.count_nonzero(raw), 5)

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

    def test_logical_expert_capture(self):
        class Router:
            capture_fn = None

            def set_capture_fn(self, callback):
                self.capture_fn = callback

        blocks = tuple(range(3, 31))
        layers = [SimpleNamespace(mlp=SimpleNamespace(
            gate=torch.nn.Identity(), router_biases=torch.zeros(512),
            experts=SimpleNamespace(router=Router()))) for _ in range(40)]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        first, second = [layers[i].mlp for i in blocks[:2]]
        second.experts.router.set_capture_fn(print)
        with self.assertRaises(RuntimeError):
            install_routes(model, positions=1, blocks=blocks)
        self.assertIsNone(first.experts.router.capture_fn)
        self.assertIs(second.experts.router.capture_fn, print)
        second.experts.router.set_capture_fn(None)
        self.assertEqual(install_routes(model, positions=1, blocks=blocks), 28)
        logits = torch.zeros(1, 512)
        ids = torch.arange(10).reshape(1, 10)
        with self.assertRaises(ValueError):
            second.gate((logits, None))
        with self.assertRaises(ValueError):
            first.experts.router.capture_fn(ids)
        first.gate((logits, None))
        with self.assertRaises(ValueError):
            second.experts.router.capture_fn(ids)
        first.experts.router.capture_fn(ids)
        logits.fill_(3)
        ids.fill_(17)
        saved = model._ifn_routes[0][0]
        self.assertEqual(float(saved[0].sum()), 0)
        self.assertEqual(int(saved[2].sum()), 45)
        with self.assertRaises(ValueError):
            collect_routes(model)
        for i in blocks:
            self.assertIsNone(layers[i].mlp.experts.router.capture_fn)
            self.assertIs(layers[i].mlp.gate(ids), ids)

    def test_replay_requires_actual_order(self):
        logits = torch.arange(512, dtype=torch.float32).reshape(1, 512)
        bias = torch.ones(512)
        ids = torch.arange(10).reshape(1, 10)
        weights = torch.full((1, 10), 0.316)

        def select(x, b, count, scale, space):
            self.assertEqual((count, scale, space), (10, 3.16, 'score'))
            return weights, ids.int()

        choices, detail = pack_routes([(logits, bias, ids)], select, 'cpu')
        np.testing.assert_array_equal(np.frombuffer(choices, '<i4'), np.arange(10))
        np.testing.assert_array_equal(np.frombuffer(detail, '<f4'),
                                      torch.cat((logits[0], bias, weights[0])).numpy())
        for wrong in (ids.flip(1), ids+1, ids*0, ids-1, ids+503):
            with self.assertRaises(ValueError):
                pack_routes([(logits, bias, wrong)], select, 'cpu')
        weights[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            pack_routes([(logits, bias, ids)], select, 'cpu')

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
