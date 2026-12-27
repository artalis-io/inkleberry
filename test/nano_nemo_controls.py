# SPDX-License-Identifier: Apache-2.0
"""Optional CPU-only NeMo binding controls. No model or external code required."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from nano_connected import dynamic
from nano_gdp_factors import sweep
from nano_latent_rms import decimal_rms
from nano_mistral_first import exact_dot
from nano_mistral_boundaries import aggregate, serial_recurrence, weighted
from nano_nemo_blocks import methods, sdpa_inputs
from nano_nemo_gdp import chunk_states, restored_step
from nano_nemo_probe import native_layout
from nano_nemo_compare import route_deltas, router_details
from nano_nemo_text import fp4, fp8, intervene_query, intervene_qkv
from nano_nemo_text import experts, serial_convolution, serial_linear
from nano_real import mxfp4


class Controls(unittest.TestCase):
    def test_latent_rms(self):
        for precision in (60, 100):
            row = [0., -2., 2., 0.]
            np.testing.assert_array_equal(decimal_rms(row, [1., 1., 2., 1.], precision),
                                          [0., -1.4140625, 2.828125, 0.])
            np.testing.assert_array_equal(decimal_rms([0., 0.], [1., 1.], precision), [0., 0.])
            with self.assertRaises(ValueError):
                decimal_rms(row, [1.], precision)

    def test_chunk_restoration(self):
        # A running sum has an exact closed form and exposes state resets.
        q = torch.arange(1, 27).reshape(1, 26, 1, 1).float()
        keys = torch.ones(1, 78, 1, 1)
        log = torch.zeros(1, 26, 1)
        beta = torch.ones(1, 78, 1)

        def step(x, k, v, rate, b, offsets, state):
            n = x.shape[1]
            self.assertEqual((k.shape[1], v.shape[1], rate.shape[1], b.shape[1]),
                             (3*n, 3*n, n, 3*n))
            out = x.cumsum(1)
            if state is not None:
                out += state
            return out, out[:, -1:].clone()

        ref = {'gated_delta_product_loop': lambda x, *args: x*(x+1)/2, '_loop_with_state': step}
        result, states = chunk_states(ref, q, keys, keys, log, beta)
        self.assertEqual(states[-1].item(), 351)
        self.assertEqual(result[0, 22].item(), 276)

        def corrupt(*args):
            out, bank = step(*args)
            if out.shape[1] > 1:
                bank += 1
            return out, bank

        ref['_loop_with_state'] = corrupt
        with self.assertRaisesRegex(ValueError, 'state changed at boundary 3'):
            chunk_states(ref, q, keys, keys, log, beta)
        ref['_loop_with_state'] = lambda *args: step(*args[:-1], None)
        with self.assertRaisesRegex(ValueError, 'output changed'):
            chunk_states(ref, q, keys, keys, log, beta)

    def test_gdp_factor_endpoints(self):
        # Three orthogonal writes per step. Only the second key has a signal.
        keys = np.tile(np.eye(3, dtype=np.float32)[None, :, None], (2, 1, 1, 1))
        v = np.zeros((2, 3, 1, 1), dtype=np.float32)
        v[:, 1, 0, 0] = [4, 2]
        rate = np.ones((2, 1), dtype=np.float32)
        beta = np.full((2, 3, 1), .5, dtype=np.float32)
        native = np.zeros((2, 1, 1, 3), dtype=np.float32)
        native[:, 0, 0, 1] = [2, 2]
        other = native.copy()
        other[:, 0, 0, 1] = [1, 0.875]
        args = (keys, keys), v, (rate, rate/2), (beta, beta/2)
        local = other.copy()
        local[1, 0, 0, 1] = 1.25
        reports = sweep(*args, native, other, native.astype(np.float64), local)
        self.assertEqual(reports[0][0], (0, 0., 0.))
        self.assertEqual(reports[4][0][:2], (1, .5))
        self.assertEqual(reports[8][0][:2], (2, 1.))
        self.assertEqual(reports[15][0][:2], (2, 1.125))
        self.assertEqual(reports[15][1][:2], (2, 1.))
        with self.assertRaises(AssertionError):
            sweep(*args, native, native, native, local)
        with self.assertRaises(AssertionError):
            sweep(*args, other, other, native, local)

    def test_native_history_step(self):
        q = torch.ones(1, 3, 1, 2)
        k = torch.arange(18).reshape(1, 9, 1, 2)
        v = torch.arange(27).reshape(1, 9, 1, 3)
        beta = torch.arange(9).reshape(1, 9, 1)
        log = torch.arange(3).reshape(1, 3, 1)
        rows = [dict(state=np.arange(6, dtype=np.float32)+i*100) for i in range(3)]

        def step(x, keys, values, rate, b, offsets, state):
            t = int(rate.item())
            self.assertEqual(keys.flatten().tolist(), list(range(6*t, 6*t+6)))
            self.assertEqual(values.flatten().tolist(), list(range(9*t, 9*t+9)))
            self.assertEqual(b.flatten().tolist(), list(range(3*t, 3*t+3)))
            if t:
                self.assertEqual(state.shape, (1, 1, 3, 2))
                self.assertEqual(state[0, 0, 1, 0].item(), (t-1)*100+2)
                state.zero_()
            else:
                self.assertIsNone(state)
            return x, state

        ref = {'_loop_with_state': step}
        for t in (0, 2, 1):
            restored_step(ref, q, k, v, log, beta, t, rows)
        self.assertEqual(rows[1]['state'][2], 102)
        rows[1]['state'][2] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            restored_step(ref, q, k, v, log, beta, 2, rows)
        with self.assertRaisesRegex(ValueError, 'position'):
            restored_step(ref, q, k, v, log, beta, 3, rows)

    def test_serial_recurrence(self):
        q = torch.ones(1, 2, 1, 1).bfloat16()
        k = torch.ones(1, 6, 1, 1).bfloat16()
        v = torch.tensor([2., 4., 8., 99., 99., 99.]).reshape_as(k).bfloat16()
        beta = torch.tensor([1., .5, .5, 0., 0., 0.]).view(1, 6, 1)
        decay = torch.tensor([0., -np.log(2.)]).view(1, 2, 1).float()
        for _ in range(2):
            out = serial_recurrence(q, k, v, decay, beta, None)
            self.assertEqual(out.flatten().tolist(), [5.5, 2.75])
        with self.assertRaises(ValueError):
            serial_recurrence(q, k, v, decay, beta[:, :-1], None)
        with self.assertRaises(ValueError):
            serial_recurrence(q, k, v, decay, beta, [0, 2])

    def test_projection_rounding(self):
        for sign in (-1, 1):
            # Two ties with opposite parity and a tiny increment invisible in FP64.
            for base, extra, expected in ((128, 0, 128), (129, 0, 130), (128, 2**-90, 129)):
                _, value = exact_dot([base, 0.5, extra], [sign]*3)
                self.assertEqual(value, sign*expected)
        self.assertEqual(exact_dot([2**-133], [0.5]), (2**-134, 0))
        self.assertEqual(exact_dot([2**90, 1, -2**90], [1]*3), (1, 1))

    def test_intervention(self):
        obj = SimpleNamespace(widths=(2, 474, 1, 1), conv_blocks=(2, 3, 469),
                              in_proj=lambda x: torch.zeros(1, 2, 478, dtype=torch.bfloat16))
        intervene_query(obj, torch.tensor([2., 3.]))
        x = torch.tensor([[[1., 4.], [3., 1.]]])
        y = obj.in_proj(x)
        self.assertEqual(y.nonzero().tolist(), [[0, 0, 475]])
        self.assertEqual(y[0, 0, 475].item(), 14)
        with self.assertRaises(ValueError):
            obj.in_proj(x*0)

    def test_qkv_intervention(self):
        weight = torch.ones(516, 3).bfloat16()
        weight[513, 1] = 2
        def original(x, weight):
            return torch.full((*x.shape[:2], len(weight)), 7., dtype=x.dtype)
        obj = SimpleNamespace(widths=(1, 513, 1, 1),
                              in_proj=partial(original, weight=weight))
        intervene_qkv(obj)
        x = torch.tensor([[[2**30, 1, -2**30], [0, 3, 0]]], dtype=torch.bfloat16)
        y = obj.in_proj(x)
        self.assertEqual(y[0, 0, 1:514].count_nonzero(), 0)
        self.assertEqual(y[0, 1, 512:].tolist(), [3, 6, 7, 7])
        self.assertEqual(y[0, :, 0].tolist(), [7, 7])

    def test_serial(self):
        x = torch.tensor([[[2**30, 1, -2**30], [0, 3, 0]]], dtype=torch.bfloat16)
        y = serial_linear(x, torch.ones((1, 3), dtype=x.dtype))
        self.assertEqual(y.flatten().tolist(), [0., 3.])
        flat = serial_linear(x[0], torch.ones((1, 3), dtype=x.dtype))
        self.assertTrue(torch.equal(y[0], flat))
        with self.assertRaises(ValueError):
            serial_linear(x.expand(2, -1, -1), torch.ones(1, 3))
        with self.assertRaises(ValueError):
            serial_linear(x, torch.ones(3, 2))
        taps = torch.tensor([[[1., 2., 3., 4.]]])
        obj = SimpleNamespace(conv1d=partial(torch.nn.functional.conv1d, weight=taps),
                              conv_blocks=(1,))
        x = torch.tensor([1., 2., 0., 0., -1.]).bfloat16().view(1, 5, 1)
        result, = serial_convolution(obj, x, None)
        expected = torch.nn.functional.silu(torch.tensor([4., 11., 8., 5., -2.]))
        self.assertTrue(torch.equal(result.flatten(), expected.bfloat16()))

    def test_householder(self):
        # Distinguish all three update rows and both ends of the head axis.
        triples = torch.arange(72).reshape(1, 1, 72)
        values = triples+100
        q = torch.tensor([[[999]]])
        result = native_layout(values, triples, q).flatten()
        self.assertEqual(result[:7].tolist(), [999, 0, 24, 48, 1, 25, 49])
        self.assertEqual(result[-3:].tolist(), [123, 147, 171])

    def test_expert(self):
        data = {'x.weight': np.arange(256, dtype=np.uint8).reshape(4, 64),
                'x.weight_scale': np.arange(119, 135, dtype=np.uint8).reshape(4, 4)}
        def get(name):
            return torch.from_numpy(data[name])
        expected = mxfp4(data.__getitem__, 'x')
        actual = fp4(get, 'x').float().numpy()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
        data['x.weight_scale'][0, 0] = 255
        with self.assertRaises(ValueError):
            fp4(get, 'x')

    def test_fp8(self):
        x = torch.linspace(-448, 448, 1024).bfloat16().reshape(2, 512)
        x[0, :32] = 0
        np.testing.assert_array_equal(fp8(x).float().numpy(), dynamic(x.float().numpy()))
        with self.assertRaises(ValueError):
            fp8(x, torch.zeros((2, 16)))

    def test_routes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'routes'
            data = np.tile(np.arange(10, dtype='<i4'), (140, 1))
            source = {(i//28, i%28): {'ids': row.copy()} for i, row in enumerate(data)}
            data[1, :2] = [1, 0]
            data[2, -1] = 511
            data.tofile(path)
            rows = list(route_deltas(path, source))
            self.assertEqual((rows[1]['slots'], rows[1]['lost']), (2, []))
            self.assertEqual((rows[2]['lost'], rows[2]['gained']), ([9], [511]))
            data[2, -1] = 1
            data.tofile(path)
            with self.assertRaises(ValueError):
                list(route_deltas(path, source))
            data[:-1].tofile(path)
            with self.assertRaises(ValueError):
                list(route_deltas(path, source))

    def test_serial_route(self):
        def read(name):
            if name == 'gate.weight':
                return torch.tensor([[1., 1., 1.]]*512).bfloat16()
            if name == 'router_biases':
                return torch.zeros(512)
            return torch.eye(3).bfloat16()
        routes = []
        ref = SimpleNamespace(serial_route=True, router_detail=True,
                              Nemotron4MoE_forward=lambda obj: obj)
        obj = experts(ref, read, routes, True)()
        x = torch.tensor([[2**30, 1, -2**30], [0, 3, 0]], dtype=torch.bfloat16)
        weights, ids, _ = obj.gate(x, None, None)
        self.assertTrue(torch.equal(obj.fc2_latent_proj(obj.fc1_latent_proj(x)), x))
        self.assertEqual(ids[0].tolist(), list(range(10)))
        self.assertEqual(routes[0][1].shape, (2, 1034))
        self.assertEqual(routes[0][1][:, 0].tolist(), [0., 3.])
        self.assertTrue(torch.equal(routes[0][1][:, -10:], weights))

    def test_router_details(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = np.tile(np.arange(10, dtype='<i4'), (140, 1))
            rows = np.zeros((140, 1034), dtype='<f4')
            rows[:, -10:] = np.arange(10)/16
            source = {(i//28, i%28): dict(ids=seq.copy(), gate=row[:512].copy(),
                                           weights=row[-10:].copy())
                      for i, (seq, row) in enumerate(zip(ids, rows, strict=True))}
            ids[0, :2] = [1, 0]
            rows[0, -10:-8] = [1/16, 0]
            rows[1, 10] = 1
            rows[1, -1] += 0.125
            ids.tofile(root/'routes.i32')
            rows.tofile(root/'router.f32')
            routes = list(route_deltas(root/'routes.i32', source))
            router_details(root, source, routes)
            self.assertEqual(routes[0]['weight_error'], 0)
            self.assertEqual(routes[0]['reference']['margin'], 0)
            self.assertLess(routes[1]['reference']['margin'], 0)
            self.assertEqual(routes[1]['logit_error'], 1)
            self.assertEqual(routes[1]['weight_error'], 0.125)
            for value in (1, np.nan):
                rows[28, 512] = value
                rows.tofile(root/'router.f32')
                with self.assertRaises(ValueError):
                    router_details(root, source, routes)
            rows[:-1].tofile(root/'router.f32')
            with self.assertRaises(ValueError):
                router_details(root, source, routes)

    def test_expert_weight_boundary(self):
        def unit(t):
            return t, torch.full((*t.shape[:-1], 1), 127, dtype=torch.uint8)
        x = torch.ones(1, 32)
        # Exact identity quantizer leaves the arithmetic placement observable.
        gain = torch.tensor([[0.3125]])
        actual = weighted(unit, x, gain, torch.eye(32), torch.eye(32))
        expected = (16*torch.tanh(x/16)).square()
        self.assertTrue(torch.equal(actual, (expected*gain).bfloat16()))
        self.assertFalse(torch.equal(actual, (expected*gain.square()).bfloat16()))
        rows = torch.zeros(1, 10, 2, dtype=torch.bfloat16)
        rows[:, 0] = 1.
        rows[:, 1:3] = 2.**-8
        self.assertTrue(torch.equal(aggregate(rows), rows[:, 0]))
        self.assertFalse(torch.equal(aggregate(rows), rows.float().sum(1).bfloat16()))

    def test_scope(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'gdp.py').write_text('raise RuntimeError()')
            with self.assertRaisesRegex(ValueError, 'unreviewed'):
                methods(path)
        dummy = torch.zeros(1, 2049, 1, 1)
        with self.assertRaises(ValueError):
            sdpa_inputs(dummy, dummy, dummy, None, 'sdpa')


if __name__ == '__main__':
    unittest.main()
