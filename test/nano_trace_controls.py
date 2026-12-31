# SPDX-License-Identifier: Apache-2.0
"""Optional NumPy negative controls. Never read or alter private captures."""
import contextlib
import io
import struct
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nano_mx_accuracy import exact_rows, boundary, summarize as mx_summary
from nano_projection_origin import check as origin_check
from nano_mx_reduction import experts as mx4_experts
from nano_mx_reduction import projection as mx8_projection, reductions as mx8_reductions
from nano_head_precision import rounded_head
from nano_gdp_packed import isolate_first, packed_rows
from nano_bf16_reduction import evaluate, isolate, replay_head, replay_projection
from nano_connected import norm, pairwise_norm, weight_route
from nano_gate_intervention import first_gate
from nano_sum_intervention import SingleSum
from nano_route_intervention import first_route, fixed_route, verified
from nano_gate_rounding import bracket, gate_value
from nano_mistral_ops import aggregate, packed_sum
from nano_state_rounding import decimal_readout, evolve, nearest, nearest_bf16, scan_carry, serial_update
from nano_profile_delta import compare as compare_profiles, decisions, route, vector_gate
from nano_ordered import device_profile, dot, ordered_read, tree128
from nano_gdp_reductions import variants
from nano_gdp_precision import positions
from nano_gdp_math import variants as math_variants
from nano_ordered import device_math
from nano_literal_writer import compare_write, exact_writer
from nano_logits import block_deltas, describe, rows

from nano_compare_device import PATTERN, Trace, compare, fields
from nano_nemo_compare import report as compare_mixed
from nano_trace_summary import summarize
from nano_route_rounding import analyze, normalize, order_crossings, reductions
from nano_route_rounding import reference as weighted_reference, verified_original


class CaptureControls(unittest.TestCase):
    def test_gdp_cross(self):
        origin_check()

    def test_exact_mx_bins(self):
        # Exhaust the admitted width at both exponent extremes and cancel
        # across bins. Compare with decimal arithmetic in the opposite order.
        rng = np.random.default_rng(907)
        x = np.ones(12288)
        w = np.ldexp(rng.integers(-127, 128, (4, len(x))).astype(float),
                     rng.integers(-149, 120, (4, len(x))))
        w[0] = np.finfo(np.float32).max
        w[1] = -2.**-149
        w[2, ::2] = -w[2, 1::2]
        with localcontext() as ctx:
            ctx.prec = 400
            reference = [sum(map(Decimal.from_float, row[::-1])) for row in w]
        self.assertEqual(list(exact_rows(w, x)), reference)
        with self.assertRaises(ValueError):
            list(exact_rows(w, x[:-1]))
        with self.assertRaises(ValueError):
            list(exact_rows(np.array([[2.**-149]]), np.array([0.5])))

    def test_mx_midpoint_double_rounding(self):
        # Binary64 and FP32 both lose the tiny positive offset.
        values = list(exact_rows(np.array([[1., 2.**-8, 2.**-100]]), np.ones(3)))
        self.assertGreater(boundary(values[0]), 0)
        result = mx_summary(values, np.array([[1.], [1.0078125]]))
        self.assertEqual((result['ties'], result['near_crossed']), (0, 1))
        self.assertEqual((result['ordered']['misses'], result['vector']['misses']), (1, 0))

    def test_residual_writer_rounding(self):
        def read(key):
            self.assertIn(key, ('attention_connection.writer.write_logit',
                                'attention_connection.writer.discount.retention_logit'))
            return np.array([-4.46875 if 'retention' in key else 4.25])

        # Two profiles straddle a BF16 midpoint with identical BF16 operands.
        source = np.array([[-0.76953125]])
        update = np.array([0.341796875])
        with contextlib.redirect_stdout(io.StringIO()):
            ordered, wide = compare_write(read, 'attention', source, update)
        self.assertEqual(ordered.item(), -0.0194091796875)
        self.assertEqual(wide.item(), -0.01953125)
        self.assertEqual(exact_writer(source.item(), update.item(), 4.25, -4.46875),
                         ordered.item())
        # Zero logits give exact multipliers of 0.95 and 1 respectively.
        self.assertEqual(exact_writer(20, -18, 0, 0), 1)
        self.assertEqual(exact_writer(-20, 18, 0, 0), -1)

    def test_reduction_masks(self):
        conv = np.random.default_rng(42).standard_normal(16896).astype(np.float32)
        params = {'_beta': np.zeros(72), '_decay': np.zeros(24), 'o_gate': np.ones(1536),
                  'decay.dt_bias': np.zeros(24), 'decay.A_log': np.zeros(24),
                  'o_norm.weight': np.ones(1536)}
        get = lambda name: params[name].astype(np.float32)
        controls = [SimpleNamespace(), SimpleNamespace()]
        banks = [SimpleNamespace() for _ in range(4)]
        for _ in range(2):
            serial, tree = [device_profile().gated(conv, get, get, bank, contraction=op)[0]
                            for bank, op in zip(controls, (dot, tree128))]
            row = dict(conv=conv, state=serial.ravel())
            reads = variants(row, get, get, banks)
            np.testing.assert_array_equal(reads[0], ordered_read(row))
            np.testing.assert_array_equal(banks[3].scalar, tree)
            np.testing.assert_array_equal(reads[15], ordered_read(dict(conv=conv, state=tree), tree128))
        row['state'] = np.zeros_like(row['state'])
        with self.assertRaises(AssertionError):
            variants(row, get, get, banks)

    def test_route_normalization(self):
        logits = np.zeros(10, dtype=np.float32)
        values = np.ones(10, dtype=np.float32)
        self.assertEqual(weighted_reference(logits, values, 80), 3.15625)
        self.assertEqual(weighted_reference(logits, np.arange(-4.5, 5), 80), 0.)
        scores = normalize(logits)
        np.testing.assert_array_equal(scores[1], np.full(10, .316, dtype=np.float32))
        row = dict(gate=logits, ids=np.arange(10), weights=scores[1],
                   individual=np.ones(7680, dtype=np.float32), sum=np.full(768, 3.15625))
        self.assertEqual(analyze(row, 1)[1], [0, 0, 0])
        for key in ('weights', 'sum', 'individual'):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                analyze({**row, key: row[key]+1}, 1)
        with self.assertRaises(ValueError):
            normalize(np.full(10, np.nan))

    def test_expert_accumulation(self):
        w = np.ones(10, dtype=np.float32)
        x = np.zeros(10, dtype=np.float32)
        # Exact sum is just above a BF16 midpoint. Serial FP32 loses the tail.
        x[:3] = [1, 2**-8, 2**-26]
        self.assertEqual(reductions(w, x), (1+2**-7, 1+2**-7, 1))
        # The low product bit disappears before cancellation.
        w[0] += 2**-23
        x[:3] = [1+2**-7, -1-2**-7, -2**-23]
        self.assertEqual(reductions(w, x), (2**-30, 0, 0))
        with self.assertRaises(ValueError):
            reductions(w[:-1], x)

    def test_single_expert_sum(self):
        z = np.arange(10, dtype=np.float32)
        values = np.zeros((10, 768), dtype=np.float32)
        values[:, 5] = [52, 25, -63, -20, -100, 59, 60, -12, 63, -41]
        total = np.zeros(768)
        total[5] = -0.005218505859375
        key = (0, 7)
        row = dict(gate=z, ids=np.arange(10), weights=normalize(z)[0],
                   individual=values, sum=total)
        change = SingleSum({key: row})
        self.assertIs(change((1, 7), total), total)
        with self.assertRaises(AssertionError):
            change(key, total+1)
        result = change(key, total)
        np.testing.assert_array_equal(np.flatnonzero(result != total), [5])
        self.assertEqual(result[5], -0.0052490234375)
        restored = verified_original(dict(row, sum=result), row, 5, change.corrected)
        np.testing.assert_array_equal(restored['sum'], total)
        extra = result.copy()
        extra[7] = 1.
        for bad in (total, extra):
            with self.assertRaises(AssertionError):
                verified_original(dict(row, sum=bad), row, 5, change.corrected)
        with self.assertRaises(ValueError):
            change(key, total)
        with self.assertRaises(ValueError):
            SingleSum({key: dict(row, individual=values*0, sum=total*0)})

    def test_order_crossings(self):
        z = np.zeros(512, dtype=np.float32)
        values = np.zeros((10, 768), dtype=np.float32)
        values[:3, 0] = [2**26, 1, -2**26]
        weights = np.full(10, .316, dtype=np.float32)
        a = dict(gate=z, ids=np.arange(10), weights=weights, individual=values, sum=np.zeros(768))
        indices = np.array([0, 2, 1, *range(3, 10)])
        b = dict(a, ids=indices, individual=values[indices], sum=np.zeros(768))
        b['sum'][0] = .31640625
        np.testing.assert_array_equal(order_crossings(a, b)[:, :, 0],
                                      [[0, 0], [.31640625, .31640625]])
        for key in ('gate', 'ids', 'weights', 'individual', 'sum'):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                order_crossings(a, {**b, key: b[key]+1})

    def test_crossed_trace_identity(self):
        with patch('nano_route_intervention.capture', return_value=({}, 'bad')):
            for wide in (False, True):
                with self.assertRaises(ValueError):
                    verified('trace', wide)

    def test_first_substitution(self):
        z = np.zeros(512)
        args = (z, z, device_profile())
        row = dict(ids=np.arange(10), gate=z)
        base = {i: row for i in range(3)}
        donor = {0: dict(ids=row['ids'][::-1]), 1: dict(ids=np.arange(1, 11)),
                 2: dict(ids=np.arange(2, 12))}
        select = first_route(base, donor)
        self.assertIsNone(select(0, *args))
        np.testing.assert_array_equal(select(1, *args), np.arange(1, 11))
        self.assertIsNone(select(2, *args))
        with self.assertRaises(AssertionError):
            select(1, z+1, z, device_profile())
        with self.assertRaises(ValueError):
            first_route(base, base)
        with self.assertRaises(ValueError):
            first_route(base, {**donor, 1: donor[2]})

    def test_fixed_route(self):
        key = (0, 7)
        ids = np.arange(10, dtype=np.int64)[::-1]
        base = {key: dict(ids=ids)}
        bias = np.zeros(512)
        bias[8] = .25
        bias[100] = 1.
        logits = np.zeros(512)
        logits[7] = 1.e-8  # tie in FP32
        args = (key, logits, bias, device_profile())
        np.testing.assert_array_equal(fixed_route(base, 'membership')(*args),
                                      [8, 0, 1, 2, 3, 4, 5, 6, 7, 9])
        np.testing.assert_array_equal(fixed_route(base, 'order')(*args), ids)
        for invalid in (-1, 512, 0):
            ids[0] = invalid
            with self.assertRaises(ValueError):
                fixed_route(base, 'membership')(*args)

    def test_weight_route_precision(self):
        logits = np.zeros(512)
        bias = np.zeros(512)
        # Ten zero logits tie with a slightly larger eleventh sigmoid in
        # FP32, whereas a binary64 selection would displace expert nine.
        logits[10] = 1e-8
        bias[:9] = .25
        ids, weights = weight_route(logits, bias, device_profile())
        np.testing.assert_array_equal(ids, np.arange(10))
        np.testing.assert_array_equal(weights, np.full(10, .316, dtype=np.float32))
        logits[:10] = np.arange(10)
        ids, weights = weight_route(logits, bias, device_profile())
        np.testing.assert_array_equal(ids, [8, 7, 6, 5, 4, 3, 2, 9, 1, 0])
        score = 1/(1+np.exp(-logits[ids]))
        expected = (float(np.float32(3.16))*score/score.sum()).astype(np.float32)
        np.testing.assert_array_equal(weights, expected)
        self.assertTrue(np.any(weights != normalize(logits[ids])[0]))
        with self.assertRaises(ValueError):
            weight_route(logits, bias[:-1], device_profile())

    def test_math_endpoints(self):
        conv = np.random.default_rng(42).standard_normal(16896).astype(np.float32)
        params = {'_beta': np.zeros(72), '_decay': np.zeros(24), 'o_gate': np.ones(1536),
                  'decay.dt_bias': np.zeros(24), 'decay.A_log': np.zeros(24),
                  'o_norm.weight': np.ones(1536)}
        get = params.__getitem__
        state, gate = device_profile().gated(conv, get, get, SimpleNamespace())
        row = dict(input=np.zeros(3072), conv=conv, state=state.ravel(), gated=gate)

        def evaluate(other):
            return math_variants(row, other, get, get, [SimpleNamespace() for _ in range(8)],
                                 (device_math, device_math))

        np.testing.assert_array_equal(evaluate(row), np.tile(gate, (8, 1)))
        for key in row:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                evaluate({**row, key: row[key]+1})

    def test_tree128(self):
        a = np.zeros((2, 128), dtype=np.float32)
        a[0, :4] = [2**30, 1, -2**30, 2]
        a[1, [0, 4, 64, 68]] = [2**30, 1, -2**30, 2]
        b = np.ones(128, dtype=np.float32)
        np.testing.assert_array_equal(dot(a, b), [2, 2])
        np.testing.assert_array_equal(tree128(a, b), [3, 3])
        with self.assertRaises(ValueError):
            tree128(a[:, :64], b[:64])

    def test_decimal_bf16(self):
        for value, expected in [('0.998046875', 1), ('0.99804687499999999999', 255/256),
                                ('1.00390625', 1), ('1.00390625000000000001', 129/128),
                                ('-1.01171875', -130/128)]:
            self.assertEqual(nearest_bf16(Decimal(value)), expected)
        self.assertEqual(nearest_bf16(Decimal.from_float(2.0**-134)), 0)
        self.assertEqual(nearest_bf16(Decimal.from_float(3*2.0**-134)), 2.0**-132)
        with self.assertRaises(ValueError):
            nearest_bf16(Decimal(2**128))

    def test_all_bf16_midpoints(self):
        values = (np.arange(0x7f80, dtype=np.uint32) << 16).view(np.float32)
        with localcontext() as ctx:
            ctx.prec = 200
            for i in range(len(values)-1):
                a, b = [Decimal.from_float(float(v)) for v in values[i:i+2]]
                mid = (a+b)/2
                step = (b-a)/2**70
                for x, expected in ((mid, values[i+(i % 2)]), (mid-step, values[i]),
                                    (mid+step, values[i+1])):
                    self.assertEqual(nearest_bf16(x), expected)
                    self.assertEqual(nearest_bf16(-x), -expected)

    def test_decimal_readout(self):
        conv = np.zeros(16896)
        conv[0] = conv[3072] = conv[12288] = 1.
        zeros = np.zeros(24)
        step = (conv, np.zeros(72), zeros, zeros, zeros)
        expected = 0.5/(1.000001*np.sqrt(128))
        self.assertAlmostEqual(float(decimal_readout([step], 0, 0, 60)), expected)
        self.assertEqual(decimal_readout([step], 0, 1, 60), 0)
        self.assertEqual(decimal_readout([step], 1, 0, 60), 0)
        blank = conv.copy()
        blank[3072:] = 0
        self.assertAlmostEqual(float(decimal_readout([step, (blank, *step[1:])], 0, 0, 60)),
                               expected/2)

    def test_serial_carry(self):
        bank = np.zeros((24, 64, 128))
        bank[23, 63, 127] = 3.
        conv = np.zeros(16896, dtype=np.float32)
        conv[3072] = conv[3200] = 1.
        conv[12288], conv[12352] = 1., -2.
        zeros = np.zeros(24)
        state = serial_update(bank, conv, np.zeros((24, 3)), zeros, zeros, zeros)
        k = 1/np.sqrt(1+1e-6)
        self.assertAlmostEqual(state[0, 0, 0], k*.5+k*.5*(-2-k*k*.5))
        self.assertEqual(state[23, 63, 127], 1.5)
        self.assertEqual(np.count_nonzero(state), 2)
        self.assertEqual(bank[23, 63, 127], 3.)
        frozen = serial_update(bank, conv, np.zeros((24, 3)), zeros, zeros, zeros,
                               decay_override=np.ones(24), beta_override=np.zeros((24, 3)))
        np.testing.assert_array_equal(frozen, bank)

    def test_disputed_carry_entries(self):
        def read(name):
            if name.endswith('w_beta.weight'):
                return np.zeros((72, 1))
            if name.endswith('w_decay.weight'):
                return np.zeros((24, 1))
            return np.zeros(24)

        def replay(get, check, x, history, scalar, wide, carry):
            self.assertTrue(wide and carry)
            check('state', history.state)

        state = np.zeros(24*64*128, dtype=np.float32)
        row = dict(input=np.zeros(1), conv=np.zeros(16896), state=state)
        with patch('nano_state_rounding.PATTERN', 'M'), patch('nano_state_rounding.recurrence', replay):
            with contextlib.redirect_stdout(io.StringIO()):
                scan_carry(read, [{0: row}])
            state[[0, -1]] = 1
            log = io.StringIO()
            with contextlib.redirect_stdout(log), self.assertRaisesRegex(ValueError, 'exact state'):
                scan_carry(read, [{0: row}])
            self.assertIn('disputed 2 device misses 2 affine misses 0', log.getvalue())

    def test_single_gate(self):
        key = (0, 38)
        original = {key: {'state': np.zeros(2), 'gated': np.zeros(2)}}
        variant = {key: {'state': np.zeros(2), 'gated': np.zeros(2)}}
        with self.assertRaisesRegex(ValueError, 'identical'):
            first_gate(original, variant)
        variant[key]['gated'][1] = -0.5
        location, index, before, replacement = first_gate(original, variant)
        self.assertEqual((location, index, before[index], replacement), (key, 1, 0., -0.5))
        variant[key]['state'][0] = 1
        with self.assertRaisesRegex(ValueError, 'single gated'):
            first_gate(original, variant)
        variant[key]['state'][0] = 0
        variant[key]['gated'][0] = 1
        with self.assertRaisesRegex(ValueError, 'single gated'):
            first_gate(original, variant)

    def test_expert_aggregation_boundary(self):
        # A one-ulp weight perturbation crosses a BF16 midpoint.
        rows = np.zeros((10, 768), dtype=np.float32)
        rows[0, 0] = 1
        rows[1, 0] = 2.**-8
        weights = np.ones(10, dtype=np.float32)
        self.assertEqual(aggregate(rows, weights)[0], 1)
        weights[0] = np.nextafter(weights[0], np.float32(2))
        self.assertEqual(aggregate(rows, weights)[0], 1+2.**-7)
        with self.assertRaises(ValueError):
            aggregate(rows, weights[:-1])

    def test_residual_reductions(self):
        # Each small square is half an ulp at one. Serial ties round
        # back to one while the complete tree retains the other pairs.
        x = np.full(768, 2.**-12)
        x[0] = 1.
        gain = np.full(768, 244./128)
        self.assertEqual(norm(x, gain)[0], 52.75)
        self.assertEqual(pairwise_norm(x, gain)[0], 52.5)
        # Exact squares at both ends of vector, warp and tile boundaries.
        row = np.zeros(3072)
        row[[0, 1, 7, 8, 255, 256, 2047, 2048, 3071]] = np.arange(1, 10)
        self.assertEqual(packed_sum(row), 285.)
        with self.assertRaises(ValueError):
            packed_sum(row[:-1])

    def test_block_mapping(self):
        with TemporaryDirectory() as root:
            native = Path(root)/'native'
            blocks = Path(root)/'blocks'
            with native.open('wb') as stream:
                stream.truncate(sum(4*n for p in range(5) for _, _, n in fields(PATTERN, p)))
            data = np.zeros((5, 40, 9216), dtype='<f4')
            data[4, 39, -1] = -1
            data.tofile(blocks)
            differences = [row for row in block_deltas(blocks, native) if row['changes']]
            self.assertEqual(len(differences), 1)
            row, = differences
            self.assertEqual((row['position'], row['block'], row['first']), (4, 39, 9215))
            self.assertEqual(row['layer'], max(PATTERN.rfind('M'), PATTERN.rfind('*')))
            with blocks.open('ab') as stream:
                stream.write(b'x')
            with self.assertRaises(ValueError):
                list(block_deltas(blocks, native))

    def test_conversation_suffix(self):
        # Sparse files keep the full 26-position layout without resident captures.
        extent = 0
        faults = {'23.0.state': 3e-6, '25.final.logits': 0.125}
        with TemporaryDirectory() as root:
            cpu, gpu = (Path(root)/name for name in ('cpu', 'gpu'))
            with cpu.open('wb') as ref, gpu.open('wb') as candidate:
                for pos in range(26):
                    for layer, field, size in fields(PATTERN, pos):
                        name = f'{pos}.{layer}.{field}'
                        if name in faults:
                            candidate.seek(extent+4*(size-1))
                            candidate.write(struct.pack('=f', faults[name]))
                        extent += 4*size
                self.assertEqual(extent, 956832864)
                ref.truncate(extent)
                candidate.truncate(extent)
            with self.assertRaises(ValueError):
                list(positions(gpu))
            steps = list(positions(gpu, turns=True))
            self.assertEqual(len(steps), 26)
            self.assertEqual(steps[23][0]['state'][-1], np.float32(3e-6))
            self.assertEqual(steps[-1][0]['state'][-1], 0.)
            del steps
            with cpu.open('rb') as ref, gpu.open('rb') as candidate:
                device = Trace(candidate)
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'failed'):
                    compare(PATTERN, Trace(ref), device, 26)
                self.assertEqual(ref.tell(), extent)
                self.assertEqual(candidate.tell(), extent)
                self.assertEqual({k for k, v in device.results.items() if v['misses']},
                                 set(faults) | {'25.top'})

    def test_mixed_conversation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = root/'native'
            with native.open('wb') as stream:
                for pos in range(26):
                    for _, field, size in fields(PATTERN, pos):
                        if field in ('ids', 'selected'):
                            stream.write(np.arange(size, dtype='=u4').tobytes())
                        else:
                            stream.seek(4*size, 1)
                stream.truncate()
            ids = np.tile(np.arange(10, dtype='<i4'), (728, 1))
            ids[-1, -1] = 511
            ids.tofile(root/'routes.i32')
            details = np.zeros((728, 1034), dtype='<f4')
            details[-1, 511] = 1
            details.tofile(root/'router.f32')
            for name, count in [('blocks.f32', 26*40*9216), ('logits.f32', 26*262144)]:
                with (root/name).open('wb') as stream:
                    stream.seek(4*(count-1))
                    stream.write(struct.pack('<f', 1.))
            with self.assertRaises(ValueError):
                compare_mixed(native, root, True)
            report = compare_mixed(native, root, True, turns=True)
            self.assertEqual(len(report['predictions']), 26)
            self.assertEqual(len(report['blocks']), 1040)
            self.assertEqual(len(report['routes']), 728)
            self.assertEqual(report['predictions'][-1]['greedy'], [0, 262143])
            self.assertEqual(report['blocks'][-1]['first'], 9215)
            self.assertEqual(report['routes'][-1]['lost'], [9])
            self.assertEqual(report['routes'][-1]['gained'], [511])
            self.assertEqual(report['routes'][-1]['logit_error'], 1.)
            self.assertTrue(all(not r['slots'] for r in report['routes'][:-1]))

    def test_bf16_reduction(self):
        w = np.ones(256, np.float32)
        x = np.zeros_like(w)
        x[[0, 1, 8, 128]] = [1, 2**-8, 2**-25, -2**-25]
        serial, tree, exact = evaluate(w, x)
        self.assertEqual(serial, Decimal('1.00390625'))
        self.assertEqual(tree, exact)
        x[128:136] = 2**-25
        serial, tree, exact = evaluate(w, x)
        self.assertLess(serial, tree)
        self.assertLess(tree, exact)
        a = {(0, 4): dict(gated=x, update=np.array([1.]))}
        b = {(0, 4): dict(gated=x, update=np.array([1.0078125]))}
        with contextlib.redirect_stdout(io.StringIO()):
            isolate(lambda key, row: w, a, b)
            with self.assertRaises(AssertionError):
                isolate(lambda key, row: -w, a, b)
        x[1] = 0.1
        with self.assertRaises(ValueError):
            evaluate(w, x)

    def test_fixed_experts(self):
        # A scale of 2 and a low nibble of 1 decode to exactly one.
        # Distinguish both the expert ID and the selected slot weight.
        data = {}
        for expert in (3, 5):
            for name in ('w1', 'w2'):
                base = f'layers.9.experts.{expert}.{name}.'
                w = np.zeros((32, 16), dtype=np.uint8)
                w[0, 0] = 2 if name == 'w2' and expert == 3 else 1
                data[base+'weight'] = w
                data[base+'weight_scale'] = np.full((32, 1), 128, dtype=np.uint8)
        x = np.eye(32)[0]
        block = dict(ids=[5, 3], latent=x, weights=np.array([1., 2.]),
                     individual=np.stack([x, 2*x]), sum=5*x)
        def run():
            return mx4_experts(data.__getitem__, 9, block, True, lambda a, routed: a)
        self.assertEqual(run()['aggregated'], 0)
        block['weights'] = block['weights'][::-1]
        with self.assertRaises(AssertionError):
            run()
        block['ids'].reverse()
        with self.assertRaises(AssertionError):
            run()
        data['layers.9.experts.3.w1.weight_scale'][0, 0] = 255
        with self.assertRaises(ValueError):
            run()

    def test_mx8_projection(self):
        # Lane 0 and 16 merge before lane 1 cancels the leading term.
        # A partial second tile contributes another group to lane zero.
        w = np.zeros((2, 33*32))
        w[0, [0, 32, 16*32]] = [2**25, -2**25, 1]
        w[1, [0, 32*32]] = [1, 3]
        scales = np.ones((2, 33))
        scales[0, :2] = 2**25
        x = np.ones(w.shape[1])
        a, b = mx8_reductions(w, scales, x)
        np.testing.assert_array_equal(a, [1, 4])
        np.testing.assert_array_equal(b, [0, 4])
        def read(name, rows):
            return (scales if name.endswith('.qscale_weight') else w)[rows]
        stats = mx8_projection(read, 'w', x, a, lambda y: y, False)
        self.assertEqual(stats['observed'], 1)
        with self.assertRaises(AssertionError):
            mx8_projection(read, 'w', x, a, lambda y: y, True)
        with self.assertRaises(ValueError):
            mx8_reductions(w, scales[:, :-1], x)
        scales[1, -1] = 3
        with self.assertRaises(ValueError):
            mx8_reductions(w, scales, x)

    def test_projection_rounding(self):
        # The partial half-ulp increments disappear individually after 1.
        w = np.zeros((3, 256))
        w[:, 0] = 1
        w[0, 1] = 2**-8
        w[0, 128:136] = 2**-25
        # The octet tree adds the tiny value to 1 before cancellation.
        w[1, 8] = -1
        w[1, 128] = 2**-25
        serial = np.array([1., 2**-25, 1.])
        tree = np.array([1.+2**-7, 0., 1.])
        def read(name, rows):
            return w[rows]
        for vector, observed in enumerate((serial, tree)):
            result = replay_projection(read, 'w', np.ones(256), observed, vector=bool(vector))
            self.assertEqual(result, dict(rows=3, tree=1, serial=1, neither=0))
        with self.assertRaises(AssertionError):
            replay_projection(read, 'w', np.ones(256), serial, vector=True)

    def test_first_gdp_projection(self):
        def read(name, rows):
            self.assertIn(name, ['layers.0.attention.w'+n+'.weight' for n in 'qkv'])
            w = np.zeros((rows.stop-rows.start, 256))
            w[:, 31] = 448
            w[:, 0] = 1.0625 if name.endswith('wq.weight') else -1
            return w

        x = np.eye(1, 256)[0]
        native = np.full(16896, -1.)
        native[:3072] = 1.0625
        rounded = native.copy()
        rounded[:3072] = 1
        left, right = dict(input=x, projected=native), dict(input=x, projected=rounded)
        result = isolate_first(read, left, right)
        self.assertEqual(result['weight']['changed'], 3072)
        self.assertEqual(result['reduction']['changed'], 0)
        right['input'] = -x
        with self.assertRaises(AssertionError):
            isolate_first(read, left, right)
        right['input'] = x
        right['projected'] = np.roll(rounded, 1)
        with self.assertRaises(AssertionError):
            isolate_first(read, left, right)

    def test_packed_gdp_rows(self):
        w = np.zeros((3, 3072))
        w[0, [0, 31, 32, 63]] = [1.0625, 448, 1/512, 896]
        w[1, [0, 31, 32, 63]] = [-1.1875, 448, 1/512, 448]
        x = np.zeros((3, 3072))
        x[0, 0] = x[1, 32] = 1
        x[2] = x[0] + x[1]
        expected = [[1, -1.25, 0], [0, 1/512, 0], [1, -1.25, 0]]
        np.testing.assert_array_equal(packed_rows(w, x), expected)
        with self.assertRaises(ValueError):
            packed_rows(w[:, :-1], x[:, :-1])
        w[0, 0] = 1.0001
        with self.assertRaises(ValueError):
            packed_rows(w, x)

    def test_head_weight_rounding(self):
        w = np.zeros((257, 256), dtype=np.float64)
        w[:, 31] = 448
        w[:, 63] = 896
        w[0, 0] = 1.0625
        w[-1, 0] = 1.1875
        w[1, 32] = 1/512  # half the least positive code under scale 2
        w[2, 0] = 1/512   # exact under scale 1
        x = np.eye(256, dtype=np.float64)[[0, 32]]
        native = x @ w.T

        def read(name, rows):
            self.assertEqual(name, 'output.weight')
            return w[rows]

        expected = native.copy()
        expected[0, 0], expected[0, -1], expected[1, 1] = 1, 1.25, 0
        np.testing.assert_array_equal(rounded_head(read, x, native), expected)
        np.testing.assert_array_equal(rounded_head(read, x, native, expected), expected)
        expected[1, -1] = 1
        with self.assertRaises(AssertionError):
            rounded_head(read, x, native, expected)
        native[1, -1] = 1
        with self.assertRaises(AssertionError):
            rounded_head(read, x, native)
        with self.assertRaises(ValueError):
            rounded_head(read, x[:, :-1], native)

    def test_head_order(self):
        # The last row wins only under octet reduction. A stable tie
        # under sequential addition must choose the first vocabulary ID.
        w = np.zeros((513, 256))
        w[:, 0] = 1
        w[-1, 128:136] = 2**-25
        x = np.ones(256)
        def read(name, rows):
            self.assertEqual(name, 'output.weight')
            return w[rows]
        observed = np.ones(len(w))
        result = replay_head(read, x, observed, vector=False)
        self.assertEqual(result['greedy'], [0, 512])
        self.assertEqual(result['margins'], [0, 2**-22])
        with self.assertRaises(AssertionError):
            replay_head(read, x, observed, vector=True)
        observed[-1] += 2**-22
        replay_head(read, x, observed, vector=True)
        observed[400] -= 0.5
        with self.assertRaises(AssertionError):
            replay_head(read, x, observed, vector=True)

    def test_profile_literal(self):
        def fixture(path, *, positions):
            self.assertEqual(positions, 5)
            rows = {}
            for pos in range(positions):
                ids = np.arange(10, dtype=np.uint32)
                if path == 'right' and pos == 2:
                    ids = ids[::-1]
                rows[pos, 5] = dict(ids=ids)
                rows[pos, 'final'] = dict(logits=np.zeros(12))
            return rows, path

        with patch('nano_profile_delta.capture', fixture):
            result = compare_profiles('left', 'right', literal=True)
            with self.assertRaises(ValueError):
                compare_profiles('left', 'right', turns=True, literal=True)
        self.assertEqual(result['inputs'], [2599, 9056, 1398, 10188, 1460])
        summary = decisions(result)
        self.assertEqual(summary['first_block_difference'], (2, 5, 'ids'))
        self.assertEqual(summary['membership'], 0)
        self.assertEqual(summary['order_or_membership'], 1)
        self.assertEqual(summary['greedy_changes'], [])
        result['predictions'].pop()
        with self.assertRaises(ValueError):
            decisions(result)

    def test_profile_conversation(self):
        def fixture(path, *, positions):
            self.assertEqual(positions, 26)
            rows = {}
            for pos in range(positions):
                ids = np.arange(10, dtype=np.uint32)
                logits = np.zeros(12)
                if path == 'right' and pos == 25:
                    ids[9] = 511
                    logits[11] = 1.
                rows[pos, 7] = dict(ids=ids)
                rows[pos, 'final'] = dict(logits=logits)
            return rows, path

        with patch('nano_profile_delta.capture', fixture):
            result = compare_profiles('left', 'right', turns=True)
        self.assertEqual(len(result['inputs']), 26)
        self.assertEqual(result['predictions'][-1]['greedy'], [0, 11])
        self.assertEqual(result['layers'][-1]['lost'], [9])
        self.assertEqual(result['layers'][-1]['gained'], [511])
        self.assertTrue(all(not r['changes'] for r in result['layers'][:-1]))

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

    def test_router_reconstruction(self):
        gate = np.zeros((512, 2))
        bias = np.zeros(512)
        row = dict(shortcut=np.ones(2), gate=np.zeros(512, dtype=np.float32),
                   ids=np.arange(10), weights=np.full(10, np.float32(3.16)*np.float32(0.1)))
        self.assertEqual(route(row, gate, bias)['margin'], 0)
        for key in ('gate', 'ids', 'weights'):
            changed = row[key].copy()
            changed[0] += 1
            with self.assertRaises(ValueError):
                route({**row, key: changed}, gate, bias)
        bias[10] = 1e-5
        with self.assertRaisesRegex(ValueError, 'selection'):
            route(row, gate, bias)

    def test_fixed_vector_router(self):
        # Serial accumulation drops the unit term. Lane zero cancels
        # its two octets before the tree adds lane one's contribution.
        gate = np.zeros((512, 512))
        gate[10, [0, 8, 256]] = [2**24, 1, -2**24]
        shortcut = np.ones(512)
        serial = dict(shortcut=shortcut, ids=np.arange(10), gate=np.zeros(512, np.float32),
                      weights=np.full(10, np.float32(3.16)*np.float32(0.1)))
        bias = np.zeros(512)
        result = route(serial, gate, bias, cross=True)
        self.assertEqual(result['margin'], 0)
        self.assertEqual(result['cross']['ids'], [10, *range(9)])
        self.assertEqual(result['cross']['runner'], 9)
        self.assertEqual(result['cross']['max_logit_delta'], 1)
        with self.assertRaisesRegex(ValueError, 'projection'):
            route(serial, gate, bias, vector=True)
        with self.assertRaisesRegex(ValueError, 'requires checkpoint'):
            compare_profiles('a', 'b', vector_router=True)
        with self.assertRaisesRegex(ValueError, 'tiles'):
            vector_gate(gate[:, :-1], shortcut[:-1])
        for bad in (0.1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, 'BF16'):
                vector_gate(gate, np.full_like(shortcut, bad))
        with self.assertRaisesRegex(ValueError, 'products'):
            vector_gate(np.full_like(gate, 2.**-100), np.full_like(shortcut, 2.**-100))
        rng = np.random.default_rng(42)
        x = rng.integers(-20, 20, 3072)*np.exp2(rng.integers(-18, 12, 3072))
        w = rng.integers(-16, 16, (4, 3072)).astype(np.float64)
        np.testing.assert_array_equal(vector_gate(w, x), [float(evaluate(row, x)[1]) for row in w])

    def test_gate_midpoint(self):
        for sign in (-1, 1):
            for a, b in ((0., 2.**-133), (1.-2.**-8, 1.), (1., 1.+2.**-7)):
                self.assertEqual(bracket(sign*a, sign*b), sorted([sign*a, sign*b]))
        for a, b in ((0., -0.), (1., 1.+2.**-6), (1., 1.+2.**-8), (1., np.inf)):
            with self.assertRaises(ValueError):
                bracket(a, b)
        self.assertEqual(gate_value([1., 2.], [0., 0.], 2., 1), 0)
        # Uniform inputs make the RMS independent of the number of copies.
        self.assertEqual(gate_value([1.], [1.], 1., 0),
                         gate_value([1.]*4, [1.]*4, 1., 3))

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
