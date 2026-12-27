# SPDX-License-Identifier: Apache-2.0
"""Small binary64 oracles. Inputs to index selection already include query scaling."""
from math import exp, fsum, log1p, sqrt, tanh
import struct
import unittest


def bf(x):
    bits, = struct.unpack('<I', struct.pack('<f', x))
    rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', rounded))[0]


def sigmoid(x):
    return 0.5 * (1 + tanh(x / 2))


def dot(a, b):
    if len(a) != len(b):
        raise ValueError('incompatible widths')
    return fsum(x*y for x, y in zip(a, b))


def rms(x, gain):
    r = sqrt(dot(x, x)/len(x) + 1e-5)
    return [v*g/r for v, g in zip(x, gain)]


def read(streams, logits):
    return [dot(row, list(map(sigmoid, logits))) for row in zip(*streams)]


def write(streams, update, retain, weight):
    return [[x*(1-0.1*sigmoid(-r)) + y*2*sigmoid(w) for x, y in zip(s, update)]
            for s, r, w in zip(streams, retain, weight)]


def conv(history, taps):
    x = dot(([0.0]*3 + history)[-4:], taps)
    return x * sigmoid(x)


def delta(state, q, keys, values, a, dt, decay, beta):
    """Value-major matrix. Form the affine rank-one map explicitly."""
    def unit(v):
        return [x/sqrt(dot(v, v)+1e-6) for x in v]
    t = decay+dt
    factor = exp(-exp(a)*(max(t, 0)+log1p(exp(-abs(t)))))
    state = [[x*factor for x in row] for row in state]
    for key, value, b in zip(keys, values, beta):
        k, p = unit(key), sigmoid(b)
        matrix = [[float(i == j)-p*x*y for j, y in enumerate(k)] for i, x in enumerate(k)]
        state = [[dot(row, col)+p*v*x for col, x in zip(matrix, k)]
                 for row, v in zip(state, value)]
    return state, [dot(row, unit(q))/sqrt(len(q)) for row in state]


def select(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def index(queries, weights, keys):
    return select([dot(weights, [max(0, dot(q, key)) for q in queries]) for key in keys], 2048)


def attention(q, keys, values, ids):
    logits = [dot(q, keys[i])/sqrt(len(q)) for i in ids]
    peak = max(logits)
    mass = [exp(x-peak) for x in logits]
    return [dot(mass, column)/fsum(mass) for column in zip(*(values[i] for i in ids))]


def route(logits, bias, count):
    scores = list(map(sigmoid, logits))
    ids = select([s+b for s, b in zip(scores, bias)], count)
    total = fsum(scores[i] for i in ids)
    return [(i, 3.16*scores[i]/total) for i in ids]


def expert(x, w1, w2):
    hidden = [max(0, 16*tanh(dot(row, x)/16))**2 for row in w1]
    return [dot(row, hidden) for row in w2]


def latent(x, down, experts, picks, gain, up, shared):
    z = [dot(row, x) for row in down]
    terms = [[w*y for y in expert(z, *experts[i])] for i, w in picks]
    aggregated = rms(list(map(fsum, zip(*terms))), gain)
    return [s+dot(row, aggregated) for s, row in zip(shared, up)]


class Nano(unittest.TestCase):
    def test_sparse(self):
        for n in (2047, 2048, 2049):
            chosen = index([[1], [-1], [1], [0]], [1, 0, 1, 1], [[i] for i in range(n)])
            self.assertEqual(chosen, list(reversed(range(n)))[:2048])
        self.assertEqual(index([[1]], [1], [[-1], [0], [1]]), [2, 0, 1])
        self.assertEqual(attention([0], [[0], [3], [5]], [[2], [100], [8]], [0, 2]), [5])
        self.assertNotEqual(attention([0], [[0], [3], [5]], [[2], [100], [8]], [0, 1]), [5])

    def test_moe(self):
        picks = route([0, 0, 1], [1, 1, -1], 2)
        self.assertEqual(picks, [(0, 1.58), (1, 1.58)])
        self.assertEqual(select([1, 1+2**-40], 1), [1])
        self.assertNotEqual(picks, picks[::-1])
        self.assertEqual(expert([-1], [[1]], [[2]]), [0])
        value, = latent([1], [[2]], [([[1]], [[1]]), ([[-1]], [[10]])],
                        picks, [1], [[2]], [3])
        self.assertAlmostEqual(value, 5, places=5)

    def test_wide(self):
        streams = [[1], [2], [3]]
        self.assertEqual(read(streams, [0]*3), [3])
        self.assertAlmostEqual(write(streams, [4], [0]*3, [0]*3)[2][0], 6.85)
        self.assertNotEqual(read(streams, [0]*3), read(streams[:2], [0]*2))

    def test_chunked_delta(self):
        # A separate affine scan for one value row and two key features.
        # Recover each token map on basis vectors, then compose whole chunks
        # without reading the incoming state until the chunk boundary.
        def step(row, i):
            keys = [[1, i/7], [-0.5, 1], [1, -0.75]]
            vals = [[i/8], [1-i/9], [-0.5]]
            result, _ = delta([row], [1, -1], keys, vals, -2, 0.1, -i/10, [-1, 0, 2])
            return result[0]

        def transform(i):
            bias = step([0., 0.], i)
            rows = [step(v, i) for v in ([1., 0.], [0., 1.])]
            return [[x-b for x, b in zip(row, bias)] + [0.] for row in rows] + [bias+[1.]]

        def apply(row, matrix):
            return [dot(row, column) for column in zip(*matrix)]

        maps = [transform(i) for i in range(17)]
        initial = [0.25, -0.75]
        reference = [initial]
        for i in range(len(maps)):
            reference.append(step(reference[-1], i))
        for width in (1, 2, 3, 4, 8, 16, 17):
            state = initial+[1.]
            for start in range(0, len(maps), width):
                chunk = maps[start:start+width]
                product = chunk[0]
                for matrix in chunk[1:]:
                    product = [apply(row, matrix) for row in product]
                state = apply(state, product)
                for actual, expected in zip(state, reference[start+len(chunk)]+[1.]):
                    self.assertAlmostEqual(actual, expected, delta=1e-13)
        self.assertNotEqual(apply(apply(initial+[1.], maps[1]), maps[0])[:2], reference[2])
        self.assertNotEqual(step(initial, 16), reference[17])

    def test_recurrence(self):
        self.assertAlmostEqual(conv([1, 2], [5, 6, 3, -1]), sigmoid(1))
        args = ([1, 0], [[1, 0], [0, 1], [1, 0]], [[2], [1], [0]], 0, 0, 0, [0]*3)
        s, _ = delta([[0, 0]], *args)
        self.assertAlmostEqual(s[0][0], 0.5, places=5)
        self.assertNotEqual(delta(s, *args), delta([[0, 0]], *args))
        self.assertNotEqual(delta(s, *args), delta(s, args[0], args[1], args[2][::-1], *args[3:]))


if __name__ == '__main__':
    unittest.main()
