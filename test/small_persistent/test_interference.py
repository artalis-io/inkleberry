# SPDX-License-Identifier: Apache-2.0
"""Check the offline lower bound against all legal evictions in tiny pools."""
from itertools import combinations, product
import unittest

from interference import minimum


def subsets(keys, limit):
    for n in range(limit + 1):
        for row in combinations(keys, n):
            yield frozenset(row)


def exhaustive(visits, initial, capacity):
    costs = {initial: 0}
    for needed in visits:
        options = {}
        for live, previous in costs.items():
            cost = previous + len(needed - live)
            for keep in subsets(live - needed, capacity - len(needed)):
                state = needed | keep
                options[state] = min(options.get(state, cost), cost)
        costs = options
    return min(costs.values())


class TestTraffic(unittest.TestCase):
    def test_simultaneous_demand(self):
        for capacity in (1, 2):
            sets = tuple(subsets(range(3), capacity))
            for initial, *visits in product(sets, repeat=5):
                self.assertEqual(
                    minimum(visits, initial, capacity),
                    exhaustive(visits, initial, capacity),
                    (initial, visits),
                )

    def test_impossible_visit(self):
        with self.assertRaises(ValueError):
            minimum([{1, 2}], {0}, 1)


if __name__ == "__main__":
    unittest.main()
