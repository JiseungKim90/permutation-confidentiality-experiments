#!/usr/bin/env python3
"""SCC edge support equals forced re-matching on random instances."""

from collections import Counter, defaultdict
import time
import unittest

import numpy as np

from lib import completion_impulse as impulse


def reference_support(baseline, observed_counter, position, control,
                      candidate_sets, kernel=3, stride=1, padding=1):
    """Previous implementation: one forced matching per candidate edge."""
    baseline = np.asarray(baseline, dtype=np.int64)
    entries = impulse.stride_impulse_entries(
        position, baseline.shape, kernel=kernel, stride=stride,
        padding=padding)
    affected = {(row, y, x) for row, _tap, y, x in entries}
    residual = Counter(dict(observed_counter))
    for row in range(baseline.shape[0]):
        for y in range(baseline.shape[1]):
            for x in range(baseline.shape[2]):
                if (row, y, x) not in affected:
                    residual[int(baseline[row, y, x])] -= 1
    if any(count < 0 for count in residual.values()):
        return None
    values = []
    for value, count in sorted(residual.items()):
        values.extend([int(value)] * int(count))
    if len(values) != len(entries):
        return None
    adjacency, by_slot = [], []
    for row, tap, y, x in entries:
        allowed = candidate_sets[(int(row), int(tap))]
        slots, coefficients = [], {}
        for slot, value in enumerate(values):
            delta = int(value) - int(baseline[row, y, x])
            if delta % int(control):
                continue
            coefficient = delta // int(control)
            if coefficient in allowed:
                slots.append(slot)
                coefficients[slot] = coefficient
        adjacency.append(slots)
        by_slot.append(coefficients)
    assignment, _ = impulse._perfect_matching(adjacency, len(values))
    if assignment is None:
        return None
    support = defaultdict(set)
    for variable, (row, tap, _y, _x) in enumerate(entries):
        for slot in adjacency[variable]:
            forced, _ = impulse._perfect_matching(
                adjacency, len(values), forced=(variable, slot))
            if forced is not None:
                support[(row, tap)].add(by_slot[variable][slot])
    return support


def instance(rng, channels, size, bound, control, true_position):
    baseline = rng.integers(-6, 7, size=(channels, size, size))
    tensor = rng.integers(-bound, bound + 1, size=(channels, 9))
    observed = baseline.copy()
    for row, tap, y, x in impulse.stride_impulse_entries(
            true_position, baseline.shape):
        observed[row, y, x] += control * int(tensor[row, tap])
    counter = Counter(observed.reshape(-1).tolist())
    candidates = {(row, tap): set(range(-bound, bound + 1))
                  for row in range(channels) for tap in range(9)}
    return baseline, counter, candidates


class MatchingSupportTests(unittest.TestCase):
    def test_support_matches_reference(self):
        rng = np.random.default_rng(20261217)
        compared = 0
        for trial in range(120):
            bound = int(rng.choice([1, 2, 3, 7]))
            control = int(rng.choice([1, 2, 3]))
            true_position = (int(rng.integers(0, 4)), int(rng.integers(0, 4)))
            baseline, counter, candidates = instance(
                rng, 2, 4, bound, control, true_position)
            if trial % 3 == 0:
                key = (0, int(rng.integers(0, 9)))
                candidates[key] = set(list(candidates[key])[:2])
            for position in [true_position, (0, 0), (3, 3), (1, 2)]:
                expected = reference_support(
                    baseline, counter, position, control, candidates)
                actual = impulse.exact_position_support(
                    baseline, counter, position, control, candidates)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    self.assertIsNotNone(actual)
                    self.assertEqual(dict(expected), dict(actual))
                    compared += 1
        self.assertGreater(compared, 100)

    def test_dense_eight_bit_alphabet_is_fast(self):
        rng = np.random.default_rng(7)
        baseline, counter, candidates = instance(rng, 16, 8, 127, 1, (3, 4))
        start = time.time()
        support = impulse.exact_position_support(
            baseline, counter, (3, 4), 1, candidates)
        self.assertIsNotNone(support)
        self.assertLess(time.time() - start, 20.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
