#!/usr/bin/env python3
"""Equal-slope label symmetry in the grouped stem assignment search."""

import itertools
from collections import Counter
import unittest

import numpy as np

from lib.fmap_partial import (assemble_grouped_with_forward_checking,
                              find_injective_affine_code_with_info,
                              build_separating_code_family,
                              placements,
                              reach,
                              refine_candidates_with_affine_code,
                              refine_candidates_with_masked_affine_code,
                              assemble_grouped_with_unfixed_rows,
                              fix_exchangeable_identical_rows,
                              frame_probe_permitted,
                              retry_redoes_layer)


def grouped_inputs(slopes_by_tap, bias, channels):
    cands, slopes, intercepts = [], [], []
    for tap, tap_slopes in enumerate(slopes_by_tap):
        for slope in tap_slopes:
            cands.append([(channel, tap) for channel in range(channels)])
            slopes.append(np.asarray(slope, dtype=np.int64))
            intercepts.append(int(bias))
    return cands, slopes, intercepts


def tensor_classes(slopes_by_tap, channels):
    """Brute-force distinct channel-tensor multisets over all labelings."""
    taps = len(slopes_by_tap)
    classes = set()
    for labelings in itertools.product(
            itertools.permutations(range(channels)), repeat=taps - 1):
        per_tap = [tuple(range(channels))] + list(labelings)
        kernels = []
        for label in range(channels):
            kernels.append(tuple(
                tuple(slopes_by_tap[tap][per_tap[tap].index(label)])
                for tap in range(taps)))
        classes.add(tuple(sorted(kernels)))
    return classes


class GroupedSymmetryTests(unittest.TestCase):
    def test_three_identical_zero_rows_certify_without_enumeration(self):
        slopes_by_tap = [[[0], [0], [0]] for _tap in range(9)]
        cands, slopes, intercepts = grouped_inputs(slopes_by_tap, -2, 3)
        W, b, info = assemble_grouped_with_forward_checking(
            cands, slopes, intercepts, 3, 1, 3, [], np.zeros((3, 4, 4)),
            node_bound=10000)
        self.assertTrue(info["assignment_certified"], info)
        self.assertFalse(info["node_bound_exceeded"])
        self.assertLess(info["search_nodes"], 200)
        self.assertTrue(np.array_equal(W, np.zeros((3, 9), dtype=np.int64)))
        self.assertTrue(np.array_equal(b, np.full(3, -2)))

    def test_distinct_rows_remain_ambiguous(self):
        slopes_by_tap = [[[1], [2], [3]] for _tap in range(4)]
        self.assertGreater(len(tensor_classes(slopes_by_tap, 3)), 1)
        cands, slopes, intercepts = grouped_inputs(slopes_by_tap, -2, 3)
        _W, _b, info = assemble_grouped_with_forward_checking(
            cands, slopes, intercepts, 3, 1, 2, [], np.zeros((3, 4, 4)),
            node_bound=100000)
        self.assertFalse(info["assignment_certified"], info)
        self.assertGreaterEqual(info["global_tensor_classes"], 2)

    def test_partially_equal_rows_match_brute_force(self):
        cases = [
            [[[0], [0], [5]], [[0], [0], [5]], [[1], [1], [1]],
             [[0], [0], [0]]],
            [[[0], [0], [5]], [[2], [0], [0]], [[1], [1], [1]],
             [[0], [0], [0]]],
            [[[4], [4], [4]], [[4], [4], [4]], [[4], [4], [4]],
             [[4], [4], [4]]],
        ]
        for slopes_by_tap in cases:
            expected_unique = len(tensor_classes(slopes_by_tap, 3)) == 1
            cands, slopes, intercepts = grouped_inputs(slopes_by_tap, 1, 3)
            _W, _b, info = assemble_grouped_with_forward_checking(
                cands, slopes, intercepts, 3, 1, 2, [], np.zeros((3, 4, 4)),
                node_bound=100000)
            self.assertFalse(info["node_bound_exceeded"])
            self.assertEqual(info["assignment_certified"], expected_unique,
                             (slopes_by_tap, info))


class ExchangeableIdenticalRowTests(unittest.TestCase):
    def dead_channel_rows(self, channel=3, taps=range(9)):
        taps = list(taps)
        cands = [[(channel, tap) for tap in taps] for _ in taps]
        slopes = [np.zeros(4, dtype=np.int64) for _ in taps]
        intercepts = [-1] * len(taps)
        return cands, slopes, intercepts

    def test_identical_rows_of_one_dead_channel_are_fixed(self):
        cands, slopes, intercepts = self.dead_channel_rows()
        cands.append([(0, 0)])
        slopes.append(np.asarray([1, 0, 0, 0]))
        intercepts.append(5)
        updated, fixed = fix_exchangeable_identical_rows(
            cands, slopes, intercepts)
        self.assertEqual(fixed, 9)
        self.assertEqual(sorted(tuple(c) for c in updated[:9]),
                         sorted(((3, tap),) for tap in range(9)))
        self.assertEqual(updated[9], [(0, 0)])

    def test_distinct_rows_are_not_fixed(self):
        cands, slopes, intercepts = self.dead_channel_rows()
        slopes[4] = np.asarray([0, 1, 0, 0])
        _updated, fixed = fix_exchangeable_identical_rows(
            cands, slopes, intercepts)
        self.assertEqual(fixed, 0)

    def test_competing_row_blocks_fixing(self):
        cands, slopes, intercepts = self.dead_channel_rows()
        cands.append([(3, 2), (4, 2)])
        slopes.append(np.asarray([0, 0, 2, 0]))
        intercepts.append(-1)
        _updated, fixed = fix_exchangeable_identical_rows(
            cands, slopes, intercepts)
        self.assertEqual(fixed, 0)

    def test_count_mismatch_is_not_fixed(self):
        cands, slopes, intercepts = self.dead_channel_rows()
        cands.pop()
        slopes.pop()
        intercepts.pop()
        _updated, fixed = fix_exchangeable_identical_rows(
            cands, slopes, intercepts)
        self.assertEqual(fixed, 0)

    def test_two_channel_candidates_are_not_fixed(self):
        cands, slopes, intercepts = self.dead_channel_rows()
        cands = [candidate + [(5, tap) for tap in range(9)]
                 for candidate in cands]
        _updated, fixed = fix_exchangeable_identical_rows(
            cands, slopes, intercepts)
        self.assertEqual(fixed, 0)


class UnfixedRowPlacementTests(unittest.TestCase):
    def layer(self):
        # Channel 0 has kernel [1,1,2,2]; channel 1 has kernel [3,4,5,6]
        # (k=2, one input channel).  The two slope-1 rows and the two slope-2
        # rows of channel 0 are known only to lie somewhere in its four taps.
        kernels = {0: [1, 1, 2, 2], 1: [3, 4, 5, 6]}
        biases = {0: 7, 1: -2}
        cands, slopes, intercepts = [], [], []
        for channel, kernel in kernels.items():
            for tap, value in enumerate(kernel):
                if channel == 0:
                    cands.append([(0, t) for t in range(4)])
                else:
                    cands.append([(channel, tap)])
                slopes.append(np.asarray([value], dtype=np.int64))
                intercepts.append(biases[channel])
        return cands, slopes, intercepts

    def evidence(self, kernels, biases, queries):
        out = []
        for position_map, value in queries:
            observed = Counter()
            for channel, kernel in kernels.items():
                for tap, (y, x) in position_map.items():
                    observed[int(biases[channel] + kernel[tap] * value)] += 1
            out.append({"posof": position_map, "u": np.asarray([value]),
                        "observed": observed})
        return out

    def test_evidence_fixes_the_placement(self):
        cands, slopes, intercepts = self.layer()
        kernels = {0: [1, 1, 2, 2], 1: [3, 4, 5, 6]}
        biases = {0: 7, 1: -2}
        evidence = self.evidence(kernels, biases, [
            ({0: (0, 0)}, 3), ({1: (0, 1)}, 3), ({2: (1, 0)}, 3)])
        W, b, info = assemble_grouped_with_unfixed_rows(
            cands, slopes, intercepts, 2, 1, 2, evidence,
            np.zeros((2, 2, 2)), node_bound=10000)
        self.assertTrue(info["assignment_certified"], info)
        self.assertEqual(info["unfixed_tensor_classes"], 1)
        self.assertEqual(W[0].tolist(), [1, 1, 2, 2])
        self.assertEqual(W[1].tolist(), [3, 4, 5, 6])

    def test_without_evidence_placements_stay_ambiguous(self):
        cands, slopes, intercepts = self.layer()
        _W, _b, info = assemble_grouped_with_unfixed_rows(
            cands, slopes, intercepts, 2, 1, 2, [], np.zeros((2, 2, 2)),
            node_bound=10000)
        self.assertFalse(info["assignment_certified"])


class IdentifierFallbackTests(unittest.TestCase):
    def test_dense_prefix_rows_receive_an_injective_bounded_code(self):
        rng = np.random.default_rng(20261218)
        weights = rng.integers(-7, 8, size=(400, 8))
        biases = rng.integers(-3000, 3001, size=400)
        code, _attempts, info = find_injective_affine_code_with_info(
            list(weights), list(biases), 4, seed=11, reply_limit=30000)
        self.assertIsNotNone(code, info)
        labels = biases + weights @ code
        types = {(int(bias), row.tobytes())
                 for bias, row in zip(biases, weights)}
        self.assertEqual(len(set(labels.tolist())), len(types))
        self.assertLessEqual(int(np.abs(labels).max()), 30000)
        self.assertIn("random_fallback_draws", info)


class MaskedSeparatingFamilyTests(unittest.TestCase):
    def test_bounded_codes_narrow_without_an_injective_code(self):
        rng = np.random.default_rng(5)
        rows = 60
        slopes = [rng.integers(-3, 4, size=3) for _ in range(rows)]
        intercepts = [int(value) for value in rng.integers(-2, 3, size=rows)]
        true_taps = [int(value) for value in rng.integers(0, 9, size=rows)]
        cands = [[(0, tap) for tap in range(9)] for _ in range(rows)]
        placement = (0, 0)
        reached = reach(placement, 1, 3, 4, 4)
        reached_taps = set(tap for _y, _x, tap in reached)

        def do_query(_pm, _taps, _posof, code):
            values = [int(intercepts[i] + np.dot(slopes[i], code))
                      for i in range(rows) if true_taps[i] in reached_taps]
            return np.asarray(values, dtype=np.int64)

        masks = {placement: np.ones(3, dtype=bool)}
        narrowed, queries, evidence = refine_candidates_with_masked_affine_code(
            [list(c) for c in cands], slopes, intercepts, [placement], masks,
            1, 3, 4, 4, np.asarray([2, 2, 2]), do_query, reply_limit=12)
        self.assertGreater(queries, 1)
        self.assertEqual(len(evidence), queries)
        changed = sum(1 for before, after in zip(cands, narrowed)
                      if set(after) != set(before))
        self.assertGreater(changed, 0)
        for index, candidate in enumerate(narrowed):
            self.assertIn((0, true_taps[index]), candidate)


class SeparatingCodeFamilyTests(unittest.TestCase):
    def test_family_inverts_taps_when_no_code_is_injective(self):
        rng = np.random.default_rng(9)
        rows = 45
        slopes = [rng.integers(-3, 4, size=3) for _ in range(rows)]
        intercepts = [int(v) for v in rng.integers(-2, 3, size=rows)]
        true_taps = [int(t) for t in rng.integers(0, 9, size=rows)]
        cands = [[(0, tap) for tap in range(9)] for _ in range(rows)]
        family = build_separating_code_family(
            slopes, intercepts, 2, seed=3, reply_limit=26)
        self.assertIsNotNone(family)
        self.assertGreater(len(family), 1)
        code, _attempts, _info = find_injective_affine_code_with_info(
            slopes, intercepts, 2, reply_limit=26)
        self.assertIsNone(code)
        placements_ = placements(4, 4)

        def do_query(pm, taps, _posof, code):
            reached = set(t for _y, _x, t in reach(pm, 1, 3, 4, 4))
            values = [int(intercepts[i] + np.dot(slopes[i], code))
                      for i in range(rows) if true_taps[i] in reached]
            return np.asarray(values, dtype=np.int64)

        narrowed, queries, _evidence = refine_candidates_with_affine_code(
            [list(c) for c in cands], slopes, intercepts, None, placements_,
            1, 3, 4, 4, list(family), do_query)
        self.assertEqual(queries, len(placements_) * len(family))
        types = {}
        for i in range(rows):
            types.setdefault((intercepts[i], slopes[i].tobytes()), []).append(i)
        for indices in types.values():
            got = sorted(t for i in indices for _c, t in narrowed[i])
            self.assertEqual(got, sorted(true_taps[i] for i in indices))


class TapOnlyPlacementTests(unittest.TestCase):
    def layer(self, channels):
        # Two identical rows (slope 3, bias 5) lie at two of four taps of a
        # bias group of the given channels; all other rows are fixed.
        cands, slopes, intercepts = [], [], []
        for tap, value in enumerate([1, 2]):
            cands.append([(0, tap)])
            slopes.append(np.asarray([value], dtype=np.int64))
            intercepts.append(5)
        for _ in range(2):
            cands.append([(c, t) for c in channels for t in range(4)])
            slopes.append(np.asarray([3], dtype=np.int64))
            intercepts.append(5)
        return cands, slopes, intercepts

    def reason(self, channels, bound):
        cands, slopes, intercepts = self.layer(channels)
        _W, _b, info = assemble_grouped_with_unfixed_rows(
            cands, slopes, intercepts, 2, 1, 2, [], np.zeros((2, 2, 2)),
            combination_bound=bound, node_bound=10000)
        return info.get("unfixed_reason")

    def test_multi_channel_group_enumerates_taps_with_repetition(self):
        # Tap-only placements of two rows over four taps: C(5,2) = 10.
        # Placing over (channel, tap) slots would give C(8,2) = 28.
        self.assertNotEqual(self.reason((0, 1), 10),
                            "placement enumeration exceeds bound")
        self.assertEqual(self.reason((0, 1), 9),
                         "placement enumeration exceeds bound")

    def test_single_channel_rows_take_distinct_taps(self):
        # One channel: two distinct taps out of four, C(4,2) = 6.
        self.assertNotEqual(self.reason((0,), 6),
                            "placement enumeration exceeds bound")
        self.assertEqual(self.reason((0,), 5),
                         "placement enumeration exceeds bound")

    def test_more_rows_than_taps_is_refused(self):
        cands, slopes, intercepts = self.layer((0,))
        for index in (2, 3):
            cands[index] = [(0, 2), (0, 3)]
        cands.append([(0, 2), (0, 3)])
        slopes.append(np.asarray([3], dtype=np.int64))
        intercepts.append(5)
        _W, _b, info = assemble_grouped_with_unfixed_rows(
            cands, slopes, intercepts, 2, 1, 2, [], np.zeros((2, 2, 2)),
            node_bound=10000)
        self.assertFalse(info["assignment_certified"])
        self.assertEqual(info["unfixed_reason"],
                         "more identical rows than slots")


class UncertifiedAssemblyProbeTests(unittest.TestCase):
    def test_no_probe_from_uncertified_assembly_under_signed_replies(self):
        self.assertFalse(frame_probe_permitted(
            16, {"assignment_certified": False}))
        self.assertFalse(frame_probe_permitted(16, {}))
        self.assertTrue(frame_probe_permitted(
            16, {"assignment_certified": True}))

    def test_unbounded_replies_keep_the_probe(self):
        self.assertTrue(frame_probe_permitted(
            0, {"assignment_certified": False}))
        self.assertTrue(frame_probe_permitted(
            None, {"assignment_certified": False}))

    def test_retry_redoes_a_skipped_layer(self):
        conv = {"kind": "conv"}
        self.assertTrue(retry_redoes_layer(
            conv, {"probe_skipped_uncertified_assembly": True}))
        self.assertFalse(retry_redoes_layer(conv, {"probe_verified": False}))
        self.assertTrue(retry_redoes_layer({"kind": "conv2"}, {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
