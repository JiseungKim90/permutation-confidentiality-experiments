#!/usr/bin/env python3
"""Exact labelled impulse, collision, and stride-2 geometry tests."""

import unittest

import numpy as np

from lib.completion_impulse import (
    LabelledImpulseObservation,
    adaptive_primary_mode,
    b5_tau_coupling,
    blocked_by_accidental,
    chain_mark_hypotheses,
    constant_plane_stride2_masks,
    shortcut_class_assignment,
    solve_labelled_member,
    stride2_projection_active,
    stride_impulse_entries,
)


def observe(baseline, tensor, position, control, stride=1, kernel=3,
            padding=1):
    result = np.asarray(baseline, dtype=np.int64).copy()
    for row, tap, y, x in stride_impulse_entries(
            position, result.shape, kernel=kernel, stride=stride,
            padding=padding):
        result[row, y, x] += int(control) * int(tensor[row, tap])
    return result


class CompletionImpulseTests(unittest.TestCase):
    def test_adaptive_primary_uses_zero_only_after_changed_reply(self):
        baseline = np.asarray([1, 1, 2, 3], dtype=np.int64)
        self.assertEqual(adaptive_primary_mode(
            baseline, np.asarray([3, 1, 2, 1])), "carrier")
        self.assertEqual(adaptive_primary_mode(
            baseline, np.asarray([3, 1, 2, 2])), "zero")

    def test_exact_labelled_solver_keeps_truth_and_replays_singleton(self):
        baseline = (100 * np.arange(25, dtype=np.int64)).reshape(1, 5, 5)
        tensor = np.asarray([[1, 0, -1, 2, 0, -2, 1, -1, 2]],
                            dtype=np.int64)
        observations = []
        for position, control in [((2, 2), 1), ((0, 0), 2), ((4, 4), 1)]:
            observations.append(LabelledImpulseObservation.create(
                3, [position], control, baseline,
                observe(baseline, tensor, position, control)))
        report = solve_labelled_member(
            observations, 1, range(-2, 3))
        self.assertTrue(report["success"], report)
        self.assertTrue(np.array_equal(report["tensor"], tensor))
        self.assertEqual(report["position_pinned"], 3)

    def test_position_hypotheses_are_propagated_without_false_elimination(self):
        baseline = (100 * np.arange(25, dtype=np.int64)).reshape(1, 5, 5)
        tensor = np.asarray([[0, 0, 0, 0, 2, 0, 0, 0, 0]],
                            dtype=np.int64)
        observation = LabelledImpulseObservation.create(
            1, [(1, 1), (2, 2)], 1, baseline,
            observe(baseline, tensor, (2, 2), 1), primary_mode="zero")
        report = solve_labelled_member(
            [observation], 1, range(-2, 3))
        self.assertIn((2, 2), report["retained_positions"][0])
        for key, values in report["candidate_sets"].items():
            self.assertIn(int(tensor[key[0], key[1]]), values)

    def test_blocked_accidental_observation_cannot_certify(self):
        signature = ((7, -1), (9, 1))
        self.assertTrue(blocked_by_accidental(signature, [signature]))
        baseline = np.zeros((1, 3, 3), dtype=np.int64)
        observation = LabelledImpulseObservation.create(
            0, [(1, 1)], 1, baseline, baseline, blocked=True)
        report = solve_labelled_member([observation], 1, (-1, 0, 1))
        self.assertFalse(report["success"])
        self.assertEqual(report["reason"], "no unblocked observation")

    def test_b3_chain_mark_retains_exact_row_and_position(self):
        baseline = (100 * np.arange(18, dtype=np.int64)).reshape(2, 3, 3)
        observed = baseline.copy()
        observed[1, 2, 0] += 4
        candidates = chain_mark_hypotheses(
            baseline, observed, rows=[0, 1], scale=1, control=4)
        self.assertEqual(candidates, [(1, 2, 0)])

    def test_projection_recovery_uses_even_even_positions_only(self):
        baseline = (100 * np.arange(8, dtype=np.int64)).reshape(2, 2, 2)
        tensor = np.asarray([[2], [-1]], dtype=np.int64)
        observations = []
        for position in [(0, 0), (2, 2)]:
            observations.append(LabelledImpulseObservation.create(
                0, [position], 1, baseline,
                observe(baseline, tensor, position, 1, stride=2,
                        kernel=1, padding=0)))
        report = solve_labelled_member(
            observations, 2, range(-2, 3), kernel=1, stride=2, padding=0)
        self.assertTrue(report["success"], report)
        self.assertTrue(np.array_equal(report["tensor"], tensor))

    def test_shortcut_aggregate_assigns_rows_to_classes(self):
        slopes = np.asarray([[1, 0], [0, 1], [0, 0], [1, 1]],
                            dtype=np.int64)
        self.assertEqual(shortcut_class_assignment(slopes, 1), {0: 0, 1: 1})

    def test_labelled_stride_two_recovers_all_taps(self):
        baseline = (100 * np.arange(16, dtype=np.int64)).reshape(1, 4, 4)
        tensor = np.asarray([[1, -1, 2, 0, 1, -2, 2, -1, 1]],
                            dtype=np.int64)
        observations = []
        for position in [(0, 0), (0, 1), (1, 0), (1, 1),
                         (2, 2), (3, 3), (6, 6), (7, 7)]:
            observations.append(LabelledImpulseObservation.create(
                0, [position], 1, baseline,
                observe(baseline, tensor, position, 1, stride=2)))
        report = solve_labelled_member(
            observations, 1, range(-2, 3), stride=2)
        self.assertTrue(report["success"], report)
        self.assertTrue(np.array_equal(report["tensor"], tensor))

    def test_s2_geometry_rank_projection_and_tau(self):
        masks = constant_plane_stride2_masks(8, 8)
        self.assertEqual(int(np.linalg.matrix_rank(masks)), 4)
        covered = set()
        for position in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            covered.update(tap for _row, tap, _y, _x in stride_impulse_entries(
                position, (1, 4, 4), stride=2))
        self.assertEqual(covered, set(range(9)))
        self.assertTrue(stride2_projection_active((2, 4)))
        self.assertFalse(stride2_projection_active((3, 4)))
        self.assertTrue(b5_tau_coupling(8, 8)["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
