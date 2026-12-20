#!/usr/bin/env python3
"""Planning gates for T1 and T2 tied stem-class variants."""

from types import SimpleNamespace
import unittest

import numpy as np

import run_completion as completion


def tied_plan_net(class_sizes):
    channels = sum(class_sizes) + 1
    stem_w = np.zeros((channels, 27), dtype=np.int64)
    stem_w[-1, 4] = 1
    biases = []
    for class_index, size in enumerate(class_sizes):
        biases.extend([-3 - 2 * class_index] * size)
    biases.append(7)
    block_w1 = np.zeros((channels, channels * 9), dtype=np.int64)
    for channel in range(channels):
        block_w1[channel, -9:] = np.asarray(
            [1, 2, 3, 4, 5, 6, 7, -1, -2], dtype=np.int64) + channel
    block = {
        "name": "layer1.0", "C_in": channels, "C_out": channels,
        "W1": block_w1, "b1": 1000 * np.arange(1, channels + 1),
        "eta1": 1.0,
        "W2": np.zeros((channels, channels * 9), dtype=np.int64),
        "b2": 2000 * np.arange(1, channels + 1),
        "S": np.eye(channels, dtype=np.int64),
        "bs": np.zeros(channels, dtype=np.int64),
        "eta": 1.0, "shortcut": "identity",
    }
    return SimpleNamespace(
        A=15,
        stem={"W": stem_w, "b": np.asarray(biases), "eta": 1.0},
        blocks=[block],
        fc={"W": np.eye(channels, dtype=np.int64),
            "b": np.zeros(channels, dtype=np.int64)},
    )


class TiedClassPlanTests(unittest.TestCase):
    def test_t1_three_member_class(self):
        plans = completion.find_tied_public_plans(
            tied_plan_net([3]), np.random.default_rng(1))
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["dead_channels"].tolist(), [0, 1, 2])
        self.assertEqual(len(plans[0]["unused_shortcut_rows"]), 3)

    def test_t2_two_bias_classes(self):
        plans = completion.find_tied_public_plans(
            tied_plan_net([3, 2]), np.random.default_rng(2))
        self.assertEqual([len(plan["dead_channels"]) for plan in plans], [2, 3])
        self.assertNotEqual(plans[0]["tied_value"], plans[1]["tied_value"])
        self.assertEqual(len(plans[0]["unused_shortcut_rows"]), 5)
        self.assertEqual(len(plans[1]["unused_shortcut_rows"]), 5)
        self.assertEqual(len(plans[0]["pending_class_indices"]), 2)

    def test_mixed_singleton_and_tied_classes(self):
        plans = completion.find_tied_public_plans(
            tied_plan_net([2, 1]), np.random.default_rng(3))
        self.assertEqual(sorted(len(plan["dead_channels"]) for plan in plans),
                         [1, 2])
        covered = sorted(channel for plan in plans
                         for channel in plan["dead_channels"].tolist())
        self.assertEqual(covered, [0, 1, 2])
        self.assertTrue(completion.tied_completion_trigger(
            tied_plan_net([2, 1])))
        self.assertFalse(completion.tied_completion_trigger(
            tied_plan_net([1, 1])))

    def test_singletons_only_requires_explicit_permission(self):
        with self.assertRaises(RuntimeError):
            completion.find_tied_public_plans(
                tied_plan_net([1, 1]), np.random.default_rng(4))
        plans = completion.find_tied_public_plans(
            tied_plan_net([1, 1]), np.random.default_rng(4),
            allow_singletons_only=True)
        self.assertEqual([len(plan["dead_channels"]) for plan in plans],
                         [1, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
