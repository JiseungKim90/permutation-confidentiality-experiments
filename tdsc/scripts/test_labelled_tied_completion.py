#!/usr/bin/env python3
"""In-process adaptive-primary regression for a nonzero tied stem member."""

import copy
from types import SimpleNamespace
import unittest

import numpy as np

from lib import fmap_partial as fp
import run_completion as completion


def tied_net():
    stem_w = np.zeros((3, 27), dtype=np.int64)
    stem_w[2, 22] = 1
    stem = {
        "W": stem_w,
        "b": np.asarray([-3, -3, 5], dtype=np.int64),
        "eta": 1.0,
    }
    w1 = np.zeros((3, 27), dtype=np.int64)
    w1[:, 9:18] = np.asarray([
        [1, 0, -1, 2, 1, 0, -1, 1, 2],
        [0, 1, 2, -1, 1, 0, 2, -1, 1],
        [2, -1, 0, 1, -2, 1, 0, 2, -1],
    ], dtype=np.int64)
    w1[:, 18:27] = np.asarray([
        [1, 2, 3, 4, 5, 6, 7, -1, -2],
        [-2, 7, 5, 3, 1, -1, -3, -5, -7],
        [7, -6, 5, -4, 3, -2, 1, 2, -3],
    ], dtype=np.int64)
    block = {
        "name": "layer1.0", "C_in": 3, "C_out": 3,
        "W1": w1, "b1": np.asarray([1000, 5000, 10000], dtype=np.int64),
        "eta1": 1.0,
        "W2": np.zeros((3, 27), dtype=np.int64),
        "b2": np.asarray([2, 13, 29], dtype=np.int64),
        "S": np.eye(3, dtype=np.int64),
        "bs": np.zeros(3, dtype=np.int64),
        "eta": 1.0, "shortcut": "identity",
    }
    fc = {"W": np.eye(3, dtype=np.int64),
          "b": np.zeros(3, dtype=np.int64)}
    return SimpleNamespace(A=15, stem=stem, blocks=[block], fc=fc)


class LabelledTiedCompletionTests(unittest.TestCase):
    def test_changed_reply_uses_zero_primary_and_recovers_nonzero_member(self):
        private = tied_net()
        clone = copy.deepcopy(private)
        clone.stem["W"][:2] = 0
        clone.blocks[0]["W1"][:, :18] = 0
        clone.blocks[0]["S"][:, :2] = 0
        rounds, _meta = fp.build_r3_rounds(private, 32)
        oracle = fp.PartialOracle(
            rounds, private.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(17), message_max=private.A)
        rng = np.random.default_rng(19)
        plan = completion.find_tied_public_plan(clone, rng)
        completion.TIED_AGGREGATE_CARRIERS = 128
        completion.TIED_ATTEMPT_BOUND = 4096
        report = completion.tied_class_completion(
            clone, plan, oracle, rng, (1, 2, 4, 8, 15))
        self.assertTrue(report["w1_columns_certified"], report)
        self.assertTrue(report["shortcut_columns_certified"], report)
        self.assertTrue(np.array_equal(
            clone.blocks[0]["W1"], private.blocks[0]["W1"]))
        self.assertTrue(np.array_equal(
            clone.blocks[0]["S"], private.blocks[0]["S"]))
        self.assertGreater(report["primary_mode_counts"].get("zero", 0), 0)
        self.assertEqual(
            report["aggregate_records_replayed"],
            len(report["derived_control_bank"]) *
            completion.TIED_AGGREGATE_CARRIERS)


def mixed_net():
    stem_w = np.zeros((4, 27), dtype=np.int64)
    stem_w[3, 22] = 1
    stem = {
        "W": stem_w,
        "b": np.asarray([-3, -3, -5, 5], dtype=np.int64),
        "eta": 1.0,
    }
    w1 = np.zeros((4, 36), dtype=np.int64)
    w1[:, 0:9] = np.asarray([
        [1, 0, -1, 2, 1, 0, -1, 1, 2],
        [0, 1, 2, -1, 1, 0, 2, -1, 1],
        [2, -1, 0, 1, -2, 1, 0, 2, -1],
        [1, 1, 0, -1, 0, 2, 1, -2, 0],
    ], dtype=np.int64)
    w1[:, 9:18] = np.asarray([
        [-1, 2, 0, 1, 0, -2, 1, 1, 0],
        [2, 0, 1, -1, 2, 1, 0, 0, -1],
        [0, -1, 1, 2, -1, 0, 2, 1, 1],
        [1, 0, 0, 1, 2, -1, -1, 0, 2],
    ], dtype=np.int64)
    w1[:, 18:27] = np.asarray([
        [2, 1, -1, 0, 1, 1, -2, 0, 1],
        [-1, 0, 2, 1, 0, -1, 1, 2, 0],
        [1, 2, 0, -1, 1, 0, 0, -1, 2],
        [0, -1, 1, 1, -1, 2, 0, 1, -2],
    ], dtype=np.int64)
    w1[:, 27:36] = np.asarray([
        [1, 2, 3, 4, 5, 6, 7, -1, -2],
        [-2, 7, 5, 3, 1, -1, -3, -5, -7],
        [7, -6, 5, -4, 3, -2, 1, 2, -3],
        [3, 1, -4, 1, 5, -2, 6, -5, 3],
    ], dtype=np.int64)
    block = {
        "name": "layer1.0", "C_in": 4, "C_out": 4,
        "W1": w1, "b1": np.asarray([1000, 5000, 10000, 20000],
                                   dtype=np.int64),
        "eta1": 1.0,
        "W2": np.zeros((4, 36), dtype=np.int64),
        "b2": np.asarray([2, 13, 29, 47], dtype=np.int64),
        "S": np.eye(4, dtype=np.int64),
        "bs": np.zeros(4, dtype=np.int64),
        "eta": 1.0, "shortcut": "identity",
    }
    fc = {"W": np.eye(4, dtype=np.int64),
          "b": np.zeros(4, dtype=np.int64)}
    return SimpleNamespace(A=15, stem=stem, blocks=[block], fc=fc)


class MixedClassCompletionTests(unittest.TestCase):
    def test_singleton_and_tied_classes_share_labelled_schedule(self):
        private = mixed_net()
        clone = copy.deepcopy(private)
        clone.stem["W"][:3] = 0
        clone.blocks[0]["W1"][:, :27] = 0
        clone.blocks[0]["S"][:, :3] = 0
        rounds, _meta = fp.build_r3_rounds(private, 32)
        oracle = fp.PartialOracle(
            rounds, private.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(23), message_max=private.A)
        rng = np.random.default_rng(29)
        self.assertTrue(completion.tied_completion_trigger(clone))
        plans = completion.find_tied_public_plans(clone, rng)
        self.assertEqual(sorted(len(plan["dead_channels"]) for plan in plans),
                         [1, 2])
        completion.TIED_AGGREGATE_CARRIERS = 128
        completion.TIED_ATTEMPT_BOUND = 4096
        available = list(plans[0]["unused_shortcut_rows"])
        for plan in plans:
            plan["available_shortcut_rows"] = list(available)
            report = completion.tied_class_completion(
                clone, plan, oracle, rng, (1, 2, 4, 8, 15))
            self.assertTrue(report["w1_columns_certified"], report)
            self.assertTrue(report["shortcut_columns_certified"], report)
            assigned = set(int(row) for row in report["assigned_shortcut_rows"])
            available = [row for row in available if int(row) not in assigned]
        self.assertEqual(available, [])
        self.assertTrue(np.array_equal(
            clone.blocks[0]["W1"], private.blocks[0]["W1"]))
        self.assertTrue(np.array_equal(
            clone.blocks[0]["S"], private.blocks[0]["S"]))

    def test_contaminated_tied_plan_accounts_for_accidental_coordinates(self):
        private = mixed_net()
        # Live channel 3 replies x - 3, so every zero input pixel repeats the
        # tied value -3 and contaminates the public image.
        private.stem["b"] = np.asarray([-3, -3, -5, -3], dtype=np.int64)
        clone = copy.deepcopy(private)
        clone.stem["W"][:3] = 0
        clone.blocks[0]["W1"][:, :27] = 0
        clone.blocks[0]["S"][:, :3] = 0
        rounds, _meta = fp.build_r3_rounds(private, 32)
        oracle = fp.PartialOracle(
            rounds, private.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(31), message_max=private.A)
        rng = np.random.default_rng(37)
        plans = completion.find_tied_public_plans(clone, rng)
        tied = [plan for plan in plans if len(plan["dead_channels"]) == 2][0]
        self.assertGreater(tied["accidental_count"], 0)
        completion.TIED_AGGREGATE_CARRIERS = 16
        completion.TIED_ATTEMPT_BOUND = 4096
        available = list(plans[0]["unused_shortcut_rows"])
        for plan in plans:
            plan["available_shortcut_rows"] = list(available)
            report = completion.tied_class_completion(
                clone, plan, oracle, rng, (1, 2, 4, 8, 15))
            self.assertTrue(report["w1_columns_certified"], report)
            self.assertTrue(report["shortcut_columns_certified"], report)
            assigned = set(int(row) for row in report["assigned_shortcut_rows"])
            available = [row for row in available if int(row) not in assigned]
        self.assertTrue(np.array_equal(
            clone.blocks[0]["W1"], private.blocks[0]["W1"]))
        self.assertTrue(np.array_equal(
            clone.blocks[0]["S"], private.blocks[0]["S"]))

    def test_distinct_singleton_classes_use_labelled_schedule(self):
        private = mixed_net()
        private.stem["b"] = np.asarray([-3, -4, -5, 5], dtype=np.int64)
        clone = copy.deepcopy(private)
        clone.stem["W"][:3] = 0
        clone.blocks[0]["W1"][:, :27] = 0
        clone.blocks[0]["S"][:, :3] = 0
        rounds, _meta = fp.build_r3_rounds(private, 32)
        oracle = fp.PartialOracle(
            rounds, private.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(41), message_max=private.A)
        rng = np.random.default_rng(43)
        self.assertFalse(completion.tied_completion_trigger(clone))
        plans = completion.find_tied_public_plans(
            clone, rng, allow_singletons_only=True)
        self.assertEqual([len(plan["dead_channels"]) for plan in plans],
                         [1, 1, 1])
        completion.TIED_AGGREGATE_CARRIERS = 16
        completion.TIED_ATTEMPT_BOUND = 4096
        available = list(plans[0]["unused_shortcut_rows"])
        for plan in plans:
            plan["available_shortcut_rows"] = list(available)
            report = completion.tied_class_completion(
                clone, plan, oracle, rng, (1, 2, 4, 8, 15))
            self.assertTrue(report["w1_columns_certified"], report)
            assigned = set(int(row) for row in report["assigned_shortcut_rows"])
            available = [row for row in available if int(row) not in assigned]
        self.assertTrue(np.array_equal(
            clone.blocks[0]["W1"], private.blocks[0]["W1"]))
        self.assertTrue(np.array_equal(
            clone.blocks[0]["S"], private.blocks[0]["S"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
