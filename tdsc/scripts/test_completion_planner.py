#!/usr/bin/env python3
"""Unit tests for chosen-image, arithmetic, and fresh-verification planning."""

from types import SimpleNamespace
import unittest

import numpy as np

from lib import fmap_partial as fp
from lib.completion_ledger import verifier_owned_edge_inventory
from lib.completion_planner import (
    FreshCarrierPool,
    choose_public_image,
    conservative_query_check,
    control_bank,
    control_limit,
    fresh_verification_record,
)
import run_completion as completion


class CompletionPlannerTests(unittest.TestCase):
    def test_chosen_image_declares_clean_only_after_exact_count(self):
        images = [np.asarray([0]), np.asarray([1]), np.asarray([2])]
        predictions = {
            0: np.asarray([[-1, -1, -1, -1, -1]]),
            1: np.asarray([[-1, -1, -1, -1, 8]]),
            2: np.asarray([[-1, -1, -1, -1]]),
        }
        selected, rows = choose_public_image(
            images, lambda image: predictions[int(image[0])], [-1], 4)
        self.assertEqual(selected["image_index"], 1)
        self.assertTrue(selected["clean"])
        self.assertEqual([row["contamination"] for row in rows], [1, 0, 0])

    def test_contaminated_fallback_is_explicit(self):
        images = [np.asarray([0]), np.asarray([1])]
        predictions = {
            0: np.asarray([[-2, -2, -2, -2, -2, 1]]),
            1: np.asarray([[-2, -2, -2, -2, -2, -2]]),
        }
        selected, _rows = choose_public_image(
            images, lambda image: predictions[int(image[0])], [-2], 4)
        self.assertEqual(selected["image_index"], 0)
        self.assertFalse(selected["clean"])
        self.assertEqual(selected["contamination"], 1)

    def test_derived_controls_obey_all_rounds_at_p16(self):
        envelope = control_limit([
            {"round": "source", "known_absmax": 7,
             "coefficient_abs_bound": 7,
             "varied_input_l1_per_control": 16},
            {"round": "residual", "known_absmax": 31,
             "coefficient_abs_bound": 3,
             "varied_input_l1_per_control": 64},
        ], activation_max=255, reply_bits=16)
        self.assertTrue(envelope["admissible"])
        self.assertEqual(envelope["U"], 170)
        self.assertEqual(control_bank(envelope["U"]),
                         (1, 2, 4, 8, 16, 32, 64, 128, 170))
        check = conservative_query_check(
            np.asarray([31]), 3, np.ones(64, dtype=np.int64),
            envelope["U"], 16)
        self.assertTrue(check["success"])

    def test_stem_edges_verify_on_fresh_in_process_sessions(self):
        stem_w = np.zeros((2, 27), dtype=np.int64)
        stem_w[1, 4] = 1
        block_w1 = np.zeros((2, 18), dtype=np.int64)
        block_w1[:, :9] = np.asarray([
            [1, 0, -1, 2, 1, 0, -1, 1, 2],
            [0, 1, 2, -1, 1, 0, 2, -1, 1],
        ], dtype=np.int64)
        net = SimpleNamespace(
            A=15,
            stem={"W": stem_w, "b": np.asarray([-3, 2]), "eta": 1.0},
            blocks=[{
                "name": "layer1.0", "C_in": 2, "C_out": 2,
                "W1": block_w1, "b1": np.asarray([1, 5]), "eta1": 1.0,
                "W2": np.zeros((2, 18), dtype=np.int64),
                "b2": np.asarray([2, 7]), "S": np.eye(2, dtype=np.int64),
                "bs": np.zeros(2, dtype=np.int64), "eta": 1.0,
                "shortcut": "identity",
            }],
            fc={"W": np.eye(2, dtype=np.int64),
                "b": np.zeros(2, dtype=np.int64)},
        )
        rounds, _meta = fp.build_r3_rounds(net, 32)
        oracle = fp.PartialOracle(
            rounds, net.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(2), message_max=net.A)
        edges = verifier_owned_edge_inventory(
            net, [{"layer": "conv1", "channels": [0]}])
        report = completion.fresh_completed_edge_verification(
            oracle, net, edges, np.random.default_rng(3))
        self.assertTrue(report["success"], report)
        self.assertEqual(report["edges_verified"], 2)
        self.assertTrue(report["all_carriers_distinct"])

    def test_fresh_carriers_are_distinct_and_replay_full_counters(self):
        pool = FreshCarrierPool(np.random.default_rng(4), (3, 4, 4), 0, 15)
        first = pool.reserve("e1")
        second = pool.reserve("e2")
        self.assertNotEqual(first["carrier_sha256"], second["carrier_sha256"])
        edge = {"edge_id": "e1"}
        report = fresh_verification_record(
            edge, first, 15,
            {1: np.asarray([1, 1, 2]), 15: np.asarray([3, 4])},
            {1: np.asarray([2, 1, 1]), 15: np.asarray([4, 3])})
        self.assertTrue(report["success"])
        bad = fresh_verification_record(
            edge, first, 15,
            {1: np.asarray([1, 1, 2]), 15: np.asarray([3, 4])},
            {1: np.asarray([1, 2, 2]), 15: np.asarray([4, 3])})
        self.assertFalse(bad["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
