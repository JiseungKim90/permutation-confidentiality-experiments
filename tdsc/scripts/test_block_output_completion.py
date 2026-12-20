#!/usr/bin/env python3
"""In-process regression for singleton stride-1 dead block-output recovery."""

import copy
from types import SimpleNamespace
import unittest

import numpy as np

from lib import fmap_partial as fp
import run_completion as completion
from lib.completion_ledger import verifier_owned_edge_inventory  # noqa: F401


def development_style_net():
    stem_w = np.zeros((2, 27), dtype=np.int64)
    stem_w[0, 4] = 1
    stem_w[1, 13] = 1
    stem = {
        "W": stem_w, "b": np.asarray([0, 3], dtype=np.int64), "eta": 1.0,
    }
    first_w1 = np.zeros((4, 18), dtype=np.int64)
    first_w1[0, 4] = 1
    first_w1[1, 13] = 1
    first_w1[2, 4] = -1
    first_w1[3, 13] = -1
    first = {
        "name": "layer2.0", "C_in": 2, "C_out": 4,
        "W1": first_w1,
        "b1": np.asarray([1, 5, 9, 13], dtype=np.int64),
        "eta1": 1.0,
        "W2": np.zeros((4, 36), dtype=np.int64),
        "b2": np.asarray([2, 6, 10, -7], dtype=np.int64),
        "S": np.asarray([
            [1, 0], [0, 1], [1, 0], [0, 0],
        ], dtype=np.int64),
        "bs": np.zeros(4, dtype=np.int64),
        "eta": 1.0, "shortcut": "projection",
    }
    second_w1 = np.zeros((4, 36), dtype=np.int64)
    for output in range(4):
        for channel in range(3):
            second_w1[output, channel * 9:(channel + 1) * 9] = np.asarray(
                [0, 1, 0, -1, 1, 2, 0, -1, 0], dtype=np.int64) + (
                    output + channel)
        second_w1[output, 3 * 9:(3 + 1) * 9] = np.asarray(
            [1, 0, -1, 2, 1, 0, -1, 1, 2], dtype=np.int64) + output
    second = {
        "name": "layer2.1", "C_in": 4, "C_out": 4,
        "W1": second_w1,
        "b1": np.asarray([1, 7, 13, 19], dtype=np.int64),
        "eta1": 1.0,
        "W2": np.zeros((4, 36), dtype=np.int64),
        "b2": np.asarray([2, 8, 14, 20], dtype=np.int64),
        "S": np.eye(4, dtype=np.int64),
        "bs": np.zeros(4, dtype=np.int64),
        "eta": 1.0, "shortcut": "identity",
    }
    fc = {"W": np.eye(4, dtype=np.int64),
          "b": np.zeros(4, dtype=np.int64)}
    return SimpleNamespace(A=15, stem=stem, blocks=[first, second], fc=fc)


class BlockOutputCompletionTests(unittest.TestCase):
    def test_singleton_stride_one_block_output_recovers_next_edges(self):
        private = development_style_net()
        clone = copy.deepcopy(private)
        clone.blocks[1]["W1"][:, 3 * 9:(3 + 1) * 9] = 0
        clone.blocks[1]["S"][:, 3] = 0
        rounds, _meta = fp.build_r3_rounds(private, 32)
        oracle = fp.PartialOracle(
            rounds, private.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(9), message_max=private.A)
        discovered = [{"layer": "layer2.0.conv2", "channels": [3]}]
        report = completion.recover_deeper_dead_columns(
            clone, oracle, np.random.default_rng(11), tuple(range(1, 16)),
            search_limit=256, min_cover=1, discovered=discovered)
        self.assertTrue(report["deeper_columns_certified"], report)
        self.assertTrue(report["deeper_replay_success"], report)
        self.assertTrue(np.array_equal(
            clone.blocks[1]["W1"], private.blocks[1]["W1"]))
        self.assertTrue(np.array_equal(
            clone.blocks[1]["S"], private.blocks[1]["S"]))
        group = report["deeper_dead_channel_groups"][0]
        self.assertEqual(group["source_kind"], "block-output")
        self.assertTrue(group["replay_success"])

        edges = completion.verifier_owned_edge_inventory(clone, discovered)
        self.assertEqual(sorted(str(edge["parameter"]) for edge in edges),
                         ["S", "W1"])
        edge_reports = completion.edge_reports_from_recovery(edges, report)
        self.assertTrue(all(item["outcome"] == "b-det"
                            for item in edge_reports), edge_reports)
        fresh = completion.fresh_completed_edge_verification(
            oracle, clone, edges, np.random.default_rng(13))
        self.assertTrue(fresh["success"], fresh)
        self.assertEqual(fresh["edges_verified"], 2)

        # A wrong identity row is detected by the fresh shortcut round.
        wrong = copy.deepcopy(clone)
        wrong.blocks[1]["S"][:, 3] = 0
        wrong.blocks[1]["S"][0, 3] = 1
        wrong_fresh = completion.fresh_completed_edge_verification(
            oracle, wrong, edges, np.random.default_rng(13))
        self.assertFalse(wrong_fresh["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
