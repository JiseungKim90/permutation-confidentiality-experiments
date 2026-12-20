#!/usr/bin/env python3
"""D3-style forced contaminated singleton completion at P=16."""

import copy
from types import SimpleNamespace
import unittest

import numpy as np

from lib import fmap_partial as fp
import run_completion as completion


def contaminated_net():
    stem_w = np.zeros((2, 27), dtype=np.int64)
    stem_w[1, 4] = -1
    stem = {
        "W": stem_w, "b": np.asarray([-2, 1], dtype=np.int64), "eta": 1.0,
    }
    w1 = np.zeros((2, 18), dtype=np.int64)
    w1[:, :9] = np.asarray([
        [1, 0, -1, 2, 1, 0, -1, 1, 2],
        [0, 1, 2, -1, 1, 0, 2, -1, 1],
    ], dtype=np.int64)
    w1[:, 9:18] = np.asarray([
        [4, 6, -3, 3, 5, 4, 5, 5, -7],
        [4, 1, 2, 4, -1, 1, 5, 2, -1],
    ], dtype=np.int64)
    block = {
        "name": "layer1.0", "C_in": 2, "C_out": 2,
        "W1": w1, "b1": np.asarray([1000, 5000], dtype=np.int64),
        "eta1": 1.0,
        "W2": np.zeros((2, 18), dtype=np.int64),
        "b2": np.asarray([7000, 11000], dtype=np.int64),
        "S": np.eye(2, dtype=np.int64),
        "bs": np.zeros(2, dtype=np.int64),
        "eta": 1.0, "shortcut": "identity",
    }
    return SimpleNamespace(
        A=15, stem=stem, blocks=[block],
        fc={"W": np.eye(2, dtype=np.int64),
            "b": np.zeros(2, dtype=np.int64)},
    )


class ContaminatedCompletionTests(unittest.TestCase):
    def test_forced_contaminated_path_recovers_nonzero_column(self):
        private = contaminated_net()
        clone = copy.deepcopy(private)
        clone.blocks[0]["W1"][:, :9] = 0
        clone.blocks[0]["S"][:, 0] = 0
        rounds, _meta = fp.build_r3_rounds(private, 32)
        oracle = fp.PartialOracle(
            rounds, private.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(23), message_max=private.A)
        rng = np.random.default_rng(29)
        plan = completion.find_public_image_and_anchors(
            clone, rng, 1024, 8, force_contaminated=True)
        self.assertEqual(plan["chosen_image_path"], "contaminated")
        self.assertGreater(plan["accidental_count"], 0)
        controls = tuple(range(1, 16))
        observations = {}
        for anchor_index, anchor in enumerate(plan["anchors"]):
            observations[anchor_index] = {0: {}}
            for control in controls:
                observations[anchor_index][0][control] = completion.run_anchor(
                    oracle, plan, anchor, 0, control)
        w1 = completion.recover_w1_columns(
            clone, plan, observations, controls)
        shortcut = completion.recover_shortcut_columns(
            clone, plan, oracle, rng, controls, repeats=2)
        self.assertTrue(w1["w1_columns_certified"], w1)
        self.assertTrue(shortcut["shortcut_columns_certified"], shortcut)
        self.assertTrue(np.array_equal(
            clone.blocks[0]["W1"], private.blocks[0]["W1"]))
        self.assertTrue(np.array_equal(
            clone.blocks[0]["S"], private.blocks[0]["S"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
