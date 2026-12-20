#!/usr/bin/env python3
"""Value pins in the deeper prefix and positive-constant stem sources."""

from types import SimpleNamespace
import unittest

import numpy as np

from lib import fmap_partial as fp
import run_completion as completion


def pinned_net():
    stem_w = np.zeros((2, 27), dtype=np.int64)
    stem_w[1, 4] = 1
    stem = {"W": stem_w, "b": np.asarray([3, 0], dtype=np.int64),
            "eta": 1.0}
    w1 = np.zeros((2, 18), dtype=np.int64)
    w1[0, 4] = 2
    w1[1, 13] = 1
    block = {
        "name": "layer1.0", "C_in": 2, "C_out": 2,
        "W1": w1, "b1": np.asarray([0, 1], dtype=np.int64), "eta1": 1.0,
        "W2": np.zeros((2, 18), dtype=np.int64),
        "b2": np.zeros(2, dtype=np.int64),
        "S": np.eye(2, dtype=np.int64), "bs": np.zeros(2, dtype=np.int64),
        "eta": 1.0, "shortcut": "identity",
    }
    return SimpleNamespace(
        A=15, stem=stem, blocks=[block],
        fc={"W": np.eye(2, dtype=np.int64), "b": np.zeros(2, dtype=np.int64)})


class PrefixPinTests(unittest.TestCase):
    def test_positive_constant_stem_row_is_a_stem_source(self):
        net = pinned_net()
        self.assertEqual(completion.constant_stem_source_channels(net).tolist(),
                         [0])
        self.assertEqual(completion.constant_zero_stem_channels(net).tolist(),
                         [])

    def test_prediction_applies_the_same_value_pin(self):
        net = pinned_net()
        rounds, meta = fp.build_r3_rounds(net, 32)
        image = np.random.default_rng(3).integers(
            0, 16, size=(3, 32, 32), dtype=np.int64)
        unpinned = completion.predict_prefix(net, rounds, meta, image, 1)
        pinned = completion.predict_prefix(
            net, rounds, meta, image, 1, prefix_zero_pins={0: {3}})
        # Stem channel 0 replies the constant 3.  The pin is by reply value,
        # so live coordinates that also reply 3 are written as zero too, on
        # the attacker side and in this prediction alike.
        self.assertTrue(np.all(unpinned[1]["input_map"][0] == 3))
        self.assertTrue(np.all(pinned[1]["input_map"][0] == 0))
        expected = np.where(unpinned[0]["predicted"] == 3, 0,
                            unpinned[1]["input_map"])
        self.assertTrue(np.array_equal(pinned[1]["input_map"], expected))
        self.assertFalse(np.array_equal(
            pinned[1]["predicted"][0], unpinned[1]["predicted"][0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
