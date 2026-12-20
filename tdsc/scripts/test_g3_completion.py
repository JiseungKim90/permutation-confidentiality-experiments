#!/usr/bin/env python3
"""Unit tests for strict deeper dead-channel completion."""

from types import SimpleNamespace
import unittest

import numpy as np

from lib import fmap_partial as fp
from lib.completion_ledger import verifier_owned_edge_inventory
import run_completion as completion


class G3CompletionTests(unittest.TestCase):
    def test_exact_marker_multicover(self):
        markers = {(row, kind): (0, kind)
                   for row in range(2) for kind in range(9)}
        candidates = [
            {"w_markers": dict(markers), "name": "first"},
            {"w_markers": dict(markers), "name": "second"},
        ]
        selected = completion.choose_anchors(
            candidates, completion.universe(2), 2)
        self.assertEqual([item["name"] for item in selected],
                         ["first", "second"])

    def test_full_line_must_be_singleton(self):
        controls = (1, 2, 4)
        observations = {
            1: np.asarray([10, 12], dtype=np.int64),
            2: np.asarray([13, 17], dtype=np.int64),
            4: np.asarray([19, 30], dtype=np.int64),
        }
        slopes = completion.line_candidates(7, observations, controls)
        self.assertEqual(slopes.tolist(), [3])

    def test_unimodular_boundary_inversion_is_exact(self):
        positions = [
            (0, 0), (0, 1), (0, 4),
            (1, 0), (1, 1), (1, 4),
            (4, 0), (4, 1), (4, 4),
        ]
        matrix = np.stack([
            completion.boundary_mask(y, x, 5, 5)
            for y, x in positions
        ])
        expected = np.asarray([3, -2, 5, 0, 7, -1, 4, 2, -6],
                              dtype=np.int64)
        solved, determinant = completion.solve_unimodular_system(
            matrix, matrix @ expected)
        self.assertIn(determinant, (-1, 1))
        self.assertTrue(np.array_equal(solved, expected))
        with self.assertRaisesRegex(ValueError, "not unimodular"):
            completion.solve_unimodular_system(
                2 * np.eye(2, dtype=np.int64),
                np.asarray([2, 4], dtype=np.int64))

    def test_exact_full_multiset_replay(self):
        predicted = np.asarray([[1, 4, 9], [16, 25, 36]], dtype=np.int64)
        observed = np.asarray([36, 1, 25, 9, 4, 16], dtype=np.int64)
        self.assertTrue(completion.exact_multiset_replay(predicted, observed))
        observed[-1] = 17
        self.assertFalse(completion.exact_multiset_replay(predicted, observed))

    def test_completion_coverage_reconciles_driver_dead_set(self):
        discovered = [
            {"layer": "conv1", "channels": [2]},
            {"layer": "layer2.5.conv1", "channels": [3]},
            {"layer": "layer3.1.conv2", "channels": [7]},
        ]
        recovery = {
            "dead_channels": [2],
            "w1_columns_certified": True,
            "shortcut_columns_certified": True,
            "deeper_dead_channel_groups": [{
                "source_layer": "layer2.5.conv1",
                "dead_channels": [3],
                "columns_certified": True,
            }],
        }
        report = completion.reconcile_completion_coverage(
            discovered, recovery)
        self.assertFalse(report["success"])
        self.assertEqual(report["uncovered_pairs"], [["layer3.1.conv2", 7]])

    def test_omission_metadata_includes_positive_constant_source(self):
        block = {
            "name": "layer1.0", "C_out": 2,
            "W1": np.zeros((2, 18), dtype=np.int64),
            "b1": np.asarray([1, -1], dtype=np.int64),
            "eta1": 1.0,
        }
        net = SimpleNamespace(A=15, blocks=[block])
        specs = completion.deeper_dead_channel_specs(net, discovered=[{
            "layer": "layer1.0.conv1", "channels": [0],
        }])
        self.assertEqual(specs[0]["dead_channels"].tolist(), [0])
        self.assertEqual(specs[0]["source_layer"], "layer1.0.conv1")

    def test_block_output_specs_keep_stride_two_open(self):
        blocks = [
            {
                "name": "layer1.0", "b2": np.asarray([-1, -2]),
                "bs": np.zeros(2, dtype=np.int64),
            },
            {"name": "layer2.0"},
        ]
        net = SimpleNamespace(blocks=blocks)
        specs = completion.block_output_specs(net, [{
            "layer": "layer1.0.conv2", "channels": [1],
        }])
        self.assertEqual(specs[0]["source_layer"], "layer1.0.conv2")
        self.assertEqual(specs[0]["consumer_parameter"], "W1")
        self.assertEqual(specs[0]["stride"], 2)

    def test_prefix_traversal_pins_completed_constant_class_to_zero(self):
        prefix = {
            "image": np.asarray([[[1]]], dtype=np.int64),
            "records": [
                {"predicted": np.asarray([[[-1]], [[2]]], dtype=np.int64)},
                {"predicted": np.asarray([[[-3]], [[-3]]], dtype=np.int64)},
            ],
            "class_values": np.asarray([-3], dtype=np.int64),
        }
        calls = []

        class Session:
            def __init__(self):
                self.replies = [
                    np.asarray([-1, 2], dtype=np.int64),
                    np.asarray([-3, -3], dtype=np.int64),
                    np.asarray([7, 7], dtype=np.int64),
                ]

            def round(self, vectors, read=True):
                calls.append(np.asarray(vectors[0], dtype=np.int64).copy())
                return self.replies[len(calls) - 1]

        class Proxy:
            def session(self):
                return Session()

        net = SimpleNamespace(A=15)
        observed = completion.run_deeper_anchor(
            Proxy(), net, [None, None], [
                {"round": 0, "eta": 1.0},
                {"round": 1, "eta": 1.0},
            ], prefix, 1, np.asarray([4], dtype=np.int64),
            prefix_zero_pins={0: {2}})
        self.assertEqual(calls[1].tolist(), [0, 0])
        self.assertEqual(calls[2].tolist(), [4, 4])
        self.assertEqual(observed.tolist(), [7, 7])

    def test_fresh_deeper_edge_verification_uses_unused_carrier(self):
        stem_w = np.zeros((2, 27), dtype=np.int64)
        stem_w[0, 4] = 1
        stem_w[1, 13] = 1
        w1 = np.zeros((2, 18), dtype=np.int64)
        w1[1, 4] = 1
        w2 = np.zeros((2, 18), dtype=np.int64)
        w2[:, :9] = np.asarray([
            [1, 0, -1, 2, 1, 0, -1, 1, 2],
            [0, 1, 2, -1, 1, 0, 2, -1, 1],
        ], dtype=np.int64)
        block = {
            "name": "layer1.0", "C_in": 2, "C_out": 2,
            "W1": w1, "b1": np.asarray([-3, 10000], dtype=np.int64),
            "eta1": 1.0, "W2": w2,
            "b2": np.asarray([7, 13], dtype=np.int64),
            "S": np.eye(2, dtype=np.int64),
            "bs": np.zeros(2, dtype=np.int64),
            "eta": 1.0, "shortcut": "identity",
        }
        net = SimpleNamespace(
            A=15,
            stem={"W": stem_w, "b": np.asarray([1, 5], dtype=np.int64),
                  "eta": 1.0},
            blocks=[block],
            fc={"W": np.eye(2, dtype=np.int64),
                "b": np.zeros(2, dtype=np.int64)},
        )
        rounds, _meta = fp.build_r3_rounds(net, 32)
        oracle = fp.PartialOracle(
            rounds, net.A,
            lambda size: np.zeros(int(size), dtype=np.longdouble),
            np.random.default_rng(31), message_max=net.A)
        discovered = [{"layer": "layer1.0.conv1", "channels": [0]}]
        edges = verifier_owned_edge_inventory(net, discovered)
        report = completion.fresh_completed_edge_verification(
            oracle, net, edges, np.random.default_rng(37))
        self.assertTrue(report["success"], report)
        self.assertEqual(report["edges_verified"], 1)
        self.assertEqual(report["records"][0]["source"],
                         "deeper-class-constant")

    def test_resnet20_configuration_never_enters_deeper_path(self):
        blocks = []
        for stage in range(1, 4):
            for block_index in range(3):
                channels = 16 * (2 ** (stage - 1))
                blocks.append({
                    "name": "layer%d.%d" % (stage, block_index),
                    "W1": np.ones((channels, channels * 9), dtype=np.int64),
                    "b1": np.zeros(channels, dtype=np.int64),
                    "eta1": 1.0,
                })
        net = SimpleNamespace(A=255, blocks=blocks)

        class ForbiddenProxy:
            def session(self):
                raise AssertionError("deeper completion path was entered")

        report = completion.recover_deeper_dead_columns(
            net, ForbiddenProxy(), np.random.default_rng(1),
            (1, 2, 4), search_limit=4, min_cover=1)
        self.assertFalse(report["deeper_path_entered"])
        self.assertTrue(report["deeper_columns_certified"])
        self.assertEqual(report["deeper_dead_channel_groups"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
