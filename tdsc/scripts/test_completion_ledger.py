#!/usr/bin/env python3
"""Unit tests for verifier-owned completion ledger and repartitioning."""

from types import SimpleNamespace
import json
import os
import tempfile
import unittest

import numpy as np

import run_e2_job

from lib.completion_ledger import (
    deterministic_closure,
    reconcile_reported_inventory,
    recorded_outcome_d,
    repartition_pending_sources,
    verifier_owned_edge_inventory,
)


def tiny_net():
    blocks = [
        {
            "name": "layer1.0", "C_in": 2, "C_out": 2,
            "W1": np.zeros((2, 18), dtype=np.int64),
            "b1": np.asarray([-1, -1], dtype=np.int64),
            "W2": np.zeros((2, 18), dtype=np.int64),
            "b2": np.asarray([-1, -1], dtype=np.int64),
            "S": np.eye(2, dtype=np.int64),
            "bs": np.zeros(2, dtype=np.int64),
            "eta1": 1.0, "eta": 1.0, "shortcut": "identity",
        },
        {
            "name": "layer2.0", "C_in": 2, "C_out": 4,
            "W1": np.zeros((4, 18), dtype=np.int64),
            "b1": np.asarray([-1, -2, -3, -4], dtype=np.int64),
            "W2": np.zeros((4, 36), dtype=np.int64),
            "b2": np.asarray([-1, -2, -3, -4], dtype=np.int64),
            "S": np.zeros((4, 2), dtype=np.int64),
            "bs": np.zeros(4, dtype=np.int64),
            "eta1": 1.0, "eta": 1.0, "shortcut": "projection",
        },
    ]
    return SimpleNamespace(
        A=15,
        stem={
            "W": np.zeros((2, 27), dtype=np.int64),
            "b": np.asarray([-1, -1], dtype=np.int64),
            "eta": 1.0,
        },
        blocks=blocks,
        fc={
            "W": np.zeros((3, 4), dtype=np.int64),
            "b": np.zeros(3, dtype=np.int64),
        },
    )


class CompletionLedgerTests(unittest.TestCase):
    def test_inventory_covers_all_public_outgoing_edges(self):
        net = tiny_net()
        discovered = [
            {"layer": "conv1", "channels": [1]},
            {"layer": "layer1.0.conv1", "channels": [0]},
            {"layer": "layer1.0.conv2", "channels": [1]},
            {"layer": "layer2.0.conv2", "channels": [3]},
        ]
        edges = verifier_owned_edge_inventory(net, discovered)
        self.assertEqual(len(edges), 6)
        by_source = {}
        for edge in edges:
            by_source.setdefault((edge["source_layer"],
                                  edge["source_channel"]), []).append(edge)
        self.assertEqual(len(by_source[("conv1", 1)]), 2)
        self.assertEqual(len(by_source[("layer1.0.conv1", 0)]), 1)
        transition = by_source[("layer1.0.conv2", 1)]
        self.assertEqual(sorted(edge["parameter"] for edge in transition),
                         ["S", "W1"])
        self.assertTrue(all(edge["stride"] == 2 for edge in transition))
        final = by_source[("layer2.0.conv2", 3)][0]
        self.assertEqual(final["consumer_edge"], "fc")
        self.assertEqual(final["pooling"], "rint(mean)")

    def test_reported_inventory_must_match_exactly_once(self):
        net = tiny_net()
        discovered = [{"layer": "conv1", "channels": [0]}]
        expected = verifier_owned_edge_inventory(net, discovered)
        self.assertTrue(reconcile_reported_inventory(expected, expected)["success"])
        missing = reconcile_reported_inventory(expected, expected[:-1])
        self.assertFalse(missing["success"])
        duplicate = reconcile_reported_inventory(expected, expected + [expected[0]])
        self.assertFalse(duplicate["success"])
        self.assertTrue(duplicate["duplicate_edges"])

    def test_repartition_uses_completed_rows_not_stale_bias_classes(self):
        net = tiny_net()
        discovered = [{"layer": "layer1.0.conv1", "channels": [0, 1]}]
        before = repartition_pending_sources(net, discovered)
        self.assertEqual(before[0]["members"], [0, 1])
        self.assertEqual(before[0]["tensor_identity_classes"], [[0, 1]])
        net.blocks[0]["W1"][1, 0] = 1
        after = repartition_pending_sources(net, discovered)
        constant = next(item for item in after if item["all_constant"])
        nonconstant = next(item for item in after if not item["all_constant"])
        self.assertEqual(constant["members"], [0])
        self.assertEqual(nonconstant["members"], [1])

    def test_driver_collects_omission_metadata_exactly_once(self):
        edge = verifier_owned_edge_inventory(
            tiny_net(), [{"layer": "conv1", "channels": [0]}])[0]
        attacker = {
            "records": [{
                "layer": edge["consumer_edge"],
                "C_out": edge["expected_coefficient_count"] // (
                    edge["column_stop"] - edge["column_start"]),
                "omission_metadata": [edge],
            }],
        }
        with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False) as handle:
            json.dump(attacker, handle)
            path = handle.name
        try:
            self.assertEqual(
                run_e2_job.extraction_omission_metadata(path)[0]["edge_id"],
                edge["edge_id"])
            attacker["records"][0]["omission_metadata"].append(edge)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(attacker, handle)
            with self.assertRaisesRegex(RuntimeError, "duplicate omission"):
                run_e2_job.extraction_omission_metadata(path)
        finally:
            os.unlink(path)

    def test_deterministic_closure_rejects_d_and_missing_edges(self):
        net = tiny_net()
        discovered = [{"layer": "conv1", "channels": [0]}]
        expected = verifier_owned_edge_inventory(net, discovered)
        reports = [{
            "edge_id": edge["edge_id"],
            "source_layer": edge["source_layer"],
            "source_channel": edge["source_channel"],
            "outcome": "b-det",
            "replay_success": True,
            "certified_coefficient_count": edge["expected_coefficient_count"],
        } for edge in expected]
        self.assertTrue(deterministic_closure(
            expected, reports, discovered)["success"])
        refused = list(reports)
        refused[0] = recorded_outcome_d(expected[0], "stride-2-unresolved")
        self.assertFalse(deterministic_closure(
            expected, refused, discovered)["success"])
        self.assertFalse(deterministic_closure(
            expected, reports[:-1], discovered)["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
