#!/usr/bin/env python3
"""Regression tests for the pre-freeze review fixes of extractor v2."""

import json
import os
import tempfile
import time
import unittest

import numpy as np

from lib import fmap_partial as fp
from lib.fmap_partial import (attempt_trail_entry,
                              merge_omission_edges,
                              retained_shortcut_bound_ladder,
                              retry_budget,
                              retry_redoes_layer)
from lib.resnet20 import IntResNet20
import run_e2_job


def edge(edge_id, start=0):
    return {"edge_id": edge_id, "column_start": start,
            "column_stop": start + 9}


class OmissionLedgerTests(unittest.TestCase):
    def test_identical_edges_are_kept_once(self):
        ledger = {}
        merge_omission_edges(ledger, [edge("a"), edge("b", 9)])
        merge_omission_edges(ledger, [edge("a"), edge("b", 9)])
        self.assertEqual(sorted(ledger), ["a", "b"])

    def test_conflicting_edges_are_refused(self):
        ledger = {}
        merge_omission_edges(ledger, [edge("a")])
        with self.assertRaises(RuntimeError):
            merge_omission_edges(ledger, [edge("a", 9)])


class RetryScopeTests(unittest.TestCase):
    def test_signed_block_conv1_is_redone(self):
        item = {"kind": "conv", "layer": "layer2.0.conv1"}
        self.assertTrue(retry_redoes_layer(item, {}, signed_replies=True))
        self.assertFalse(retry_redoes_layer(item, {}, signed_replies=False))

    def test_stem_probe_only_retry_is_kept(self):
        item = {"kind": "conv", "layer": "conv1"}
        self.assertFalse(retry_redoes_layer(item, {}, signed_replies=True))


class RetainedBoundLadderTests(unittest.TestCase):
    def ladder(self, stride, bias):
        return retained_shortcut_bound_ladder(
            16, 4, 15, 16, np.eye(16, dtype=np.int64),
            np.full(16, bias, dtype=np.int64), stride, "layer2.0.conv1")

    def test_identity_block_keeps_one_margin(self):
        unit = 15 * 7 * 16
        ladder = self.ladder(1, 100)
        self.assertEqual([bound[3] for bound in ladder], [32767 - unit])

    def test_projection_block_tries_tightest_first(self):
        unit = 15 * 7 * 16
        ladder = self.ladder(2, 100)
        self.assertEqual([bound[3] for bound in ladder],
                         [32767 - m * unit for m in (8, 4, 2, 1)])
        # A bias above the tighter margins leaves only the looser rungs.
        ladder = self.ladder(2, 32767 - 3 * unit)
        self.assertEqual([bound[3] for bound in ladder],
                         [32767 - 2 * unit, 32767 - unit])

    def test_no_headroom_is_refused_before_any_probe(self):
        unit = 15 * 7 * 16
        with self.assertRaises(RuntimeError):
            self.ladder(1, 32767 - unit + 1)


class RetryBudgetTests(unittest.TestCase):
    def test_uncertified_assembly_gets_twice_the_budget(self):
        self.assertEqual(retry_budget(3, {}), 3)
        self.assertEqual(retry_budget(
            3, {"probe_skipped_uncertified_assembly": True}), 6)
        self.assertEqual(retry_budget(0, {
            "probe_skipped_uncertified_assembly": True}), 0)

    def test_trail_keeps_scalar_outcomes(self):
        entry = attempt_trail_entry(2, {
            "probe_verified": np.bool_(False), "sessions_used": np.int64(7),
            "probe_skipped_uncertified_assembly": True, "W": [[1]]})
        self.assertEqual(entry, {
            "attempt": 2, "probe_verified": False, "sessions_used": 7,
            "probe_skipped_uncertified_assembly": True})
        json.dumps(entry)


def toy_network(seed=3, channels=4, A=255):
    """One identity block over a stem with a dead channel (8-bit toy)."""
    rng = np.random.default_rng(seed)
    stem_W = rng.integers(-20, 21, size=(channels, 27))
    stem_b = rng.integers(-300, 301, size=channels)
    stem_W[1] = 0
    stem_b[1] = -7
    shortcut = np.zeros((channels, channels), dtype=np.int64)
    shortcut[np.arange(channels), np.arange(channels)] = 16
    block = {"name": "layer1.0",
             "W1": rng.integers(-20, 21, size=(channels, channels * 9)),
             "b1": rng.integers(-500, 501, size=channels), "eta1": 64.0,
             "W2": rng.integers(-20, 21, size=(channels, channels * 9)),
             "b2": rng.integers(-500, 501, size=channels),
             "S": shortcut, "bs": np.zeros(channels, dtype=np.int64),
             "eta": 96.0, "shortcut": "identity",
             "C_in": channels, "C_out": channels}
    fc = {"W": rng.integers(-20, 21, size=(3, channels)),
          "b": rng.integers(-50, 51, size=3)}
    return IntResNet20({"W": stem_W, "b": stem_b, "eta": 48.0}, [block],
                       fc, A)


class LayerRedoLedgerTests(unittest.TestCase):
    """A layer redone after a skipped probe keeps one ledger entry per edge."""

    def run_chain(self, skip_call):
        calls = [0]
        original = fp.frame_probe_permitted

        def permitted(bits, info):
            calls[0] += 1
            if calls[0] == skip_call:
                return False
            return original(bits, info)

        fp.frame_probe_permitted = permitted
        try:
            records, _ext, summary = fp.extract_chain_partial(
                toy_network(), T=3, seed=5, H0=8, log=lambda *a: None,
                deadline=time.time() + 300, diagnostics=False,
                repair_attempts=3, probe_range_bits=0, weight_bits=8)
        finally:
            fp.frame_probe_permitted = original
        return records, summary

    def test_redo_of_a_consumer_of_a_dead_channel(self):
        # The second guard call is layer1.0.conv1, whose input has the dead
        # stem channel 1; skipping its probe forces a full-layer redo.
        records, summary = self.run_chain(skip_call=2)
        redone = [r for r in records if r["layer"] == "layer1.0.conv1"]
        self.assertEqual(len(redone), 1)
        self.assertGreaterEqual(redone[0]["repair_attempts_used"], 1)
        self.assertTrue(redone[0]["replaced_attempts"][0][
            "probe_skipped_uncertified_assembly"])
        ids = [e["edge_id"] for e in summary["omission_metadata"]]
        self.assertTrue(ids)
        self.assertEqual(len(ids), len(set(ids)))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "attacker.json")
            with open(path, "w") as handle:
                json.dump({"records": [{"layer": "x", "C_out": 4}],
                           "attack_summary": {
                               "omission_metadata":
                                   summary["omission_metadata"]}}, handle)
            run_e2_job.extraction_omission_metadata(path)


if __name__ == "__main__":
    unittest.main()
