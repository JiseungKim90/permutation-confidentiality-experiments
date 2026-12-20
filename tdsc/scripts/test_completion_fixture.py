#!/usr/bin/env python3
"""Unit tests for the in-process completion oracle and exact replay fixture."""

from types import SimpleNamespace
import unittest

import numpy as np

from lib.completion_fixture import (
    ExactObservation,
    InProcessCompletionOracle,
    clone_with_omissions,
    replay_observations,
    reply_counter,
)
from lib.graph_oracle import RoundSpec


class CompletionFixtureTests(unittest.TestCase):
    def test_clone_zeros_exact_declared_slice_only(self):
        private = SimpleNamespace(
            stem={"W": np.asarray([[1, 2], [3, 4]], dtype=np.int64)},
            blocks=[{
                "W1": np.arange(24, dtype=np.int64).reshape(3, 8),
                "W2": np.arange(18, dtype=np.int64).reshape(2, 9),
            }],
            fc={"W": np.asarray([[5, 6], [7, 8]], dtype=np.int64)},
        )
        original = private.blocks[0]["W1"].copy()
        clone, applied = clone_with_omissions(private, [{
            "edge_id": "stem:1->layer1.0.W1",
            "owner": "block",
            "block_index": 0,
            "parameter": "W1",
            "column_start": 2,
            "column_stop": 4,
            "expected_coefficient_count": 6,
        }])
        self.assertTrue(np.array_equal(private.blocks[0]["W1"], original))
        self.assertTrue(np.array_equal(clone.blocks[0]["W1"][:, :2],
                                       original[:, :2]))
        self.assertTrue(np.array_equal(clone.blocks[0]["W1"][:, 4:],
                                       original[:, 4:]))
        self.assertFalse(np.any(clone.blocks[0]["W1"][:, 2:4]))
        self.assertEqual(applied[0]["expected_coefficient_count"], 6)
        self.assertEqual(applied[0]["truth_nonzero_coefficients"], 6)

    def test_clone_rejects_overlap_and_wrong_count(self):
        private = SimpleNamespace(
            stem={}, blocks=[{"W1": np.ones((2, 6), dtype=np.int64)}], fc={})
        base = {
            "edge_id": "a", "owner": "block", "block_index": 0,
            "parameter": "W1", "column_start": 1, "column_stop": 3,
            "expected_coefficient_count": 4,
        }
        overlap = dict(base, edge_id="b", column_start=2, column_stop=4)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            clone_with_omissions(private, [base, overlap])
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            clone_with_omissions(
                private, [dict(base, expected_coefficient_count=5)])

    def test_in_process_oracle_matches_session_interface_and_retention(self):
        first = RoundSpec(
            "first", 0, 2, np.asarray([0, 0], dtype=np.int64), [{
                "kind": "new", "W": np.eye(2, dtype=np.int64), "d": 2,
                "frame": -1, "slots": 1,
            }])
        second = RoundSpec(
            "second", 1, 2, np.asarray([0, 1], dtype=np.int64), [{
                "kind": "ret", "W": np.asarray([[1, 1], [2, 0]],
                                                  dtype=np.int64),
                "d": 2, "src": (0, 0),
            }])
        oracle = InProcessCompletionOracle([first, second], 15, seed=9)
        session = oracle.session()
        reply0 = session.round([np.asarray([1, 2], dtype=np.int64)], read=True)
        reply1 = session.round([], read=True)
        self.assertEqual(reply_counter(reply0), ((1, 1), (2, 1)))
        self.assertEqual(reply_counter(reply1), ((3, 2),))
        self.assertEqual(oracle.stats(), {
            "sessions": 1,
            "round_evaluations": 2,
            "rounding_failures": 0,
            "inadmissible_entries": 0,
            "trace_records": 2,
        })

    def test_observation_replay_uses_complete_counters(self):
        observation = ExactObservation.create(
            source_class="stem:-1", control=4, member_hypotheses=[2],
            position_hypotheses=[(3, 5)],
            source_reply=np.asarray([1, 1, 2]),
            consumer_reply=np.asarray([7, 8, 8]),
            residual_reply=np.asarray([11, 12]),
            carrier="c0", primary_mode="carrier")
        self.assertTrue(observation.replays(
            np.asarray([2, 1, 1]), np.asarray([8, 7, 8]),
            np.asarray([12, 11])))
        self.assertFalse(observation.replays(
            np.asarray([2, 2, 1]), np.asarray([8, 7, 8]),
            np.asarray([12, 11])))

    def test_batch_replay_fails_closed_on_one_multiplicity_mismatch(self):
        observations = [
            ExactObservation.create(
                "j", 1, [0], [(0, 0)], [1, 1, 2], [3, 4]),
            ExactObservation.create(
                "j", 2, [0], [(0, 1)], [5, 6], [7, 7, 8]),
        ]

        def predictor(observation):
            if observation.control == 1:
                return {"source_reply": [2, 1, 1], "consumer_reply": [4, 3]}
            return {"source_reply": [6, 5], "consumer_reply": [7, 8, 8]}

        report = replay_observations(observations, predictor)
        self.assertFalse(report["success"])
        self.assertEqual(report["replayed"], 1)
        self.assertEqual(report["observations"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
