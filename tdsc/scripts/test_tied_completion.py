#!/usr/bin/env python3
import copy
from types import SimpleNamespace
import unittest

import numpy as np

from run_completion import (
    TIED_ATTEMPT_BOUND,
    decode_unique_shortcut_signature,
    finalise_tied_member_columns,
    strict_structural_certificate,
    tensor_identical_row_permutations,
    tied_session_bound,
)
from lib.verify import canonical_column_matrix


def swap_conv_input_channels(weight, left=0, right=1):
    value = np.asarray(weight, dtype=np.int64).copy()
    first = value[:, left * 9:(left + 1) * 9].copy()
    value[:, left * 9:(left + 1) * 9] = value[:, right * 9:(right + 1) * 9]
    value[:, right * 9:(right + 1) * 9] = first
    return value


def tiny_internal_tie_network():
    stem = {
        "W": np.asarray([[1], [2]], dtype=np.int64),
        "b": np.asarray([0, 1], dtype=np.int64),
        "eta": 1.0,
    }
    w1 = np.zeros((2, 18), dtype=np.int64)
    w2 = np.zeros((2, 18), dtype=np.int64)
    w2[0, 4], w2[0, 13] = 1, 2
    w2[1, 4], w2[1, 13] = 3, 5
    block = {
        "name": "layer1.0",
        "W1": w1,
        "b1": np.zeros(2, dtype=np.int64),
        "eta1": 1.0,
        "W2": w2,
        "b2": np.asarray([7, 11], dtype=np.int64),
        "S": np.eye(2, dtype=np.int64),
        "bs": np.zeros(2, dtype=np.int64),
        "eta": 1.0,
        "shortcut": "identity",
        "C_in": 2,
        "C_out": 2,
    }
    fc = {
        "W": np.asarray([[1, 2], [3, 7], [5, 11]], dtype=np.int64),
        "b": np.asarray([0, 1, 2], dtype=np.int64),
    }
    private = SimpleNamespace(A=255, stem=stem, blocks=[block], fc=fc)
    return private, copy.deepcopy(private)


class TiedCompletionTests(unittest.TestCase):
    def test_tied_attempt_and_e1_session_bounds(self):
        self.assertEqual(TIED_ATTEMPT_BOUND, 65536)
        self.assertEqual(
            tied_session_bound((1, 2, 4, 8, 15), aggregate_carriers=4),
            65564)

    def candidate_sets(self, left, right):
        left = np.asarray(left, dtype=np.int64)
        right = np.asarray(right, dtype=np.int64)
        candidates = {}
        for member, column in ((4, left), (7, right)):
            for index, value in enumerate(column.reshape(-1).tolist()):
                candidates[(member, index)] = {int(value)}
        return left + right, candidates

    def test_tied_pair_with_distinct_columns(self):
        left = np.asarray([[1, -2, 3], [0, 4, -1]], dtype=np.int64)
        right = np.asarray([[-3, 2, 0], [5, -4, 1]], dtype=np.int64)
        aggregate, candidates = self.candidate_sets(left, right)
        completed = finalise_tied_member_columns(
            aggregate, candidates, [4, 7])
        self.assertTrue(np.array_equal(completed[4], left))
        self.assertTrue(np.array_equal(completed[7], right))

    def test_tied_pair_with_equal_columns(self):
        column = np.asarray([[0, 0, 0], [2, -1, 3]], dtype=np.int64)
        aggregate, candidates = self.candidate_sets(column, column)
        completed = finalise_tied_member_columns(
            aggregate, candidates, [4, 7])
        self.assertTrue(np.array_equal(completed[4], column))
        self.assertTrue(np.array_equal(completed[7], column))

    def test_accidental_zero_signature_is_rejected(self):
        signature = ((9, -1), (23, 1))
        table = {signature: (3, 5, 7)}
        with self.assertRaisesRegex(RuntimeError, "accidental"):
            decode_unique_shortcut_signature(table, {signature}, signature)
        self.assertEqual(
            decode_unique_shortcut_signature(table, set(), signature),
            (3, 5, 7))

    def test_evaluator_accepts_only_a_permutation_not_an_aggregate(self):
        stem_w = np.zeros((2, 3), dtype=np.int64)
        stem_b = np.zeros(2, dtype=np.int64)
        permutations = tensor_identical_row_permutations(
            stem_w, stem_b, stem_w, stem_b)
        self.assertEqual(len(permutations), 2)
        expected_downstream = np.asarray([[1, 2]], dtype=np.int64)
        recovered_swapped = np.asarray([[2, 1]], dtype=np.int64)
        recovered_aggregate = np.asarray([[3, 0]], dtype=np.int64)
        self.assertTrue(any(np.array_equal(
            recovered_swapped,
            canonical_column_matrix(expected_downstream, permutation, 1))
            for permutation in permutations))
        self.assertFalse(any(np.array_equal(
            recovered_aggregate,
            canonical_column_matrix(expected_downstream, permutation, 1))
            for permutation in permutations))

    def test_tensor_distinct_stem_rows_have_no_permitted_fallback(self):
        recovered_w = np.asarray([[0, 0], [1, 0]], dtype=np.int64)
        expected_w = np.asarray([[0, 0], [2, 0]], dtype=np.int64)
        biases = np.zeros(2, dtype=np.int64)
        self.assertEqual(
            tensor_identical_row_permutations(
                recovered_w, biases, expected_w, biases), [])

    def test_internal_tied_rows_accept_alternative_coherent_assignment(self):
        private, recovered = tiny_internal_tie_network()
        recovered.blocks[0]["W2"] = swap_conv_input_channels(
            recovered.blocks[0]["W2"])
        certificate = strict_structural_certificate(private, recovered)
        self.assertTrue(certificate["success"], certificate)
        self.assertGreaterEqual(certificate["enumeration_assignments_tested"], 4)

    def test_internal_tied_rows_reject_altered_downstream_entry(self):
        private, recovered = tiny_internal_tie_network()
        recovered.blocks[0]["W2"] = swap_conv_input_channels(
            recovered.blocks[0]["W2"])
        recovered.blocks[0]["W2"][0, 4] += 1
        certificate = strict_structural_certificate(private, recovered)
        self.assertFalse(certificate["success"])

    def test_recovered_row_equal_to_no_true_row_is_rejected(self):
        private, recovered = tiny_internal_tie_network()
        recovered.blocks[0]["W1"][0, 0] = 1
        certificate = strict_structural_certificate(private, recovered)
        self.assertFalse(certificate["success"])

    def test_shared_residual_output_frame_is_backtracked_coherently(self):
        private, recovered = tiny_internal_tie_network()
        for net in (private, recovered):
            net.blocks[0]["S"] = np.ones((2, 2), dtype=np.int64)
            net.blocks[0]["W2"][1] = net.blocks[0]["W2"][0]
            net.blocks[0]["b2"][:] = 7
        recovered.fc["W"] = recovered.fc["W"][:, [1, 0]]
        certificate = strict_structural_certificate(private, recovered)
        self.assertTrue(certificate["success"], certificate)

    def test_internal_tie_enumeration_bound_fails_closed(self):
        private, recovered = tiny_internal_tie_network()
        certificate = strict_structural_certificate(
            private, recovered, enumeration_bound=1)
        self.assertFalse(certificate["success"])
        self.assertTrue(certificate["enumeration_bound_exceeded"])
        self.assertEqual(certificate["unresolved_layer"], "layer1.0.conv1")
        self.assertEqual(certificate["parameter_records_checked"], 5)
        self.assertLess(certificate["parameter_records_successful"], 5)

    def test_non_singleton_member_fails_closed(self):
        left = np.asarray([[1, 2]], dtype=np.int64)
        right = np.asarray([[3, 4]], dtype=np.int64)
        aggregate, candidates = self.candidate_sets(left, right)
        candidates[(4, 1)] = {2, 5}
        with self.assertRaisesRegex(RuntimeError, "not singleton"):
            finalise_tied_member_columns(aggregate, candidates, [4, 7])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TiedCompletionTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
