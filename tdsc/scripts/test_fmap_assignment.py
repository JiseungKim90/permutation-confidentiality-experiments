#!/usr/bin/env python3
"""Regression tests for certified global feature-map row assignment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


REPRO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_ROOT))

from run_completion import completion_columns_certified  # noqa: E402
from lib.fmap import conv_int  # noqa: E402
from lib.lta_run import recovery_record_is_certified  # noqa: E402
from lib.fmap_partial import (PartialAttack,
                              affine_code_is_injective,
                              assignment_query_counter,
                              augment_probe_collision_pixels,
                              assemble_from_candidates,
                              certify_with_separating_queries,
                              declared_lta_probe_range,
                              deterministic_effective_primary_completion,
                              deterministic_retained_marker_completion,
                              exchangeable_conv_coordinates,
                              exchangeable_write_is_class_constant,
                              find_injective_affine_code,
                              find_injective_affine_code_with_info,
                              find_injective_affine_pair_code,
                              g2_probe_augmentation_required,
                              homogeneous_group_channel_choices,
                              merge_certified_affine_subset,
                              nonexchangeable_probe_targets,
                              placements,
                              probe_collision_distinguishers,
                              probe_writable_mask,
                              refine_candidates_with_affine_code,
                              receptive_field_support,
                              retained_shortcut_positions,
                              separating_multiplacement_query,
                              sequential_lta_channel_subsets,
                              sequential_lta_query_bound,
                              unresolved_group_channel_choices)  # noqa: E402


def main() -> None:
    # The first row is globally forced to channel 1 because the second row can
    # occupy only channel 0.  The former per-channel greedy choice failed here.
    W, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0)]],
        [np.array([11]), np.array([22])], [0, 0], 2, 1, 1,
    )
    assert info["assignment_certified"]
    assert info["matching_failures"] == 0
    assert np.array_equal(W[:, 0], np.array([22, 11]))

    # With externally anchored output-channel labels, two different slopes that
    # can exchange slots induce different tensors and must remain uncertified.
    _, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0), (1, 0)]],
        [np.array([11]), np.array([22])], [0, 0], 2, 1, 1,
        include_intercepts=False,
    )
    assert not info["assignment_certified"]
    assert info["assignment_ambiguous_components"] == 1

    # Exchanging identical slopes changes no tensor entry and is safe.
    W, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0), (1, 0)]],
        [np.array([7]), np.array([7])], [0, 0], 2, 1, 1,
    )
    assert info["assignment_certified"]
    assert info["assignment_harmless_components"] == 1
    assert np.array_equal(W[:, 0], np.array([7, 7]))

    # Exact reply multisets distinguish the two otherwise exchangeable rows.
    # The observed values are 11+0 and 22+100, which only the identity matching
    # reproduces; set-membership alone cannot certify that global assignment.
    W, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0), (1, 0)]],
        [np.array([11]), np.array([22])], [0, 0], 2, 1, 1,
        evidence=[{"posof": {0: (0, 0)}, "u": np.array([1]),
                   "observed": {11: 1, 122: 1}}],
        bgmap=np.array([[[0]], [[100]]], dtype=np.int64),
        include_intercepts=False,
    )
    assert info["assignment_certified"]
    assert info["evidence_certified"]
    assert info["evidence_distinct_tensors"] == 1
    assert np.array_equal(W[:, 0], np.array([11, 22]))

    # With equal backgrounds the same multiset is compatible with both tensors,
    # so the certifier must retain the ambiguity.
    _, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0), (1, 0)]],
        [np.array([11]), np.array([22])], [0, 0], 2, 1, 1,
        evidence=[{"posof": {0: (0, 0)}, "u": np.array([1]),
                   "observed": {11: 1, 22: 1}}],
        bgmap=np.zeros((2, 1, 1), dtype=np.int64),
        include_intercepts=False,
    )
    assert not info["assignment_certified"]
    assert info["evidence_distinct_tensors"] == 2

    # When every independent single-pixel multiset is compatible with two
    # assignments, overlapping pixels expose which recovered taps add at a
    # common output coordinate.  The client can find such a query without any
    # private model access.
    slopes = [np.array([i + 1]) for i in range(9)]
    assign_a = list(range(9))
    assign_b = list(range(9))
    assign_b[0], assign_b[1] = assign_b[1], assign_b[0]
    sep = separating_multiplacement_query(
        assign_a, assign_b, slopes,
        np.zeros((1, 3, 3), dtype=np.int64),
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        1, 3, 3, 3, 1, 255, np.random.default_rng(7), tries=10,
    )
    assert sep is not None
    assert sep[2] != sep[3]

    # Extra coordinates from a preceding partial frame may expose only some
    # input channels.  The separating query must keep every unlocated channel
    # at zero while still using the located coordinate as evidence.
    masked_slopes = [np.array([0, 1]), np.array([0, 2])]
    masked_slopes.extend(np.array([0, 0]) for _ in range(7))
    sep = separating_multiplacement_query(
        assign_a, assign_b, masked_slopes,
        np.zeros((1, 3, 3), dtype=np.int64),
        [(0, 0), (0, 1)], 1, 3, 3, 3, 2, 255,
        np.random.default_rng(17), tries=10,
        channel_masks={(0, 0): np.array([False, True]),
                       (0, 1): np.array([False, True])},
    )
    assert sep is not None
    assert sep[2] != sep[3]
    assert all(int(value[0]) == 0 for value in sep[0].values())

    # A whole-channel swap is invisible while both channels have the same
    # retained-input background.  An alternative retained input can separate
    # those backgrounds; evidence must be checked against the background that
    # was active for that query, not the original fixed one.
    channel_cands = [[(0, 0), (1, 0)], [(0, 0), (1, 0)]]
    channel_slopes = [np.array([11]), np.array([22])]
    fixed_bg = np.zeros((2, 1, 2), dtype=np.int64)
    initial = assemble_from_candidates(
        channel_cands, channel_slopes, [0, 0], 2, 1, 1,
        evidence=[{"terms": [{"posof": {0: (0, 0)},
                                "u": np.array([1])}],
                   "observed": {11: 1, 22: 1}}],
        bgmap=fixed_bg, include_intercepts=False,
    )
    assert not initial[2]["assignment_certified"]
    alternative_bg = np.array([[[0, 0]], [[100, 100]]], dtype=np.int64)
    alt_terms = [{"posof": {0: (0, 0)}, "u": np.array([1])}]

    def alternative_query(a, b):
        pa = assignment_query_counter(
            a, channel_slopes, alternative_bg, 1, alt_terms)
        pb = assignment_query_counter(
            b, channel_slopes, alternative_bg, 1, alt_terms)
        assert pa != pb
        identity = [0, 1]
        return {"terms": alt_terms,
                "observed": assignment_query_counter(
                    identity, channel_slopes, alternative_bg, 1, alt_terms),
                "bgmap": alternative_bg, "pred_a": pa, "pred_b": pb,
                "source": "retained-input"}

    _, _, context_info, context_queries = certify_with_separating_queries(
        channel_cands, channel_slopes, [0, 0], 2, 1, fixed_bg,
        [(0, 0), (0, 1)], 1, 1, 1, 2, 1, 255,
        [{"terms": [{"posof": {0: (0, 0)}, "u": np.array([1])}],
          "observed": {11: 1, 22: 1}}],
        initial, lambda _pixels, _terms: np.array([11, 22]),
        np.random.default_rng(8), include_intercepts=False,
        search_tries=2, alternative_query=alternative_query,
    )
    assert context_queries == 1
    assert context_info["assignment_certified"]
    assert context_info["separating_query_sources"] == ["retained-input"]

    # A stride-2 conv1 probe may use only odd pixels, which the 1x1 shortcut
    # never samples.  The retained-context search must add the controllable
    # even coordinate instead of merely redrawing the old probe values.
    old_probe_positions = [(1, 1), (0, 15), (15, 0), (15, 15)]
    shortcut_positions = retained_shortcut_positions(
        [(0, 0), (0, 1), (1, 0), (1, 1)], 2, 16, 16,
        [(0, 0), (0, 1), (1, 0), (1, 1)])
    assert shortcut_positions == [(0, 0)]
    assert not set(shortcut_positions).intersection(old_probe_positions)

    # A dead 2x2 kernel can collapse every recovered row onto the same apparent
    # tap.  Since all four slopes are zero, assigning them to the four taps is
    # tensor-identical and must not collapse the following network frame.
    W, _, info = assemble_from_candidates(
        [[(0, 0)]] * 4,
        [np.array([0])] * 4, [3] * 4, 1, 1, 2,
    )
    assert info["assignment_certified"]
    assert info["homogeneous_channels_relaxed"] == 1
    assert np.array_equal(W, np.zeros((1, 4), dtype=np.int64))

    # Two channels can share both their bias and an all-zero 3x3 tensor.  A
    # linkage query then has no informative value by construction.  Expose all
    # 18 exchangeable slots to the global matcher; arbitrary row partitions are
    # harmless because every feasible assignment induces the same two tensors.
    slopes = [np.array([0], dtype=np.int64)] * 18
    relaxed = homogeneous_group_channel_choices(
        list(range(18)), slopes, 9, 0)
    assert relaxed is not None
    assert homogeneous_group_channel_choices(
        list(range(17)), slopes, 9, 0) is None
    mixed_slopes = list(slopes)
    mixed_slopes[-1] = np.array([1], dtype=np.int64)
    assert homogeneous_group_channel_choices(
        list(range(18)), mixed_slopes, 9, 0) is None
    choices, channels = relaxed
    assert channels == [0, 1]
    candidates = [[(ci, tap) for ci in choices[i] for tap in range(9)]
                  for i in range(18)]
    W, b, info = assemble_from_candidates(
        candidates, slopes, [-7] * 18, 2, 1, 3)
    assert info["assignment_certified"]
    assert info["matching_failures"] == 0
    assert info["assignment_harmless_components"] == 1
    assert np.array_equal(W, np.zeros((2, 9), dtype=np.int64))
    assert np.array_equal(b, np.array([-7, -7]))

    # If equal-bias channels are not tensor-identical, a failed local linkage
    # attempt must not invent a row partition.  Expose both channel labels and
    # let exact transcript evidence select the tensor.
    choices, channels = unresolved_group_channel_choices([0, 1], 1, 0)
    assert channels == [0, 1]
    candidates = [[(ci, 0) for ci in choices[i]] for i in range(2)]
    W, _, info = assemble_from_candidates(
        candidates, [np.array([11]), np.array([22])], [5, 5], 2, 1, 1,
        evidence=[{"posof": {0: (0, 0)}, "u": np.array([1]),
                   "observed": {16: 1, 122: 1}}],
        bgmap=np.array([[[5]], [[100]]], dtype=np.int64),
        include_intercepts=False,
    )
    assert info["assignment_certified"]
    assert info["evidence_certified"]
    assert np.array_equal(W[:, 0], np.array([11, 22]))

    # With no external channel-anchored background, swapping two complete
    # equal-bias output rows is exactly the hidden output permutation symmetry
    # and must be accepted as one canonical tensor class.
    W, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0), (1, 0)]],
        [np.array([11]), np.array([22])], [5, 5], 2, 1, 1,
        evidence=[{"posof": {0: (0, 0)}, "u": np.array([1]),
                   "observed": {16: 1, 27: 1}}],
        bgmap=np.full((2, 1, 1), 5, dtype=np.int64),
    )
    assert info["assignment_certified"]
    assert info["evidence_distinct_tensors"] == 1
    assert sorted(W[:, 0].tolist()) == [11, 22]

    # Row-permutation invariance must not collapse a partial tap exchange.  The
    # two matchings below produce different multisets of complete 2x2 kernels.
    tap_candidates = [[(0, 0), (1, 0)], [(0, 1)], [(0, 2)], [(0, 3)],
                      [(0, 0), (1, 0)], [(1, 1)], [(1, 2)], [(1, 3)]]
    _, _, info = assemble_from_candidates(
        tap_candidates,
        [np.array([v]) for v in [11, 1, 2, 3, 22, 4, 5, 6]],
        [5] * 8, 2, 1, 2,
    )
    assert not info["assignment_certified"]
    assert info["assignment_ambiguous_components"] == 1

    # Low-bit affine codes are accepted only after exact injectivity is checked.
    # Duplicate affine rows may share a label; distinct rows may not.
    code_slopes = [np.array([0, 0]), np.array([1, 0]), np.array([1, 0])]
    code_intercepts = [0, 0, 0]
    assert not affine_code_is_injective(
        code_slopes, code_intercepts, np.array([0, 0]))
    code, attempts = find_injective_affine_code(
        code_slopes, code_intercepts, 3)
    assert attempts > 0
    assert affine_code_is_injective(code_slopes, code_intercepts, code)
    rejected, attempts, rejected_info = find_injective_affine_code_with_info(
        code_slopes, code_intercepts, 3,
        accept_code=lambda _code, _maximum: False)
    assert rejected is None
    assert attempts == 8 * 4 * 5
    assert rejected_info["work_bound"] > 0

    # Nine boundary multiplicities invert to one exact tap for every row.
    tap_slopes = [np.array([tap + 1]) for tap in range(9)]
    tap_intercepts = [0] * 9
    tap_candidates = [[(0, tap) for tap in range(9)] for _ in range(9)]

    def membership_query(_pm, taps, _posof, query_code):
        return np.asarray([
            int(np.dot(tap_slopes[tap], query_code)) for tap in taps
        ], dtype=np.int64)

    narrowed, queries, _evidence = refine_candidates_with_affine_code(
        tap_candidates, tap_slopes, tap_intercepts,
        np.zeros((1, 4, 4), dtype=np.int64), placements(4, 4),
        1, 3, 4, 4, np.array([1]), membership_query)
    assert queries == 9
    assert narrowed == [[(0, tap)] for tap in range(9)]

    # The extraction query returns (kept, bgmap, effective code).  A fully
    # writable placement is accepted; a masked code entry is refused.
    def tuple_query(pm, taps, posof, query_code):
        return (membership_query(pm, taps, posof, query_code),
                np.zeros((1, 4, 4), dtype=np.int64),
                np.asarray(query_code, dtype=np.int64))

    narrowed, queries, _evidence = refine_candidates_with_affine_code(
        [list(candidate) for candidate in tap_candidates], tap_slopes,
        tap_intercepts, np.zeros((1, 4, 4), dtype=np.int64),
        placements(4, 4), 1, 3, 4, 4, np.array([1]), tuple_query)
    assert queries == 9
    assert narrowed == [[(0, tap)] for tap in range(9)]

    def masked_query(pm, taps, posof, query_code):
        return (membership_query(pm, taps, posof, query_code),
                np.zeros((1, 4, 4), dtype=np.int64),
                np.zeros_like(np.asarray(query_code, dtype=np.int64)))

    try:
        refine_candidates_with_affine_code(
            [list(candidate) for candidate in tap_candidates], tap_slopes,
            tap_intercepts, np.zeros((1, 4, 4), dtype=np.int64),
            placements(4, 4), 1, 3, 4, 4, np.array([1]), masked_query)
    except RuntimeError as error:
        assert "not fully writable" in str(error)
    else:
        raise AssertionError("masked affine membership code was accepted")

    first, second, pair_attempts = find_injective_affine_pair_code(
        [np.array([0]), np.array([1]), np.array([2])], [5, 5, 9],
        [0, 1, 2], 20)
    assert pair_attempts > 0
    assert first is not None and second is not None

    # Sequential low-bit LTA joins a later channel subset by an exact code over
    # already certified rows.  Rows sharing an identifier have identical
    # prefixes, so arbitrary stable suffix pairing preserves the affine-row set.
    prefix_weights = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.int64)
    prefix_biases = np.array([2, 2, 3], dtype=np.int64)
    identifier_code = np.array([4, 5], dtype=np.int64)
    subset_weights = np.array([[30, 31], [20, 21], [10, 11]], dtype=np.int64)
    subset_identifiers = np.array([8, 6, 6], dtype=np.int64)
    merged, merged_biases = merge_certified_affine_subset(
        prefix_weights, prefix_biases, subset_weights, subset_identifiers,
        identifier_code)
    assert np.array_equal(merged_biases, prefix_biases)
    assert np.array_equal(merged, np.array([
        [1, 0, 10, 11], [1, 0, 20, 21], [0, 1, 30, 31]],
        dtype=np.int64))
    subsets = sequential_lta_channel_subsets(64)
    assert [len(subset) for subset in subsets] == [16, 8, 8, 8, 8, 8, 8]
    assert np.array_equal(np.concatenate(subsets), np.arange(64))
    assert sequential_lta_query_bound(subsets, 3) == 1334
    assert 26 + 6 * 3 * 64 + sequential_lta_query_bound(subsets, 3) == 2512
    try:
        merge_certified_affine_subset(
            prefix_weights, prefix_biases, subset_weights,
            np.array([8, 6, 7], dtype=np.int64), identifier_code)
    except RuntimeError as error:
        assert "multiplicities" in str(error)
    else:
        raise AssertionError("mismatched sequential identifiers were accepted")

    # The low-bit path completely enumerates the finite SCC without a cutoff.
    # A tensor-distinct SCC remains fail-closed after that complete check.
    _, _, info = assemble_from_candidates(
        [[(0, 0), (1, 0)], [(0, 0), (1, 0)]],
        [np.array([11]), np.array([22])], [0, 0], 2, 1, 1,
        evidence=[{"posof": {0: (0, 0)}, "u": np.array([1]),
                   "observed": {11: 1, 22: 1}}],
        bgmap=np.zeros((2, 1, 1), dtype=np.int64),
        include_intercepts=False, assignment_node_budget=None)
    assert not info["assignment_certified"]
    assert info["evidence_search_nodes"] > 0
    assert not info["evidence_search_exhausted"]

    # Change counters are diagnostic: exact all-zero columns still certify.
    assert completion_columns_certified({
        "w1_columns_certified": True,
        "shortcut_columns_certified": True,
        "w1_changed_coefficients": 0,
        "shortcut_changed_coefficients": 0,
    })
    assert not completion_columns_certified({
        "w1_columns_certified": False,
        "shortcut_columns_certified": True,
    })

    # Four three-channel probe pixels use the P-derived range, not A=15.
    probe_range = declared_lta_probe_range(15, 3, 16, 12, 4, 30)
    assert probe_range["query_max"] == 389
    assert probe_range["classification"] == "extractor-change"
    window_range = declared_lta_probe_range(15, 3, 16, 27, 4, 30)
    assert window_range["query_max"] == 173

    # Row-0 outputs are exchangeable when only the padded top kernel row is nonzero.
    top_only = np.zeros((1, 27), dtype=np.int64)
    top_only[0, 0:3] = np.array([1, 1, 0])
    exchangeable = exchangeable_conv_coordinates(
        top_only, np.array([6]), 32, 32, 1, 3, 32, 32,
        np.array([0, 1, 31], dtype=np.int64))
    assert set(exchangeable) == {0, 1, 31}
    assert all(len(members) == 32 for members in exchangeable.values())
    required = [(1, 1), (0, 0), (0, 31), (31, 0), (31, 31),
                (0, 1), (1, 0)]
    assert len(receptive_field_support(required, 32, 32, 1, 3)) == 21

    # The frame gate accepts exact exchangeable classes without weakening v1.
    assert recovery_record_is_certified({
        "kind": "fc", "readout": "synthetic",
        "probe_verified": True,
        "probe_complete_frame_required": True,
        "probe_needed_all_located": False,
        "probe_location_or_exchangeability_complete": True,
    })

    # A needed-coordinate collision is augmented by a pixel on which the two
    # recovered affine coordinate rows differ.  This is the ResNet-56 geometry.
    kernel = np.zeros((1, 3, 9), dtype=np.int64)
    kernel[0, :, 3] = np.array([-3, -5, -2])
    kernel[0, :, 4] = np.array([-3, -5, -2])
    pred = np.arange(32 * 32, dtype=np.int64)
    left = 1 * 32 + 1
    right = 1 * 32 + 2
    pred[right] = pred[left]
    installed = [(1, 1), (0, 31), (31, 0), (31, 31)]
    extra = probe_collision_distinguishers(
        kernel.reshape(1, 27), 32, 32, 1, 3, 32, 32, pred,
        np.array([left]), installed)
    assert (1, 0) in extra

    # An incomplete diagnostic frame does not trigger G2 when downstream
    # completeness is not required, preserving the v1 RNG stream byte-for-byte.
    incomplete_mask = np.array([True, False], dtype=bool)
    assert not g2_probe_augmentation_required(
        0, False, incomplete_mask, np.array([0, 1]), {})
    assert g2_probe_augmentation_required(
        0, True, incomplete_mask, np.array([0, 1]), {})
    assert not g2_probe_augmentation_required(
        0, True, incomplete_mask, np.array([0, 1]), {1: [1, 2]})
    assert not g2_probe_augmentation_required(
        16, True, incomplete_mask, np.array([0, 1]), {})
    assert np.array_equal(
        nonexchangeable_probe_targets(np.array([0, 1, 2]), {1: [1, 3]}),
        np.array([0, 2]))

    # A complete v1 probe takes the exact no-op branch: no score callback and no
    # random draw are made, so successful models keep their original RNG stream.
    no_op_best = (
        1, [np.zeros(3, dtype=np.int64)], np.array([7], dtype=np.int64),
        np.array([True]), np.zeros((3, 3, 3), dtype=np.int64))

    def forbidden_draw(_pixel):
        raise AssertionError("no-op augmentation consumed randomness")

    def forbidden_score(_support, _values, _needed):
        raise AssertionError("no-op augmentation rescored a complete probe")

    no_op_support, no_op_after, no_op_added, no_op_draws = (
        augment_probe_collision_pixels(
            np.zeros((1, 27), dtype=np.int64), 3, 3, 1, 3, 1, 1,
            [(1, 1)], no_op_best, np.array([0], dtype=np.int64),
            forbidden_draw, forbidden_score, 8))
    assert no_op_support == [(1, 1)]
    assert no_op_after is no_op_best
    assert no_op_added == []
    assert no_op_draws == 0

    # On the diagnosed tied-tap geometry, the augmentation appends a separating
    # receptive-field pixel and redraws only its value until both targets locate.
    tied_mask = np.ones(pred.size, dtype=bool)
    tied_mask[[left, right]] = False
    active_best = (
        0, [np.zeros(3, dtype=np.int64) for _ in installed], pred.copy(),
        tied_mask, np.zeros((3, 32, 32), dtype=np.int64))
    draw_calls = []

    def one_draw(pixel):
        draw_calls.append(tuple(pixel))
        return np.array([1, 0, 0], dtype=np.int64)

    def synthetic_score(support, values, targets):
        candidate = pred.copy()
        if len(support) > len(installed):
            candidate[right] += int(np.sum(values[-1]))
        _unique, inverse, counts = np.unique(
            candidate, return_inverse=True, return_counts=True)
        mask = counts[inverse] == 1
        return (int(mask[targets].sum()), candidate, mask,
                np.zeros((3, 32, 32), dtype=np.int64))

    active_support, active_after, active_added, active_draws = (
        augment_probe_collision_pixels(
            kernel.reshape(1, 27), 32, 32, 1, 3, 32, 32, installed,
            active_best, np.array([left, right], dtype=np.int64),
            one_draw, synthetic_score, 8))
    assert active_added
    assert active_support[-1] == active_added[-1]
    assert active_after[0] == 2
    assert active_draws == 1
    assert len(draw_calls) == 1

    # G2 must compare only channels that draw_vector can actually write.  With a
    # complete mask this is the unchanged stem selection; masking the sole
    # differing channel removes that ineffective candidate.
    masked_kernel = np.zeros((1, 3, 9), dtype=np.int64)
    masked_kernel[0, 0, 3] = -3
    masked_kernel[0, 0, 4] = -3
    unmasked_selection = probe_collision_distinguishers(
        masked_kernel.reshape(1, 27), 32, 32, 1, 3, 32, 32, pred,
        np.array([left]), installed)
    complete_selection = probe_collision_distinguishers(
        masked_kernel.reshape(1, 27), 32, 32, 1, 3, 32, 32, pred,
        np.array([left]), installed,
        default_input_mask=np.ones(3, dtype=bool))
    blocked_selection = probe_collision_distinguishers(
        masked_kernel.reshape(1, 27), 32, 32, 1, 3, 32, 32, pred,
        np.array([left]), installed,
        default_input_mask=np.array([False, True, True]))
    assert complete_selection == unmasked_selection
    assert (1, 0) in complete_selection
    assert blocked_selection == []

    # The complete residual certificate includes the shortcut Jacobian.  A
    # padded right tap makes these right-edge rows equal on the primary branch,
    # but the 661-scaled shortcut makes all three affine functions distinct.
    residual_W = np.zeros((17, 9), dtype=np.int64)
    residual_W[16, 5] = 1
    residual_b = np.arange(17, dtype=np.int64)
    residual_S = np.zeros((17, 1), dtype=np.int64)
    residual_S[16, 0] = 661
    right_edge = np.array([
        16 * 16 * 16 + 0 * 16 + 15,
        16 * 16 * 16 + 1 * 16 + 15,
        16 * 16 * 16 + 15 * 16 + 15,
    ], dtype=np.int64)
    main_only = exchangeable_conv_coordinates(
        residual_W, residual_b, 16, 16, 1, 3, 16, 16, right_edge)
    complete_residual = exchangeable_conv_coordinates(
        residual_W, residual_b, 16, 16, 1, 3, 16, 16, right_edge,
        variable_branches=[{"W": residual_S, "H": 16, "Win": 16,
                            "stride": 1, "k": 1}])
    assert set(main_only) == set(int(index) for index in right_edge)
    assert complete_residual == {}
    synthetic_class = {0: [0, 1, 2]}
    assert exchangeable_write_is_class_constant(
        np.array([7, 7, 7]), synthetic_class)
    assert not exchangeable_write_is_class_constant(
        np.array([7, 8, 7]), synthetic_class)
    writer = PartialAttack(None, 255, None)
    class_spec = {"in_shape": (1, 1, 3), "frame": 4}
    class_loc = {4: np.array([0, 1, 2], dtype=np.int64)}
    class_metadata = {4: ((0, 1, 2),)}
    assert np.array_equal(
        writer._client_vector(
            class_spec, ("canonmap", np.array([[[7, 7, 7]]])),
            class_loc, class_metadata),
        np.array([7, 7, 7]))
    try:
        writer._client_vector(
            class_spec, ("canonmap", np.array([[[7, 8, 7]]])),
            class_loc, class_metadata)
    except RuntimeError as exc:
        assert "not constant" in str(exc)
    else:
        raise AssertionError("non-class-constant downstream write was accepted")

    # The diagnosed deeper-only path reached the strict check above because a
    # membership probe treated an exchangeable input coordinate as independently
    # writable.  The planner now excludes the complete class before constructing
    # that probe, so its eventual client vector remains class-constant.
    diagnosed_probe = {
        "locatable": np.array([True, True, True]),
        "exchangeable_classes": ((0, 1, 2),),
    }
    writable = probe_writable_mask(diagnosed_probe, (1, 1, 3))
    assert not writable.any()
    masked_plan = np.array([[[7, 8, 7]]], dtype=np.int64)
    masked_plan[~writable] = 0
    assert np.array_equal(
        writer._client_vector(
            class_spec, ("canonmap", masked_plan), class_loc, class_metadata),
        np.zeros(3, dtype=np.int64))

    # Deterministic primary completion enumerates a writable coordinate and does
    # not advance the attack RNG stream.
    primary_W = np.array([[1]], dtype=np.int64)
    primary_b = np.array([0], dtype=np.int64)
    primary_pred = np.array([0, 0], dtype=np.int64)
    primary_best = (
        0, [], primary_pred, np.array([False, False]),
        np.zeros((1, 1, 2), dtype=np.int64))

    def primary_score(primary_support, primary_values, primary_targets):
        primary_map = np.zeros((1, 1, 2), dtype=np.int64)
        for primary_pixel, primary_value in zip(
                primary_support, primary_values):
            primary_map[:, primary_pixel[0], primary_pixel[1]] = primary_value
        primary_prediction = conv_int(
            primary_map, primary_W, primary_b, 1, 1).reshape(-1)
        _u, primary_inverse, primary_counts = np.unique(
            primary_prediction, return_inverse=True, return_counts=True)
        primary_mask = primary_counts[primary_inverse] == 1
        return (int(primary_mask[primary_targets].sum()), primary_prediction,
                primary_mask, primary_map)

    no_draw_rng = np.random.default_rng(20261217)
    rng_before = repr(no_draw_rng.bit_generator.state)
    primary_support, primary_after, primary_entries = (
        deterministic_effective_primary_completion(
            primary_W, 1, 2, 1, 1, 1, 2, [], primary_best,
            np.array([0, 1]), primary_score, 255,
            default_input_mask=np.array([True])))
    assert primary_support
    assert primary_after[0] == 2
    assert primary_entries[0]["value"] == 1
    assert repr(no_draw_rng.bit_generator.state) == rng_before

    # A retained marker is accepted only when it is located in the preceding
    # frame and preserves every existing primary write.  With no located source
    # coordinate the same construction fails closed.
    marker_W = np.zeros((1, 1), dtype=np.int64)
    marker_b = np.array([0], dtype=np.int64)
    marker_best = (
        0, [], np.zeros(4, dtype=np.int64),
        np.zeros(4, dtype=bool), np.zeros((1, 2, 2), dtype=np.int64))
    marker_kwargs = dict(
        W=marker_W, b=marker_b, H=2, Win=2, stride=1, k=1,
        Ho=2, Wo=2, best=marker_best, needed=np.array([0]),
        carrier_map=np.zeros((1, 2, 2), dtype=np.int64),
        carrier_W=np.array([[1]], dtype=np.int64),
        carrier_b=np.array([0], dtype=np.int64),
        carrier_stride=1, carrier_k=1,
        shortcut_W=np.array([[661]], dtype=np.int64),
        shortcut_H=2, shortcut_Win=2, shortcut_stride=1, shortcut_k=1,
        activation_max=255)
    marker_after, _carrier, marker_carrier_pred, marker_entries = (
        deterministic_retained_marker_completion(
            **marker_kwargs,
            previous_locatable=np.ones((1, 2, 2), dtype=bool)))
    assert marker_after[0] == 1
    assert marker_entries[0]["value"] == 1
    assert marker_carrier_pred.shape == (4,)
    failed_after, _carrier, _carrier_pred, failed_entries = (
        deterministic_retained_marker_completion(
            **marker_kwargs,
            previous_locatable=np.zeros((1, 2, 2), dtype=bool)))
    assert failed_after[0] == 0
    assert failed_entries == []
    assert repr(no_draw_rng.bit_generator.state) == rng_before


if __name__ == "__main__":
    main()
