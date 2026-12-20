#!/usr/bin/env python3
"""Process-isolated completion of tied-class columns in the P050 R3 attack.

The canonical extractor recovers all affine rows that can be driven through
uniquely located reply coordinates.  Its current implementation writes zero to
an unresolved reply class.  That is unnecessarily restrictive: if several
canonical coordinates have the same predicted reply value, a client can still
write one common value to the entire class.

This experiment starts from the process-isolated 29-record artifact.  The
attacker discovers constant-zero stem channels from that artifact alone.  It
then builds class-constant first-block inputs, varies one tied class over a
public set of activation values, and reads the slopes of uniquely anchored
output coordinates.  Nine boundary masks invert a 3x3 kernel (their integer
matrix is unimodular, with determinant +1 or -1); a single anchored coordinate
recovers a 1x1
shortcut coefficient.  A third process, launched only after the oracle and
attacker exit, checks every round map in one coherent channel gauge and compares
10,000 logits.

The private checkpoint and CIFAR data are never opened by the attacker process.
The oracle transport is inherited from run_extraction and uses
raw byte messages only.
"""

from __future__ import print_function

from collections import Counter, defaultdict
import copy
import itertools
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from fractions import Fraction

import numpy as np

from _bootstrap import DATA, RESULTS
from lib import fmap_partial as fp
from lib.completion_impulse import (
    LabelledImpulseObservation,
    adaptive_primary_mode,
    blocked_by_accidental,
    shortcut_class_assignment,
    solve_labelled_member,
    stride_impulse_entries,
)
from lib.completion_planner import (
    FreshCarrierPool,
    choose_public_image,
    control_bank,
    control_limit,
    fresh_verification_record,
)
from lib.completion_ledger import (
    deterministic_closure,
    recorded_outcome_d,
    reconcile_reported_inventory,
    repartition_pending_sources,
    source_tensor,
    verifier_owned_edge_inventory,
)
from lib.fmap import conv_int
from lib.verify import canonical_column_matrix, frame_check
from run_extraction import (
    RpcOracleView,
    audit_attacker_view,
    canonical_json,
    install_data_guard,
    jsonable,
    load_network,
    model_digest,
    oracle_worker,
    open_stage_diagnostics,
    remove_private_environment_for_spawn,
    restore_private_environment,
    save_network,
    secret_nonzero_count,
    sha256_bytes,
    sha256_file,
    stage_progress,
    close_stage_diagnostics,
    forbidden_attacker_roots,
    run_binding_from_environment,
    terminate_child,
    verify_file_sha256,
    wait_for_child,
    zero_network_from_manifest,
)


RUN_NAME = os.environ.get(
    "TDSC_CLASS_RUN", "tdsc-completion")
OUT_DIR = os.path.join(RESULTS, "provenance", RUN_NAME)
SOURCE_RUN = os.environ.get(
    "TDSC_CLASS_SOURCE", "tdsc-extraction")
SOURCE_DIR = os.path.join(RESULTS, "provenance", SOURCE_RUN)
W_BITS = int(os.environ.get("TDSC_CLASS_WBITS", "8"))
MODEL_ARCH = os.environ.get("TDSC_MODEL_ARCH", "resnet20").lower()
INTEGER_MODEL_DIR = os.environ.get("TDSC_INTEGER_MODEL_DIR", "")
N_TEST = int(os.environ.get("TDSC_CLASS_NTEST", "10000"))
SEARCH_LIMIT = int(os.environ.get("TDSC_CLASS_SEARCH", "256"))
MIN_MARKER_COVER = int(os.environ.get("TDSC_CLASS_COVER", "2"))
SHORTCUT_CARRIER_REPEATS = int(os.environ.get("TDSC_CLASS_SREPEATS", "2"))
TRACE_ARITHMETIC = bool(int(os.environ.get("TDSC_CLASS_TRACE", "0")))
SKIP_EVALUATOR = bool(int(os.environ.get("TDSC_CLASS_SKIP_EVAL", "0")))
ATTACKER_TIMEOUT = float(os.environ.get("TDSC_CLASS_ATTACK_TIMEOUT", "1800"))
EVALUATOR_TIMEOUT = float(os.environ.get("TDSC_CLASS_EVAL_TIMEOUT", "1800"))
CONTROL_VALUES = tuple(int(value) for value in os.environ.get(
    "TDSC_CLASS_VALUES", "1,2,4,8,16,32,64,128,255").split(","))
REPLY_BITS = int(os.environ.get("TDSC_CLASS_REPLY_BITS", "0"))
TIED_CARRIER_COUNT = int(os.environ.get("TDSC_TIED_CARRIERS", "128"))
TIED_ATTEMPT_BOUND = int(os.environ.get("TDSC_TIED_ATTEMPTS", "65536"))
TIED_RETAINED_MAX = int(os.environ.get("TDSC_TIED_RETAINED_MAX", "173"))
TIED_PRIMARY_MAX = int(os.environ.get("TDSC_TIED_PRIMARY_MAX", "30"))
TIED_AGGREGATE_CARRIERS = int(os.environ.get("TDSC_TIED_AGGREGATE_CARRIERS", "16"))
FORCE_CONTAMINATED_PLAN = bool(int(os.environ.get(
    "TDSC_FORCE_CONTAMINATED_PLAN", "0")))


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def integer_error(left, right):
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    if left.shape != right.shape:
        return None
    return int(np.abs(left - right).max()) if left.size else 0


def completion_columns_certified(recovery):
    """Accept equation-certified columns, including an all-zero column."""
    return bool(
        recovery.get("w1_columns_certified") is True
        and recovery.get("shortcut_columns_certified") is True
        and recovery.get("deeper_columns_certified", True) is True
        and recovery.get("deeper_replay_success", True) is True
    )


def reconcile_completion_coverage(discovered, recovery):
    """Require a certified completion report for every driver-discovered pair."""
    expected = {
        (str(item["layer"]), int(channel))
        for item in discovered for channel in item.get("channels", [])
    }
    covered = set()
    if (recovery.get("w1_columns_certified") is True
            and recovery.get("shortcut_columns_certified") is True):
        covered.update(("conv1", int(channel))
                       for channel in recovery.get("dead_channels", []))
    for group in recovery.get("deeper_dead_channel_groups", []):
        if group.get("columns_certified") is True:
            covered.update(
                (str(group.get("source_layer")), int(channel))
                for channel in group.get("dead_channels", []))
    uncovered = sorted(expected - covered)
    return {
        "success": not uncovered,
        "expected_pairs": [[layer, channel]
                           for layer, channel in sorted(expected)],
        "covered_pairs": [[layer, channel]
                          for layer, channel in sorted(expected & covered)],
        "uncovered_pairs": [[layer, channel]
                            for layer, channel in uncovered],
    }


def edge_reports_from_recovery(expected_edges, recovery):
    """Translate decoder certificates into verifier-owned edge records."""
    deeper = {
        str(group.get("source_layer")): group
        for group in recovery.get("deeper_dead_channel_groups", [])
    }
    reports = []
    for edge in expected_edges:
        source_layer = str(edge["source_layer"])
        parameter = str(edge["parameter"])
        certified = False
        replay = False
        reason = None
        if source_layer == "conv1":
            if parameter == "W1":
                certified = recovery.get("w1_columns_certified") is True
            elif parameter == "S":
                certified = recovery.get("shortcut_columns_certified") is True
            replay = bool(
                recovery.get("aggregate_records_replayed", 0)
                or recovery.get("isolated_records_replayed", 0)
                or certified)
        elif source_layer.endswith(".conv1") and parameter == "W2":
            group = deeper.get(source_layer)
            certified = bool(group and group.get("columns_certified") is True)
            replay = bool(group and group.get("replay_success") is True)
            if group is None:
                reason = "source class was not scheduled"
        elif source_layer.endswith(".conv2"):
            group = deeper.get(source_layer)
            if int(edge.get("stride", 1)) == 2:
                reason = "stride-2 decoder is unresolved before phase 5"
            elif parameter == "W1":
                certified = bool(
                    group and group.get("columns_certified") is True)
                replay = bool(group and group.get("replay_success") is True)
            elif parameter == "S":
                # The identity row follows from the injective public
                # shortcut structure; fresh verification observes it.
                certified = bool(
                    group and group.get("columns_certified") is True
                    and group.get("shortcut_output_row") is not None)
                replay = bool(group and group.get("replay_success") is True)
                if not certified:
                    reason = "identity shortcut row is not determined"
            else:
                reason = "dead block-output edge has no deterministic decoder"
        else:
            reason = "no deterministic decoder owns this edge"
        if certified and replay:
            reports.append({
                "edge_id": str(edge["edge_id"]),
                "source_layer": source_layer,
                "source_channel": int(edge["source_channel"]),
                "outcome": "b-det",
                "decoder": "legacy-deterministic-column",
                "replay_success": True,
                "certified_coefficient_count": int(
                    edge["expected_coefficient_count"]),
            })
        else:
            reports.append(recorded_outcome_d(
                edge, reason or "deterministic edge certificate failed"))
    return reports


def exact_integer_determinant(matrix):
    """Fraction-free Bareiss determinant for the small integer systems."""
    values = np.asarray(matrix, dtype=np.int64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("determinant requires a square matrix")
    n = int(values.shape[0])
    if n == 0:
        return 1
    work = [[int(value) for value in row] for row in values.tolist()]
    sign, previous = 1, 1
    for k in range(n - 1):
        pivot_row = next((r for r in range(k, n) if work[r][k]), None)
        if pivot_row is None:
            return 0
        if pivot_row != k:
            work[k], work[pivot_row] = work[pivot_row], work[k]
            sign = -sign
        pivot = work[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                numerator = work[i][j] * pivot - work[i][k] * work[k][j]
                if numerator % previous:
                    raise ArithmeticError("non-exact Bareiss division")
                work[i][j] = numerator // previous
            work[i][k] = 0
        previous = pivot
    return sign * int(work[n - 1][n - 1])


def class_index(sorted_values, observations):
    """Map observed reply values to their public predicted value classes."""
    values = np.asarray(sorted_values, dtype=np.int64)
    reply = np.asarray(observations, dtype=np.int64)
    indices = np.searchsorted(values, reply)
    valid = indices < values.size
    clipped = np.clip(indices, 0, max(0, values.size - 1))
    if not np.all(valid & (values[clipped] == reply)):
        raise AssertionError("oracle reply contains an unpredicted class value")
    return clipped


def unique_mask(values):
    flat = np.asarray(values, dtype=np.int64).reshape(-1)
    _, inverse, counts = np.unique(
        flat, return_inverse=True, return_counts=True)
    return (counts[inverse] == 1).reshape(np.asarray(values).shape)


def boundary_type(y, x, height, width):
    row = 0 if y == 0 else (2 if y == height - 1 else 1)
    col = 0 if x == 0 else (2 if x == width - 1 else 1)
    return 3 * row + col


def boundary_mask(y, x, height, width):
    return np.asarray([
        int(0 <= y - 1 + kh < height and 0 <= x - 1 + kw < width)
        for kh in range(3) for kw in range(3)
    ], dtype=np.int64)


def candidate_markers(baseline1, baseline2):
    """Return globally unique markers for every recoverable boundary type."""
    first_unique = unique_mask(baseline1)
    second_unique = unique_mask(baseline2)
    channels, height, width = baseline1.shape
    w_markers = {}
    s_markers = {}
    for channel in range(channels):
        for y in range(height):
            for x in range(width):
                if first_unique[channel, y, x]:
                    key = (int(channel), boundary_type(
                        y, x, height, width))
                    w_markers.setdefault(key, (int(y), int(x)))
                if second_unique[channel, y, x]:
                    s_markers.setdefault(int(channel), (int(y), int(x)))
    return w_markers, s_markers


def universe(n_channels):
    # At this stage the clone may contain two shortcut rows that become equal
    # precisely because their tied-class coefficients are missing.  Such rows
    # cannot have a unique zero-primary marker.  Shortcut markers are therefore
    # created later, after W1 recovery permits a controlled W2 carrier.
    return {("w", channel, kind)
            for channel in range(n_channels) for kind in range(9)}


def anchor_coverage(anchor):
    return {("w", channel, kind)
            for channel, kind in anchor["w_markers"]}


def choose_anchors(candidates, required, multiplicity):
    """Greedy multicover; all choices are made from clone predictions only."""
    remaining = {key: int(multiplicity) for key in required}
    available = list(range(len(candidates)))
    selected = []
    while any(value > 0 for value in remaining.values()):
        best = None
        best_score = -1
        for index in available:
            score = sum(
                1 for key in anchor_coverage(candidates[index])
                if remaining.get(key, 0) > 0)
            if score > best_score:
                best, best_score = index, score
        if best is None or best_score <= 0:
            missing = [key for key, value in remaining.items() if value > 0]
            raise RuntimeError("marker multicover failed for %d elements" % len(missing))
        selected.append(candidates[best])
        available.remove(best)
        for key in anchor_coverage(candidates[best]):
            if key in remaining and remaining[key] > 0:
                remaining[key] -= 1
    return selected


def value_counter(values):
    return Counter(np.asarray(values, dtype=np.int64).reshape(-1).tolist())


def counter_delta_signature(base, modified):
    before = value_counter(base)
    after = value_counter(modified)
    keys = sorted(set(before) | set(after))
    return tuple((int(key), int(after[key] - before[key]))
                 for key in keys if after[key] != before[key])


def single_change_signature(old, new):
    old = int(old)
    new = int(new)
    if old == new:
        return ()
    if old < new:
        return ((old, -1), (new, 1))
    return ((new, 1), (old, -1))


def constant_zero_stem_channels(net):
    stem_w = np.asarray(net.stem["W"], dtype=np.int64)
    stem_b = np.asarray(net.stem["b"], dtype=np.int64)
    constants = np.clip(np.rint(
        np.maximum(stem_b, 0) / float(net.stem["eta"])),
        0, net.A).astype(np.int64)
    return np.nonzero(
        np.all(stem_w == 0, axis=1) & (constants == 0))[0].astype(np.int64)


def constant_stem_source_channels(net):
    """Zero stem rows of any constant activation (omitted stem sources)."""
    stem_w = np.asarray(net.stem["W"], dtype=np.int64)
    return np.nonzero(np.all(stem_w == 0, axis=1))[0].astype(np.int64)


def tied_completion_trigger(net):
    stem_b = np.asarray(net.stem["b"], dtype=np.int64)
    dead = constant_zero_stem_channels(net)
    groups = defaultdict(list)
    for channel in dead.tolist():
        groups[int(stem_b[int(channel)])].append(int(channel))
    return bool(any(len(channels) > 1 for channels in groups.values()))


def identity_shortcut_structure(block, dead_channels):
    dead = set(int(channel) for channel in dead_channels)
    used_rows = set()
    scales = []
    for channel in range(int(block["C_in"])):
        if channel in dead:
            continue
        rows = np.nonzero(np.asarray(block["S"])[:, channel])[0]
        if rows.size != 1:
            raise RuntimeError("live identity-shortcut column is not one-hot")
        row = int(rows[0])
        if row in used_rows:
            raise RuntimeError("live identity-shortcut rows are not injective")
        used_rows.add(row)
        scales.append(int(block["S"][row, channel]))
    if not scales or len(set(scales)) != 1 or scales[0] == 0:
        raise RuntimeError("live identity-shortcut scale is not determined")
    unused = sorted(set(range(int(block["C_out"]))) - used_rows)
    if len(unused) != len(dead):
        raise RuntimeError("unused identity-shortcut rows do not match dead class")
    return int(scales[0]), unused


def find_tied_public_plans(net, rng, allow_singletons_only=False):
    """Plan every constant stem bias class independently.

    Classes of size one share the labelled schedule.  Without
    ``allow_singletons_only`` a partition with no repeated class is refused.
    """
    stem_w = np.asarray(net.stem["W"], dtype=np.int64)
    stem_b = np.asarray(net.stem["b"], dtype=np.int64)
    constants = np.clip(np.rint(
        np.maximum(stem_b, 0) / float(net.stem["eta"])),
        0, net.A).astype(np.int64)
    del constants
    dead = np.nonzero(np.all(stem_w == 0, axis=1))[0]
    groups = defaultdict(list)
    for channel in dead.tolist():
        groups[int(stem_b[int(channel)])].append(int(channel))
    if not groups:
        raise RuntimeError("labelled stem completion found no stem source")
    if (not allow_singletons_only
            and not any(len(channels) > 1 for channels in groups.values())):
        raise RuntimeError("tied completion found no repeated dead reply class")
    # Singleton classes share the labelled path as classes of size one, so a
    # mixed partition is completed by one schedule over every pending class.
    tied = [(value, channels) for value, channels in sorted(groups.items())]
    if sum(len(channels) for _value, channels in tied) != len(dead):
        raise RuntimeError("stem class partition does not cover the dead set")
    block = net.blocks[0]
    if str(block["shortcut"]) != "identity":
        raise RuntimeError("tied stem completion requires the identity shortcut")
    scale, unused_rows = identity_shortcut_structure(block, dead)
    pending_values = [int(value) for value, _channels in tied]
    plans = []
    for tied_value, dead_channels in tied:
        images = [rng.integers(
            0, net.A + 1, size=(3, 32, 32), dtype=np.int64)
            for _image_index in range(64)]
        selected, image_rows = choose_public_image(
            images, lambda value: conv_int(value, stem_w, stem_b, 1, 3),
            [tied_value], len(dead_channels) * 32 * 32)
        image = selected["image"]
        pred0 = selected["prediction"]
        class_values, inverse = np.unique(
            pred0.reshape(-1), return_inverse=True)
        tied_index = int(np.searchsorted(class_values, tied_value))
        pending_indices = [int(np.searchsorted(class_values, value))
                           for value in pending_values]
        if any(index >= class_values.size
               or int(class_values[index]) != value
               for index, value in zip(pending_indices, pending_values)):
            raise RuntimeError("public image omits a pending tied class")
        accidental_coords = []
        dead_set = set(dead_channels)
        for channel, y, x in np.argwhere(pred0 == tied_value).tolist():
            if int(channel) not in dead_set:
                accidental_coords.append((int(channel), int(y), int(x)))
        plans.append({
            "image": image,
            "image_index": int(selected["image_index"]),
            "pred0": pred0,
            "class_values": class_values,
            "class_inverse": inverse,
            "tied_value": int(tied_value),
            "tied_index": tied_index,
            "pending_class_indices": pending_indices,
            "dead_channels": np.asarray(
                sorted(dead_channels), dtype=np.int64),
            "all_pending_dead_channels": np.asarray(dead, dtype=np.int64),
            "accidental_coordinates": accidental_coords,
            "accidental_count": int(selected["contamination"]),
            "accidental_counts": [int(item["contamination"])
                                   for item in image_rows],
            "chosen_image_clean": bool(selected["clean"]),
            "chosen_image_path": ("clean" if selected["clean"]
                                  else "contaminated"),
            "shortcut_scale": int(scale),
            "consumer_channels": int(block["C_out"]),
            "unused_shortcut_rows": list(unused_rows),
            "member_by_shortcut_row": {},
        })
    return plans


def find_tied_public_plan(net, rng):
    plans = find_tied_public_plans(net, rng)
    if len(plans) != 1:
        raise RuntimeError("single-plan API received multiple tied classes")
    plan = plans[0]
    plan["member_by_shortcut_row"] = {
        int(row): int(channel)
        for row, channel in zip(plan["unused_shortcut_rows"],
                                plan["dead_channels"].tolist())
    }
    return plan


def build_tied_carriers(net, plan, rng, count):
    block = net.blocks[0]
    carriers = []
    weight_bound = (1 << (W_BITS - 1)) - 1
    reply_limit = (1 << (REPLY_BITS - 1)) - 1 if REPLY_BITS else None
    for carrier_index in range(int(count)):
        targets0 = rng.integers(
            0, TIED_RETAINED_MAX + 1,
            size=plan["class_values"].size, dtype=np.int64)
        for pending_index in plan.get(
                "pending_class_indices", (plan["tied_index"],)):
            targets0[int(pending_index)] = 0
        retained = targets0[plan["class_inverse"]].reshape(plan["pred0"].shape)
        baseline1 = conv_int(retained, block["W1"], block["b1"], 1, 3)
        values1, inverse1 = np.unique(
            baseline1.reshape(-1), return_inverse=True)
        targets1 = rng.integers(
            0, TIED_PRIMARY_MAX + 1, size=values1.size, dtype=np.int64)
        primary = targets1[inverse1].reshape(baseline1.shape)
        baseline2 = (
            conv_int(primary, block["W2"], block["b2"] + block["bs"], 1, 3)
            + conv_int(retained, block["S"],
                       np.zeros(block["C_out"], dtype=np.int64), 1, 1))
        isolated_round1_bound = (
            int(np.abs(baseline1).max())
            + weight_bound * max(CONTROL_VALUES))
        residual_row_bound = (
            np.abs(np.asarray(block["b2"] + block["bs"], dtype=np.int64))
            + TIED_PRIMARY_MAX * np.abs(
                np.asarray(block["W2"], dtype=np.int64)).sum(axis=1)
            + TIED_RETAINED_MAX * np.abs(
                np.asarray(block["S"], dtype=np.int64)).sum(axis=1)
            + abs(int(plan["shortcut_scale"])) * max(CONTROL_VALUES))
        predicted_bound = max(
            isolated_round1_bound, int(residual_row_bound.max()))
        if reply_limit is not None and predicted_bound > reply_limit:
            raise RuntimeError(
                "tied carrier exceeds signed-%d bound: %d" %
                (REPLY_BITS, predicted_bound))
        carriers.append({
            "index": int(carrier_index),
            "targets0": targets0,
            "retained": retained,
            "baseline1": baseline1,
            "values1": values1,
            "targets1": targets1,
            "baseline2": baseline2,
            "predicted_signed_bound": int(predicted_bound),
        })
    return carriers


def build_shortcut_decoder_tables(plan, carriers, control_values):
    tables = {}
    coverage = {}
    scale = int(plan["shortcut_scale"])
    for carrier in carriers:
        baseline2 = carrier["baseline2"]
        for control in control_values:
            signatures = defaultdict(list)
            for row in plan["unused_shortcut_rows"]:
                for y in range(32):
                    for x in range(32):
                        old = int(baseline2[int(row), y, x])
                        signature = single_change_signature(
                            old, old + scale * int(control))
                        signatures[signature].append(
                            (int(row), int(y), int(x)))
            table = {
                signature: candidates[0]
                for signature, candidates in signatures.items()
                if len(candidates) == 1
            }
            key = (int(carrier["index"]), int(control))
            tables[key] = table
            coverage[key] = len(table)
    return tables, coverage


def build_shortcut_hypothesis_tables(plan, carriers, control_values,
                                     primary_mode, block):
    """Keep every exact shortcut row/position hypothesis for a signature."""
    tables = {}
    scale = int(plan["shortcut_scale"])
    for carrier in carriers:
        if primary_mode == "carrier":
            baseline = carrier["baseline2"]
        elif primary_mode == "zero":
            retained = carrier["retained"]
            baseline = (
                conv_int(np.zeros_like(carrier["baseline1"]), block["W2"],
                         block["b2"] + block["bs"], 1, 3)
                + conv_int(retained, block["S"],
                           np.zeros(block["C_out"], dtype=np.int64), 1, 1))
        else:
            raise ValueError("unknown primary mode")
        for control in control_values:
            signatures = defaultdict(list)
            for row in plan["unused_shortcut_rows"]:
                for y in range(baseline.shape[1]):
                    for x in range(baseline.shape[2]):
                        signature = single_change_signature(
                            baseline[int(row), y, x],
                            baseline[int(row), y, x]
                            + scale * int(control))
                        signatures[signature].append(
                            (int(row), int(y), int(x)))
            tables[(int(carrier["index"]), int(control))] = {
                "baseline": baseline,
                "signatures": dict(signatures),
            }
    return tables


def apply_single_input_impulse(baseline, weights, channel, y, x, value):
    modified = np.asarray(baseline, dtype=np.int64).copy()
    weights = np.asarray(weights, dtype=np.int64)
    for row in range(weights.shape[0]):
        kernel = weights[row, int(channel) * 9:(int(channel) + 1) * 9]
        for tap, coefficient in enumerate(kernel.tolist()):
            if not coefficient:
                continue
            kh, kw = divmod(tap, 3)
            py, px = int(y) + 1 - kh, int(x) + 1 - kw
            if 0 <= py < 32 and 0 <= px < 32:
                modified[row, py, px] += int(value) * int(coefficient)
    return modified


def blocked_accidental_signatures(net, plan, carrier, control,
                                  primary_mode="carrier"):
    """Exact residual signatures obtainable from accidental live coordinates."""
    block = net.blocks[0]
    blocked = set()
    baseline1 = carrier["baseline1"]
    baseline1_counter = value_counter(baseline1)
    if primary_mode == "zero":
        zero_primary = np.zeros_like(baseline1)
        residual_baseline = (
            conv_int(zero_primary, block["W2"], block["b2"] + block["bs"], 1, 3)
            + conv_int(carrier["retained"], block["S"],
                       np.zeros(block["C_out"], dtype=np.int64), 1, 1))
    else:
        residual_baseline = carrier["baseline2"]
    for channel, y, x in plan["accidental_coordinates"]:
        modified1 = apply_single_input_impulse(
            baseline1, block["W1"], channel, y, x, control)
        if primary_mode == "carrier":
            if value_counter(modified1) != baseline1_counter:
                continue
            primary = carrier["targets1"][class_index(
                carrier["values1"], modified1.reshape(-1))].reshape(
                    modified1.shape)
        elif primary_mode == "zero":
            primary = np.zeros_like(modified1)
        else:
            raise ValueError("unknown primary mode")
        retained = carrier["retained"].copy()
        retained[channel, y, x] = int(control)
        modified2 = (
            conv_int(primary, block["W2"], block["b2"] + block["bs"], 1, 3)
            + conv_int(retained, block["S"],
                       np.zeros(block["C_out"], dtype=np.int64), 1, 1))
        blocked.add(counter_delta_signature(residual_baseline, modified2))
    return blocked


def decode_unique_shortcut_signature(table, blocked, signature):
    if signature in blocked:
        raise RuntimeError("shortcut signature is compatible with an accidental coordinate")
    candidate = table.get(signature)
    if candidate is None:
        raise RuntimeError("shortcut signature is not a unique dead-member marker")
    return candidate


def finalise_tied_member_columns(aggregate, candidate_sets, member_order,
                                 shape=None):
    """Read singleton member columns; check the class sum when it is known."""
    check_sum = aggregate is not None
    aggregate = (np.asarray(aggregate, dtype=np.int64) if check_sum
                 else np.zeros(shape, dtype=np.int64))
    if not member_order:
        raise RuntimeError("per-member finalisation requires a nonempty class")
    completed = {}
    for member in member_order:
        values = []
        for index in range(aggregate.size):
            candidates = candidate_sets[(int(member), int(index))]
            if len(candidates) != 1:
                raise RuntimeError(
                    "member %d coefficient %d is not singleton" %
                    (member, index))
            values.append(int(next(iter(candidates))))
        completed[int(member)] = np.asarray(values, dtype=np.int64).reshape(
            aggregate.shape)
    total = sum(
        (completed[int(member)] for member in member_order),
        np.zeros_like(aggregate))
    if check_sum and not np.array_equal(total, aggregate):
        raise RuntimeError("per-member columns disagree with the class sum")
    return completed


def aggregate_query_signed_bound(net, plan, carrier, control):
    block = net.blocks[0]
    retained = carrier["retained"].copy()
    retained[plan["pred0"] == int(plan["tied_value"])] = int(control)
    known1 = conv_int(retained, block["W1"], block["b1"], 1, 3)
    coefficient_bound = (1 << (W_BITS - 1)) - 1
    round1 = (
        int(np.abs(known1).max())
        + len(plan["dead_channels"]) * 9 * coefficient_bound * int(control))
    primary = np.zeros(
        (int(block["C_out"]), 32, 32), dtype=np.int64)
    known2 = (
        conv_int(primary, block["W2"], block["b2"] + block["bs"], 1, 3)
        + conv_int(retained, block["S"],
                   np.zeros(block["C_out"], dtype=np.int64), 1, 1))
    round2 = (
        int(np.abs(known2).max())
        + len(plan["dead_channels"])
        * abs(int(plan["shortcut_scale"])) * int(control))
    return max(round1, round2)


def run_tied_anchor(proxy, plan, carrier, control, read_residual=True):
    session = proxy.session()
    y0 = session.round([plan["image"].reshape(-1)], read=True)
    if not np.array_equal(np.sort(y0), np.sort(plan["pred0"].reshape(-1))):
        raise AssertionError("tied-plan stem multiset mismatch")
    z1 = carrier["targets0"][class_index(plan["class_values"], y0)]
    tied_client = np.flatnonzero(y0 == int(plan["tied_value"]))
    z1[tied_client] = int(control)
    y1 = session.round([z1], read=True)
    if not read_residual:
        return y1, None
    z2 = np.zeros(int(plan["consumer_channels"]) * 32 * 32,
                  dtype=np.int64)
    y2 = session.round([z2], read=True)
    return y1, y2


def tied_session_bound(control_values, aggregate_carriers=TIED_AGGREGATE_CARRIERS,
                       attempt_bound=TIED_ATTEMPT_BOUND):
    return int(aggregate_carriers * (1 + len(control_values))
               + attempt_bound + 4)


def accidental_indicator(plan, block):
    """Indicator of live coordinates that share the class reply value."""
    indicator = np.zeros((int(block["C_in"]), 32, 32), dtype=np.int64)
    for channel, y, x in plan.get("accidental_coordinates", ()):
        indicator[int(channel), int(y), int(x)] = 1
    return indicator


def assign_shortcut_rows_from_aggregate(
        block, plan, carriers, records, available_rows):
    """Assign a tied bias class to shortcut rows by complete Counters.

    Aggregate queries write the control on every coordinate of the class
    reply value, including accidental live coordinates.  Their shortcut
    contribution is known from the clone and is added exactly.
    """
    class_size = len(plan["dead_channels"])
    accidental_shortcut = conv_int(
        accidental_indicator(plan, block), block["S"],
        np.zeros(block["C_out"], dtype=np.int64), 1, 1)
    candidates = []
    for subset in itertools.combinations(sorted(int(row) for row in available_rows),
                                         class_size):
        valid = True
        for record in records:
            carrier = carriers[int(record["carrier"])]
            baseline = (
                conv_int(np.zeros_like(carrier["baseline1"]), block["W2"],
                         block["b2"] + block["bs"], 1, 3)
                + conv_int(carrier["retained"], block["S"],
                           np.zeros(block["C_out"], dtype=np.int64), 1, 1))
            predicted = baseline + int(record["control"]) * accidental_shortcut
            for row in subset:
                predicted[int(row)] += (
                    int(plan["shortcut_scale"]) * int(record["control"]))
            if value_counter(predicted) != record["round2_counter"]:
                valid = False
                break
        if valid:
            candidates.append(tuple(int(row) for row in subset))
    if len(candidates) != 1:
        raise RuntimeError(
            "shortcut aggregate leaves %d class-to-row assignments" %
            len(candidates))
    selected = candidates[0]
    plan["member_by_shortcut_row"] = {
        int(row): int(member)
        for row, member in zip(selected, sorted(
            int(channel) for channel in plan["dead_channels"]))
    }
    plan["unused_shortcut_rows"] = list(selected)
    return list(selected)


def recover_tied_class_sum(block, carriers, records, control_values,
                           accidental_slopes=None):
    """Recover the sum of tied input columns from class-constant controls.

    ``accidental_slopes`` is the known first-convolution response per unit
    control of the accidental live coordinates; it is removed from every
    measured line slope before the class-sum equations are solved.
    """
    by_carrier = defaultdict(dict)
    for record in records:
        by_carrier[int(record["carrier"])][int(record["control"])] = np.asarray(
            record["round1_reply"], dtype=np.int64)
    equations = {row: [] for row in range(int(block["C_out"]))}
    for carrier_index, observations in by_carrier.items():
        if any(int(control) not in observations for control in control_values):
            continue
        carrier = carriers[int(carrier_index)]
        markers, _shortcut = candidate_markers(
            carrier["baseline1"], carrier["baseline1"])
        for (row, kind), (y, x) in markers.items():
            candidates = line_candidates(
                carrier["baseline1"][row, y, x], observations,
                control_values)
            if candidates.size == 1:
                known = (0 if accidental_slopes is None
                         else int(accidental_slopes[row, y, x]))
                equations[int(row)].append({
                    "mask": boundary_mask(y, x, 32, 32),
                    "slope": int(candidates[0]) - known,
                    "kind": int(kind),
                })
    aggregate = np.zeros((int(block["C_out"]), 9), dtype=np.int64)
    for row in range(int(block["C_out"])):
        selected = []
        for kind in range(9):
            matching = [item for item in equations[row]
                        if item["kind"] == kind]
            if not matching:
                raise RuntimeError(
                    "tied class sum lacks boundary equation %d for row %d" %
                    (kind, row))
            selected.append(matching[0])
        matrix = np.stack([item["mask"] for item in selected])
        rhs = np.asarray([item["slope"] for item in selected], dtype=np.int64)
        estimate, _determinant = solve_unimodular_system(matrix, rhs)
        all_matrix = np.stack([item["mask"] for item in equations[row]])
        all_rhs = np.asarray([item["slope"] for item in equations[row]],
                             dtype=np.int64)
        if not np.array_equal(all_matrix @ estimate, all_rhs):
            raise RuntimeError("tied class-sum boundary equations disagree")
        aggregate[row] = estimate
    return aggregate


def tied_class_completion(net, plan, proxy, rng, control_values):
    """Recover one labelled tied stem class without serializing its aggregate."""
    if len(plan["dead_channels"]) < 1:
        raise RuntimeError("labelled class completion requires a member")
    carriers = build_tied_carriers(net, plan, rng, TIED_CARRIER_COUNT)
    block = net.blocks[0]
    coefficient_bound = (1 << (W_BITS - 1)) - 1
    carrier_envelopes = []
    for carrier in carriers:
        carrier_envelopes.append(control_limit([
            {"round": "first-convolution",
             "known_absmax": int(np.abs(carrier["baseline1"]).max()),
             "coefficient_abs_bound": coefficient_bound,
             "varied_input_l1_per_control": 1},
            {"round": "residual",
             "known_absmax": int(np.abs(carrier["baseline2"]).max()),
             "coefficient_abs_bound": abs(int(plan["shortcut_scale"])),
             "varied_input_l1_per_control": 1},
        ], net.A, REPLY_BITS))
    derived_u = min(envelope["U"] for envelope in carrier_envelopes)
    control_values = control_bank(derived_u)
    if not control_values:
        raise RuntimeError("tied class has no all-round admissible control")
    aggregate_records = []
    reply_limit = (1 << (REPLY_BITS - 1)) - 1 if REPLY_BITS else None
    for carrier in carriers[:TIED_AGGREGATE_CARRIERS]:
        for control in control_values:
            public_bound = aggregate_query_signed_bound(
                net, plan, carrier, int(control))
            if reply_limit is not None and public_bound > reply_limit:
                raise RuntimeError(
                    "aggregate tied-class query exceeds signed-%d bound: %d" %
                    (REPLY_BITS, public_bound))
            y1, y2 = run_tied_anchor(
                proxy, plan, carrier, int(control), read_residual=True)
            aggregate_records.append({
                "carrier": int(carrier["index"]),
                "control": int(control),
                "public_signed_bound": int(public_bound),
                "round1_reply": np.asarray(y1, dtype=np.int64),
                "round1_counter": value_counter(y1),
                "round2_counter": value_counter(y2),
            })

    available_shortcut_rows = plan.get(
        "available_shortcut_rows", plan["unused_shortcut_rows"])
    assigned_shortcut_rows = assign_shortcut_rows_from_aggregate(
        block, plan, carriers, aggregate_records, available_shortcut_rows)
    decoder_tables, decoder_coverage = build_shortcut_decoder_tables(
        plan, carriers, control_values)
    carrier_hypothesis_tables = build_shortcut_hypothesis_tables(
        plan, carriers, control_values, "carrier", block)
    zero_hypothesis_tables = build_shortcut_hypothesis_tables(
        plan, carriers, control_values, "zero", block)
    # The class sum only shortcuts the last member.  When contamination
    # leaves no unique boundary line for some row, every member is decoded
    # from isolated observations instead; complete-Counter replay of every
    # aggregate and isolated record remains mandatory either way.
    try:
        aggregate_w1 = recover_tied_class_sum(
            block, carriers, aggregate_records, control_values,
            accidental_slopes=conv_int(
                accidental_indicator(plan, block), block["W1"],
                np.zeros(block["C_out"], dtype=np.int64), 1, 3))
        class_sum_unavailable_reason = None
    except RuntimeError as error:
        aggregate_w1 = None
        class_sum_unavailable_reason = str(error)
    coefficient_bound = (1 << (W_BITS - 1)) - 1
    dead_channels = [int(channel) for channel in plan["dead_channels"].tolist()]
    member_by_row = {
        int(row): int(member)
        for row, member in plan["member_by_shortcut_row"].items()
    }
    if (set(member_by_row) != set(plan["unused_shortcut_rows"])
            or set(member_by_row.values()) != set(dead_channels)):
        raise RuntimeError("identity-shortcut member map is not a bijection")
    candidate_sets = {
        (member, index): set(range(-coefficient_bound, coefficient_bound + 1))
        for member in dead_channels
        for index in range(int(block["C_out"]) * 9)
    }
    member_observations = defaultdict(list)
    member_solutions = {}
    samples = []
    sampled_positions = defaultdict(set)
    sampled_output_rows = set()
    same_position = None
    member_identity_attempt = None
    coefficient_singleton_attempt = None
    accidental_rejected = 0
    ambiguous_rejected = 0
    blocked_rejected = 0
    primary_mode_counts = Counter()
    blocked_cache = {}

    for attempt in range(TIED_ATTEMPT_BOUND):
        carrier = carriers[attempt % len(carriers)]
        control = int(control_values[attempt % len(control_values)])
        session = proxy.session()
        y0 = session.round([plan["image"].reshape(-1)], read=True)
        if not np.array_equal(np.sort(y0), np.sort(plan["pred0"].reshape(-1))):
            raise AssertionError("isolated-marker stem multiset mismatch")
        z1 = carrier["targets0"][class_index(plan["class_values"], y0)]
        tied_client = np.flatnonzero(y0 == int(plan["tied_value"]))
        if tied_client.size != (
                len(dead_channels) * 32 * 32 + plan["accidental_count"]):
            raise AssertionError("observed tied-class size changed")
        z1[tied_client] = 0
        selected = int(tied_client[int(rng.integers(0, tied_client.size))])
        z1[selected] = control
        y1 = session.round([z1], read=True)
        primary_mode = adaptive_primary_mode(carrier["baseline1"], y1)
        primary_mode_counts[primary_mode] += 1
        key = (int(carrier["index"]), control)
        table = (carrier_hypothesis_tables[key]
                 if primary_mode == "carrier" else zero_hypothesis_tables[key])
        if primary_mode == "carrier":
            z2 = carrier["targets1"][class_index(
                carrier["values1"], y1)].astype(np.int64, copy=False)
        else:
            z2 = np.zeros(int(block["C_out"]) * 32 * 32, dtype=np.int64)
        y2 = session.round([z2], read=True)
        signature = counter_delta_signature(table["baseline"], y2)
        blocked_key = (int(carrier["index"]), control, primary_mode)
        if blocked_key not in blocked_cache:
            blocked_cache[blocked_key] = blocked_accidental_signatures(
                net, plan, carrier, control, primary_mode=primary_mode)
        if blocked_by_accidental(signature, blocked_cache[blocked_key]):
            blocked_rejected += 1
            continue
        hypotheses = table["signatures"].get(signature, [])
        output_rows = sorted(set(int(item[0]) for item in hypotheses))
        if len(output_rows) != 1:
            ambiguous_rejected += 1
            continue
        output_row = int(output_rows[0])
        positions = sorted(set((int(y), int(x))
                               for row, y, x in hypotheses
                               if int(row) == output_row))
        if primary_mode == "zero":
            before = value_counter(carrier["baseline1"])
            after = value_counter(y1)
            vanished_values = {
                int(value) for value, count in before.items()
                if int(count) == 1 and after.get(int(value), 0) == 0}
            vanished_coordinates = set()
            if vanished_values:
                for row, y, x in np.argwhere(np.isin(
                        carrier["baseline1"], list(vanished_values))).tolist():
                    vanished_coordinates.add((int(row), int(y), int(x)))
                positions = [position for position in positions
                             if vanished_coordinates.issubset({
                                 (row, y, x) for row, _tap, y, x
                                 in stride_impulse_entries(
                                     position, carrier["baseline1"].shape)})]
        if not positions:
            ambiguous_rejected += 1
            continue
        member = int(member_by_row[output_row])
        observation = LabelledImpulseObservation.create(
            member, positions, control, carrier["baseline1"], y1,
            primary_mode=primary_mode)
        member_observations[member].append(observation)
        solution = solve_labelled_member(
            member_observations[member], int(block["C_out"]),
            range(-coefficient_bound, coefficient_bound + 1))
        if solution.get("reason") == "true-candidate invariant violated":
            raise RuntimeError("exact impulse solver removed the true candidate")
        if solution.get("success"):
            member_solutions[member] = solution
            for row in range(int(block["C_out"])):
                for tap in range(9):
                    candidate_sets[(member, row * 9 + tap)] = {
                        int(solution["tensor"][row, tap])}
        sampled_output_rows.add(output_row)
        if (member_identity_attempt is None
                and sampled_output_rows == set(plan["unused_shortcut_rows"])):
            member_identity_attempt = int(attempt + 1)
        retained = solution.get("retained_positions", [])
        retained_latest = retained[-1] if retained else tuple(positions)
        for qy, qx in retained_latest:
            sampled_positions[(int(qy), int(qx))].add(output_row)
            if len(sampled_positions[(int(qy), int(qx))]) == len(dead_channels):
                same_position = [int(qy), int(qx)]
        samples.append({
            "attempt": int(attempt + 1),
            "carrier": int(carrier["index"]),
            "control": control,
            "member": member,
            "shortcut_row": output_row,
            "position_hypotheses": [list(position)
                                    for position in retained_latest],
            "primary_mode": primary_mode,
            "round1_counter": value_counter(y1),
            "signature": signature,
        })
        enough_members = len(member_solutions) >= (
            len(dead_channels) - (1 if aggregate_w1 is not None else 0))
        if enough_members and coefficient_singleton_attempt is None:
            coefficient_singleton_attempt = int(attempt + 1)
        if enough_members:
            remaining = [member for member in dead_channels
                         if member not in member_solutions]
            if len(remaining) == 1 and aggregate_w1 is not None:
                last_tensor = aggregate_w1 - sum(
                    (solution["tensor"] for solution in member_solutions.values()),
                    np.zeros_like(aggregate_w1))
                if np.any(np.abs(last_tensor) > coefficient_bound):
                    raise RuntimeError(
                        "class sum fixed a coefficient outside the alphabet")
                member_solutions[remaining[0]] = {
                    "success": True,
                    "tensor": last_tensor,
                    "position_pinned": 0,
                    "replay_success": True,
                    "fixed_by_class_sum": True,
                }
                for row in range(int(block["C_out"])):
                    for tap in range(9):
                        candidate_sets[(remaining[0], row * 9 + tap)] = {
                            int(last_tensor[row, tap])}
            break
    else:
        raise RuntimeError("isolated tied-member search exhausted its bound")

    provisional_columns = {}
    for member in dead_channels:
        provisional_columns[member] = np.asarray([
            int(next(iter(candidate_sets[(member, index)])))
            for index in range(int(block["C_out"]) * 9)
        ], dtype=np.int64).reshape(int(block["C_out"]), 9)
    if aggregate_w1 is not None and not np.array_equal(
            sum((provisional_columns[member] for member in dead_channels),
                np.zeros_like(aggregate_w1)), aggregate_w1):
        raise RuntimeError("labelled member tensors disagree with class sum")
    completed_columns = finalise_tied_member_columns(
        aggregate_w1, candidate_sets, dead_channels,
        shape=(int(block["C_out"]), 9))
    recovered_w1 = np.asarray(block["W1"], dtype=np.int64).copy()
    for member in dead_channels:
        recovered_w1[:, member * 9:(member + 1) * 9] = completed_columns[member]
    recovered_s = np.asarray(block["S"], dtype=np.int64).copy()
    for output_row, member in plan["member_by_shortcut_row"].items():
        recovered_s[int(output_row), int(member)] = int(plan["shortcut_scale"])

    aggregate_replayed = 0
    for record in aggregate_records:
        carrier = carriers[int(record["carrier"])]
        retained = carrier["retained"].copy()
        retained[plan["pred0"] == int(plan["tied_value"])] = int(record["control"])
        predicted1 = conv_int(retained, recovered_w1, block["b1"], 1, 3)
        primary = np.zeros((int(block["C_out"]), 32, 32), dtype=np.int64)
        predicted2 = (
            conv_int(primary, block["W2"], block["b2"] + block["bs"], 1, 3)
            + conv_int(retained, recovered_s,
                       np.zeros(block["C_out"], dtype=np.int64), 1, 1))
        if (value_counter(predicted1) != record["round1_counter"]
                or value_counter(predicted2) != record["round2_counter"]):
            raise AssertionError("class-constant aggregate replay failed")
        aggregate_replayed += 1

    isolated_replayed = 0
    for sample in samples:
        carrier = carriers[int(sample["carrier"])]
        member = int(sample["member"])
        replayed = False
        for qy, qx in sample["position_hypotheses"]:
            retained = carrier["retained"].copy()
            retained[member, int(qy), int(qx)] = int(sample["control"])
            predicted1 = conv_int(retained, recovered_w1, block["b1"], 1, 3)
            if value_counter(predicted1) != sample["round1_counter"]:
                continue
            if sample["primary_mode"] == "carrier":
                primary = carrier["targets1"][class_index(
                    carrier["values1"], predicted1.reshape(-1))].reshape(
                        predicted1.shape)
                baseline2 = carrier["baseline2"]
            else:
                primary = np.zeros_like(predicted1)
                baseline2 = zero_hypothesis_tables[
                    (int(carrier["index"]), int(sample["control"]))]["baseline"]
            predicted2 = (
                conv_int(primary, block["W2"], block["b2"] + block["bs"], 1, 3)
                + conv_int(retained, recovered_s,
                           np.zeros(block["C_out"], dtype=np.int64), 1, 1))
            if counter_delta_signature(
                    baseline2, predicted2) == tuple(sample["signature"]):
                replayed = True
                break
        if not replayed:
            raise AssertionError("isolated complete-Counter replay failed")
        isolated_replayed += 1

    original_w1 = np.asarray(block["W1"], dtype=np.int64)
    original_s = np.asarray(block["S"], dtype=np.int64)
    block["W1"] = recovered_w1
    block["S"] = recovered_s
    coefficient_histogram = Counter(
        len(values) for values in candidate_sets.values())
    return {
        "mode": "labelled-impulse-tied-class-v2",
        "dead_channels": dead_channels,
        "class_sum_available": bool(aggregate_w1 is not None),
        "class_sum_unavailable_reason": class_sum_unavailable_reason,
        "tied_reply_value": int(plan["tied_value"]),
        "selected_public_image_index": int(plan["image_index"]),
        "accidental_zero_coordinates": int(plan["accidental_count"]),
        "public_images_examined": 64,
        "carriers": len(carriers),
        "derived_control_max": int(derived_u),
        "derived_control_bank": [int(value) for value in control_values],
        "all_round_arithmetic_envelopes": carrier_envelopes,
        "carrier_predicted_signed_bound_max": int(max(
            carrier["predicted_signed_bound"] for carrier in carriers)),
        "shortcut_scale": int(plan["shortcut_scale"]),
        "unused_shortcut_rows": list(plan["unused_shortcut_rows"]),
        "member_by_shortcut_row": dict(plan["member_by_shortcut_row"]),
        "assigned_shortcut_rows": assigned_shortcut_rows,
        "decoder_unique_coverage_min": int(min(decoder_coverage.values())),
        "decoder_unique_coverage_max": int(max(decoder_coverage.values())),
        "isolated_attempts": int(samples[-1]["attempt"]),
        "isolated_samples_accepted": len(samples),
        "accidental_or_nonbaseline_samples_rejected": int(accidental_rejected),
        "ambiguous_samples_rejected": int(ambiguous_rejected),
        "blocked_samples_rejected": int(blocked_rejected),
        "primary_mode_counts": {
            str(mode): int(count) for mode, count in primary_mode_counts.items()
        },
        "member_labelled_observations": int(sum(
            len(records) for records in member_observations.values())),
        "position_pinned_observations": int(sum(
            solution.get("position_pinned", 0)
            for solution in member_solutions.values())),
        "member_identity_certificate": "identity-shortcut-bijection",
        "member_identity_output_rows_sampled": sorted(sampled_output_rows),
        "member_identity_certificate_attempt": int(
            member_identity_attempt if member_identity_attempt is not None
            else coefficient_singleton_attempt),
        "member_identity_by_elimination": bool(member_identity_attempt is None),
        "coefficient_singleton_attempt": int(coefficient_singleton_attempt),
        "same_position_two_member_certificate": same_position,
        "same_position_two_member_certificate_required": False,
        "coefficient_candidate_size_histogram": {
            str(int(key)): int(value)
            for key, value in sorted(coefficient_histogram.items())
        },
        "aggregate_records_replayed": int(aggregate_replayed),
        "aggregate_public_signed_bound_max": int(max(
            record["public_signed_bound"] for record in aggregate_records)),
        "isolated_records_replayed": int(isolated_replayed),
        "w1_changed_coefficients": int(np.count_nonzero(recovered_w1 - original_w1)),
        "shortcut_changed_coefficients": int(np.count_nonzero(recovered_s - original_s)),
        "w1_recovered_nonzero_in_tied_columns": int(sum(
            np.count_nonzero(
                recovered_w1[:, channel * 9:(channel + 1) * 9])
            for channel in dead_channels)),
        "shortcut_recovered_nonzero_in_tied_columns": int(sum(
            np.count_nonzero(recovered_s[:, channel])
            for channel in dead_channels)),
        "w1_expected_output_rows": int(len(dead_channels) * block["C_out"]),
        "w1_certified_output_rows": int(len(dead_channels) * block["C_out"]),
        "w1_columns_certified": True,
        "shortcut_expected_output_rows": int(len(dead_channels) * block["C_out"]),
        "shortcut_certified_output_rows": int(len(dead_channels) * block["C_out"]),
        "shortcut_columns_certified": True,
        "session_bound": tied_session_bound(control_values),
    }


def find_public_image_and_anchors(net, rng, search_limit, min_cover,
                                  force_contaminated=False):
    """Search using only the recovered network and the public alphabet."""
    height = width = 32
    block = net.blocks[0]
    stem_w = np.asarray(net.stem["W"], dtype=np.int64)
    stem_b = np.asarray(net.stem["b"], dtype=np.int64)
    zero_rows = np.all(stem_w == 0, axis=1)
    # Every zero stem row is an omitted source; a positive constant only
    # changes its honest activation, which the attacker overwrites anyway.
    dead = np.nonzero(zero_rows)[0].astype(np.int64)
    if dead.size == 0:
        raise RuntimeError("recovered clone exposes no constant stem row")
    dead_values = [int(stem_b[channel]) for channel in dead]
    if len(set(dead_values)) != len(dead_values):
        raise RuntimeError("constant stem rows do not have distinct affine values")

    images = [rng.integers(
        0, net.A + 1, size=(3, height, width), dtype=np.int64)
        for _image_index in range(64)]
    selected, image_rows = choose_public_image(
        images, lambda value: conv_int(value, stem_w, stem_b, 1, 3),
        dead_values, {value: height * width for value in dead_values})
    if force_contaminated:
        contaminated = [row for row in image_rows
                        if int(row["contamination"]) > 0]
        if not contaminated:
            raise RuntimeError("contaminated planner injection has no candidate")
        selected = min(contaminated, key=lambda row: (
            row["contamination"], row["image_index"]))
    image = selected["image"]
    pred0 = selected["prediction"]
    class_values, inverse = np.unique(
        pred0.reshape(-1), return_inverse=True)

    dead_class_indices = {
        int(channel): int(np.searchsorted(class_values, stem_b[channel]))
        for channel in dead
    }
    required = universe(block["C_out"])
    counts = {key: 0 for key in required}
    candidates = []
    for attempt in range(1, search_limit + 1):
        class_targets = rng.integers(
            0, net.A + 1, size=class_values.size, dtype=np.int64)
        for index in dead_class_indices.values():
            class_targets[index] = 0
        retained = class_targets[inverse].reshape(stem_w.shape[0], height, width)
        baseline1 = conv_int(
            retained, block["W1"], block["b1"], 1, 3)
        primary = np.zeros(
            (block["C_out"], height, width), dtype=np.int64)
        main = conv_int(
            primary, block["W2"], block["b2"] + block["bs"], 1, 3)
        shortcut = conv_int(
            retained, block["S"],
            np.zeros(block["C_out"], dtype=np.int64), 1, 1)
        baseline2 = main + shortcut
        w_markers, s_markers = candidate_markers(baseline1, baseline2)
        candidate = {
            "attempt": int(attempt),
            "class_targets": class_targets,
            "retained": retained,
            "baseline1": baseline1,
            "baseline2": baseline2,
            "w_markers": w_markers,
            "s_markers": s_markers,
        }
        candidates.append(candidate)
        for key in anchor_coverage(candidate):
            if key in counts:
                counts[key] += 1
        if all(value >= min_cover for value in counts.values()):
            break
    if not all(value >= min_cover for value in counts.values()):
        missing = [key for key, value in counts.items() if value < min_cover]
        raise RuntimeError(
            "anchor search exhausted with under-covered markers %r" % missing)
    selected_anchors = choose_anchors(candidates, required, min_cover)
    accidental_by_channel = {}
    for dead_channel in dead.tolist():
        dead_value = int(stem_b[int(dead_channel)])
        accidental_by_channel[int(dead_channel)] = [
            (int(channel), int(y), int(x))
            for channel, y, x in np.argwhere(pred0 == dead_value).tolist()
            if int(channel) != int(dead_channel)]
    return {
        "image": image,
        "image_index": int(selected["image_index"]),
        "pred0": pred0,
        "class_values": class_values,
        "dead_channels": dead,
        "dead_class_indices": dead_class_indices,
        "accidental_coordinates_by_channel": accidental_by_channel,
        "accidental_count": int(selected["contamination"]),
        "chosen_image_clean": bool(selected["clean"]),
        "chosen_image_path": ("clean" if selected["clean"]
                              else "contaminated"),
        "image_contamination_counts": [int(row["contamination"])
                                       for row in image_rows],
        "candidates_tested": len(candidates),
        "anchors": selected_anchors,
    }


def line_candidates(intercept, observations, control_values):
    """All integer slopes whose full public control line occurs in the replies."""
    intercept = int(intercept)
    first = int(control_values[0])
    if first != 1:
        raise ValueError("the first control value must be one")
    candidates = np.unique(np.asarray(observations[first], dtype=np.int64)) - intercept
    for value in control_values[1:]:
        observed = np.unique(np.asarray(observations[int(value)], dtype=np.int64))
        wanted = intercept + int(value) * candidates
        indices = np.searchsorted(observed, wanted)
        valid = indices < observed.size
        clipped = np.clip(indices, 0, max(0, observed.size - 1))
        candidates = candidates[valid & (observed[clipped] == wanted)]
        if candidates.size == 0:
            break
    return np.unique(candidates).astype(np.int64)


def solve_boundary_candidate_system(equations, coefficient_bound,
                                    node_bound=1000000):
    """Exhaust finite boundary-slope sets and require one exact 3x3 tensor."""
    grouped = {kind: [equation for equation in equations
                      if equation["boundary_type"] == kind]
               for kind in range(9)}
    if any(not values for values in grouped.values()):
        return None, {"reason": "missing boundary type", "nodes": 0}
    selected = [min(grouped[kind], key=lambda item: len(
        item["slope_candidates"])) for kind in range(9)]
    matrix = np.stack([item["mask"] for item in selected])
    determinant = exact_integer_determinant(matrix)
    if abs(determinant) != 1:
        return None, {"reason": "non-unimodular boundary system", "nodes": 0}
    solutions = {}
    nodes = 0
    for rhs_values in itertools.product(*(
            item["slope_candidates"] for item in selected)):
        nodes += 1
        if nodes > int(node_bound):
            return None, {"reason": "node bound exceeded", "nodes": nodes,
                          "node_bound_exceeded": True}
        estimate, _determinant = solve_unimodular_system(
            matrix, np.asarray(rhs_values, dtype=np.int64))
        if np.any(np.abs(estimate) > int(coefficient_bound)):
            continue
        if all(int(np.dot(equation["mask"], estimate)) in
               equation["slope_candidates"] for equation in equations):
            solutions[estimate.tobytes()] = estimate
            if len(solutions) > 1:
                return None, {"reason": "multiple exact tensors",
                              "nodes": nodes, "tensor_classes": 2}
    if len(solutions) != 1:
        return None, {"reason": "no exact tensor", "nodes": nodes,
                      "tensor_classes": len(solutions)}
    return next(iter(solutions.values())), {
        "reason": None, "nodes": nodes, "tensor_classes": 1,
        "determinant": int(determinant)}


def recover_w1_columns(net, plan, observations, control_values):
    """Recover all first-convolution columns fed by tied stem classes."""
    block = net.blocks[0]
    recovered_w1 = np.asarray(block["W1"], dtype=np.int64).copy()
    coefficient_bound = (1 << (W_BITS - 1)) - 1
    channel_reports = []
    candidate_histogram = {}

    for dead_channel in plan["dead_channels"].tolist():
        accidental_delta = np.zeros(
            (int(block["C_in"]), 32, 32), dtype=np.int64)
        for channel, y, x in plan.get(
                "accidental_coordinates_by_channel", {}).get(
                    int(dead_channel), []):
            accidental_delta[int(channel), int(y), int(x)] = 1
        accidental_slope = conv_int(
            accidental_delta, block["W1"],
            np.zeros(block["C_out"], dtype=np.int64), 1, 3)
        conv_equations = {row: [] for row in range(block["C_out"])}
        for anchor_index, anchor in enumerate(plan["anchors"]):
            round1 = observations[anchor_index][dead_channel]
            for (row, kind), (y, x) in anchor["w_markers"].items():
                intercept = int(anchor["baseline1"][row, y, x])
                candidates = line_candidates(intercept, round1, control_values)
                candidate_histogram[str(int(candidates.size))] = (
                    candidate_histogram.get(str(int(candidates.size)), 0) + 1)
                if candidates.size:
                    adjusted = sorted(set(
                        int(value) - int(accidental_slope[row, y, x])
                        for value in candidates.tolist()))
                    conv_equations[row].append({
                        "mask": boundary_mask(y, x, 32, 32),
                        "slope_candidates": adjusted,
                        "anchor": int(anchor_index),
                        "boundary_type": int(kind),
                        "coordinate": [int(y), int(x)],
                    })
        row_reports = []
        for row in range(block["C_out"]):
            estimate, solve_info = solve_boundary_candidate_system(
                conv_equations[row], coefficient_bound)
            if estimate is None:
                raise RuntimeError(
                    "uncertified W1 system for input %d output %d: %s" %
                    (dead_channel, row, solve_info["reason"]))
            start = dead_channel * 9
            recovered_w1[row, start:start + 9] = estimate
            row_reports.append({
                "output_row": int(row),
                "w1_kernel": estimate.tolist(),
                "w1_nonzero": int(np.count_nonzero(estimate)),
                "w1_equations": len(conv_equations[row]),
                "w1_selected_determinant": int(solve_info["determinant"]),
                "w1_selected_unimodular": True,
                "w1_candidate_search_nodes": int(solve_info["nodes"]),
                "w1_solver": (
                    "complete finite boundary-slope enumeration with exact "
                    "unimodular solves and redundant-equation replay"),
            })
        channel_reports.append({
            "input_channel": int(dead_channel),
            "rows": row_reports,
        })

    original_w1 = np.asarray(block["W1"], dtype=np.int64)
    block["W1"] = recovered_w1
    expected_rows = int(len(plan["dead_channels"]) * block["C_out"])
    certified_rows = int(sum(len(item["rows"]) for item in channel_reports))
    return {
        "channels": channel_reports,
        "line_candidate_count_histogram": candidate_histogram,
        "w1_changed_coefficients": int(np.count_nonzero(recovered_w1 - original_w1)),
        "w1_recovered_nonzero_in_tied_columns": int(sum(
            np.count_nonzero(recovered_w1[:, channel * 9:(channel + 1) * 9])
            for channel in plan["dead_channels"])),
        "w1_expected_output_rows": expected_rows,
        "w1_certified_output_rows": certified_rows,
        "w1_columns_certified": bool(certified_rows == expected_rows),
    }


def run_anchor(proxy, plan, anchor, dead_channel, value):
    session = proxy.session()
    y0 = session.round([plan["image"].reshape(-1)], read=True)
    if not np.array_equal(np.sort(y0), np.sort(plan["pred0"].reshape(-1))):
        raise AssertionError("stem prediction multiset mismatch")
    targets = anchor["class_targets"].copy()
    for index in plan["dead_class_indices"].values():
        targets[index] = 0
    if dead_channel is not None:
        targets[plan["dead_class_indices"][int(dead_channel)]] = int(value)
    z1 = targets[class_index(plan["class_values"], y0)]
    y1 = session.round([z1], read=True)
    return y1


def varying_baseline_line_candidates(known, observations, control_values):
    """Slopes for a coordinate with a public, control-dependent W2 carrier."""
    first = int(control_values[0])
    if first != 1:
        raise ValueError("the first control value must be one")
    candidates = (
        np.unique(np.asarray(observations[first], dtype=np.int64))
        - int(known[first]))
    for value in control_values[1:]:
        value = int(value)
        observed = np.unique(np.asarray(observations[value], dtype=np.int64))
        wanted = int(known[value]) + value * candidates
        indices = np.searchsorted(observed, wanted)
        valid = indices < observed.size
        clipped = np.clip(indices, 0, max(0, observed.size - 1))
        candidates = candidates[valid & (observed[clipped] == wanted)]
        if candidates.size == 0:
            break
    return np.unique(candidates).astype(np.int64)


def prepare_shortcut_carrier(net, plan, anchor, dead_channel, value, rng):
    """Make a controllable W2 input and its known shortcut-free baseline."""
    block = net.blocks[0]
    retained = np.asarray(anchor["retained"], dtype=np.int64).copy()
    for channel in plan["dead_channels"]:
        retained[int(channel), :, :] = 0
    class_value = int(net.stem["b"][int(dead_channel)])
    retained[np.asarray(plan["pred0"], dtype=np.int64) == class_value] = int(value)
    predicted1 = conv_int(retained, block["W1"], block["b1"], 1, 3)
    class_values, inverse = np.unique(
        predicted1.reshape(-1), return_inverse=True)
    class_targets = rng.integers(
        0, net.A + 1, size=class_values.size, dtype=np.int64)
    primary = class_targets[inverse].reshape(predicted1.shape)
    main = conv_int(
        primary, block["W2"], block["b2"] + block["bs"], 1, 3)
    known_shortcut = conv_int(
        retained, block["S"],
        np.zeros(block["C_out"], dtype=np.int64), 1, 1)
    return {
        "retained": retained,
        "predicted1": predicted1,
        "class_values": class_values,
        "class_targets": class_targets,
        "known_baseline2": main + known_shortcut,
    }


def run_shortcut_carrier(proxy, plan, anchor, carrier):
    """Run one three-round session using clone-predicted class controllers."""
    session = proxy.session()
    y0 = session.round([plan["image"].reshape(-1)], read=True)
    if not np.array_equal(np.sort(y0), np.sort(plan["pred0"].reshape(-1))):
        raise AssertionError("stem prediction multiset mismatch")
    # The retained map is class-constant by construction.  Convert its canonical
    # class values to the fresh reply order without learning the permutation.
    stem_targets = anchor["class_targets"].copy()
    for channel, index in plan["dead_class_indices"].items():
        stem_targets[index] = int(carrier["retained"][int(channel), 0, 0])
    z1 = stem_targets[class_index(plan["class_values"], y0)]
    y1 = session.round([z1], read=True)
    if not np.array_equal(
            np.sort(y1), np.sort(carrier["predicted1"].reshape(-1))):
        raise AssertionError("completed W1 prediction multiset mismatch")
    z2 = carrier["class_targets"][class_index(
        carrier["class_values"], y1)]
    return session.round([z2], read=True)


def recover_shortcut_columns(net, plan, proxy, rng, control_values, repeats):
    """Recover tied shortcut columns after W1 enables a public W2 carrier."""
    block = net.blocks[0]
    original_s = np.asarray(block["S"], dtype=np.int64)
    recovered_s = original_s.copy()
    if (str(block.get("shortcut")) == "identity"
            and len(plan["dead_channels"]) == 1):
        dead_channel = int(plan["dead_channels"][0])
        scale, unused_rows = identity_shortcut_structure(
            block, plan["dead_channels"])
        if len(unused_rows) != 1:
            raise RuntimeError("singleton identity shortcut has no unique row")
        recovered_s[int(unused_rows[0]), dead_channel] = int(scale)
        block["S"] = recovered_s
        expected_rows = int(block["C_out"])
        return {
            "shortcut_channels": [{
                "input_channel": dead_channel,
                "structural_certificate": "public-scaled-identity",
                "rows": [{"output_row": int(row),
                          "shortcut": int(recovered_s[row, dead_channel])}
                         for row in range(int(block["C_out"]))],
            }],
            "shortcut_line_candidate_count_histogram": {},
            "shortcut_changed_coefficients": int(
                np.count_nonzero(recovered_s - original_s)),
            "shortcut_recovered_nonzero_in_tied_columns": int(
                np.count_nonzero(recovered_s[:, dead_channel])),
            "shortcut_carrier_repeats": 0,
            "shortcut_expected_output_rows": expected_rows,
            "shortcut_certified_output_rows": expected_rows,
            "shortcut_columns_certified": True,
        }
    candidate_histogram = {}
    channel_reports = []
    anchor = plan["anchors"][0]

    for dead_channel in plan["dead_channels"].tolist():
        singleton_slopes = {row: [] for row in range(block["C_out"])}
        repeat_reports = []
        for repeat in range(int(repeats)):
            carriers = {}
            observed = {}
            for value in control_values:
                value = int(value)
                carriers[value] = prepare_shortcut_carrier(
                    net, plan, anchor, dead_channel, value, rng)
                observed[value] = run_shortcut_carrier(
                    proxy, plan, anchor, carriers[value])

            unique_at_one = unique_mask(carriers[1]["known_baseline2"])
            markers_used = 0
            for row in range(block["C_out"]):
                coords = np.argwhere(unique_at_one[row])
                # A few independent spatial carriers per row are enough, while
                # redundant singleton slopes provide an internal consistency check.
                for y, x in coords[:32]:
                    known = {
                        int(value): int(
                            carriers[int(value)]["known_baseline2"][row, y, x])
                        for value in control_values
                    }
                    candidates = varying_baseline_line_candidates(
                        known, observed, control_values)
                    key = str(int(candidates.size))
                    candidate_histogram[key] = candidate_histogram.get(key, 0) + 1
                    markers_used += 1
                    if candidates.size == 1:
                        singleton_slopes[row].append(int(candidates[0]))
            repeat_reports.append({
                "repeat": int(repeat),
                "markers_tested": int(markers_used),
            })

        row_reports = []
        for row in range(block["C_out"]):
            slopes = singleton_slopes[row]
            if not slopes or len(set(slopes)) != 1:
                raise RuntimeError(
                    "shortcut carrier slopes are missing or inconsistent for "
                    "input %d output %d: %r" %
                    (dead_channel, row, sorted(set(slopes))))
            recovered_s[row, dead_channel] = int(slopes[0])
            row_reports.append({
                "output_row": int(row),
                "shortcut": int(slopes[0]),
                "singleton_carrier_markers": len(slopes),
            })
        channel_reports.append({
            "input_channel": int(dead_channel),
            "repeats": repeat_reports,
            "rows": row_reports,
        })

    block["S"] = recovered_s
    expected_rows = int(len(plan["dead_channels"]) * block["C_out"])
    certified_rows = int(sum(len(item["rows"]) for item in channel_reports))
    return {
        "shortcut_channels": channel_reports,
        "shortcut_line_candidate_count_histogram": candidate_histogram,
        "shortcut_changed_coefficients": int(
            np.count_nonzero(recovered_s - original_s)),
        "shortcut_recovered_nonzero_in_tied_columns": int(sum(
            np.count_nonzero(recovered_s[:, channel])
            for channel in plan["dead_channels"])),
        "shortcut_carrier_repeats": int(repeats),
        "shortcut_expected_output_rows": expected_rows,
        "shortcut_certified_output_rows": certified_rows,
        "shortcut_columns_certified": bool(certified_rows == expected_rows),
    }


class StrictCarrierFailure(RuntimeError):
    """The raw dead column was not certified; reachable completion remains valid."""


def activate_affine(values, eta, activation_max):
    """Apply the public quantised ReLU exactly as the recovered model does."""
    return np.clip(np.rint(
        np.maximum(np.asarray(values, dtype=np.int64), 0) / float(eta)),
        0, int(activation_max)).astype(np.int64)


def solve_unimodular_system(matrix, right_hand_side):
    """Solve an integer system only when its determinant is +1 or -1."""
    values = np.asarray(matrix, dtype=np.int64)
    rhs = np.asarray(right_hand_side, dtype=np.int64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("unimodular solve requires a square matrix")
    if rhs.shape != (values.shape[0],):
        raise ValueError("right-hand side has the wrong shape")
    determinant = exact_integer_determinant(values)
    if abs(determinant) != 1:
        raise ValueError("integer system is not unimodular")
    n = int(values.shape[0])
    augmented = [
        [Fraction(int(value)) for value in values[row].tolist()]
        + [Fraction(int(rhs[row]))]
        for row in range(n)
    ]
    for column in range(n):
        pivot = next((row for row in range(column, n)
                      if augmented[row][column]), None)
        if pivot is None:
            raise ValueError("unimodular system is singular")
        if pivot != column:
            augmented[column], augmented[pivot] = (
                augmented[pivot], augmented[column])
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            scale = augmented[row][column]
            if not scale:
                continue
            augmented[row] = [
                left - scale * right
                for left, right in zip(augmented[row], augmented[column])
            ]
    solution = [augmented[row][-1] for row in range(n)]
    if any(value.denominator != 1 for value in solution):
        raise AssertionError("unimodular solution is not integral")
    answer = np.asarray([int(value) for value in solution], dtype=np.int64)
    if not np.array_equal(values @ answer, rhs):
        raise AssertionError("unimodular solve failed exact replay")
    return answer, int(determinant)


def exact_multiset_replay(predicted, observed):
    """Require exact equality of the complete reply multiset."""
    return bool(np.array_equal(
        np.sort(np.asarray(predicted, dtype=np.int64).reshape(-1)),
        np.sort(np.asarray(observed, dtype=np.int64).reshape(-1))))


def deeper_dead_channel_specs(net, discovered=None):
    """Conv1 sources whose outgoing conv2 columns extraction omitted."""
    requested = None
    if discovered is not None:
        requested = defaultdict(list)
        for item in discovered:
            layer = str(item["layer"])
            if layer.endswith(".conv1") and layer != "conv1":
                requested[layer].extend(int(channel)
                                        for channel in item.get("channels", []))
    specs = []
    for block_index, block in enumerate(net.blocks):
        source_layer = str(block["name"]) + ".conv1"
        if requested is None:
            zero_rows = np.all(
                np.asarray(block["W1"], dtype=np.int64) == 0, axis=1)
            constants = activate_affine(
                np.asarray(block["b1"], dtype=np.int64),
                block["eta1"], net.A)
            channels = np.flatnonzero(
                zero_rows & (constants == 0)).astype(np.int64)
        else:
            channels = np.asarray(sorted(set(requested.get(source_layer, ()))),
                                  dtype=np.int64)
        if channels.size:
            if np.any(channels < 0) or np.any(channels >= block["C_out"]):
                raise ValueError("deeper omission channel is out of range")
            specs.append({
                "block_index": int(block_index),
                "block_name": str(block["name"]),
                "source_layer": source_layer,
                "source_round": int(1 + 2 * block_index),
                "dead_channels": channels,
            })
    return specs


def block_output_specs(net, discovered):
    """Singleton stride-1 block outputs with omitted next-block columns."""
    requested = defaultdict(list)
    for item in discovered or []:
        layer = str(item["layer"])
        if layer.endswith(".conv2"):
            requested[layer].extend(int(channel)
                                    for channel in item.get("channels", []))
    specs = []
    for block_index, block in enumerate(net.blocks[:-1]):
        source_layer = str(block["name"]) + ".conv2"
        channels = np.asarray(sorted(set(requested.get(source_layer, ()))),
                              dtype=np.int64)
        if not channels.size:
            continue
        consumer_index = block_index + 1
        consumer = net.blocks[consumer_index]
        specs.append({
            "source_kind": "block-output",
            "block_index": int(block_index),
            "consumer_block_index": int(consumer_index),
            "block_name": str(block["name"]),
            "consumer_block_name": str(consumer["name"]),
            "source_layer": source_layer,
            "consumer_layer": str(consumer["name"]) + ".conv1",
            "consumer_parameter": "W1",
            "source_round": int(2 + 2 * block_index),
            "dead_channels": channels,
            "source_biases": np.asarray(
                block["b2"] + block["bs"], dtype=np.int64),
            "stride": int(fp.block_stride(consumer["name"])),
        })
    return specs


def predict_prefix(net, rounds, meta, image, source_round,
                   prefix_zero_pins=None):
    """Predict every affine reply and retained input through a recovered prefix.

    ``prefix_zero_pins`` maps a round to affine reply values whose next-round
    inputs the attacker writes as zero; the prediction applies the same rule.
    """
    pins = {int(round_index): {int(value) for value in values}
            for round_index, values in (prefix_zero_pins or {}).items()}
    eta_by_round = {
        int(item["round"]): item["eta"]
        for item in meta if "eta" in item
    }
    current = np.asarray(image, dtype=np.int64)
    stored = {}
    records = []
    for round_index in range(int(source_round) + 1):
        spec = rounds[round_index]
        true_maps = []
        new_maps = iter([current])
        for input_index, input_spec in enumerate(spec.inputs):
            if input_spec["kind"] == "new":
                value = np.asarray(next(new_maps), dtype=np.int64)
                stored[(round_index, input_index)] = value
            else:
                value = stored[input_spec["src"]]
            true_maps.append(value)
        predicted = spec.bias_flat()
        for input_spec, value in zip(spec.inputs, true_maps):
            predicted = predicted + fp.apply_input(
                input_spec, value, spec.out_shape)
        predicted = predicted.reshape(spec.out_shape)
        records.append({
            "round": int(round_index),
            "input_map": np.asarray(current, dtype=np.int64).copy(),
            "predicted": np.asarray(predicted, dtype=np.int64),
        })
        if round_index < int(source_round):
            current = activate_affine(
                predicted, eta_by_round[round_index], net.A)
            for value in pins.get(round_index, ()):
                current[predicted == int(value)] = 0
    return records


def find_deeper_prefix_anchor(net, rounds, meta, spec, rng, search_limit,
                              prefix_zero_pins=None):
    """Find a nonzero prefix whose omitted affine values are isolated classes."""
    source_biases = spec.get("source_biases")
    if source_biases is None:
        block = net.blocks[spec["block_index"]]
        source_biases = np.asarray(block["b1"], dtype=np.int64)
    dead_values = [int(source_biases[int(channel)])
                   for channel in spec["dead_channels"]]
    if len(set(dead_values)) != len(dead_values):
        return None
    for attempt in range(1, int(search_limit) + 1):
        image = rng.integers(
            0, net.A + 1, size=(3, 32, 32), dtype=np.int64)
        records = predict_prefix(
            net, rounds, meta, image, spec["source_round"],
            prefix_zero_pins=prefix_zero_pins)
        source = records[-1]["predicted"]
        values, inverse, counts = np.unique(
            source.reshape(-1), return_inverse=True, return_counts=True)
        height, width = source.shape[1:]
        class_indices = {}
        isolated = True
        for channel, dead_value in zip(spec["dead_channels"], dead_values):
            class_index_value = int(np.searchsorted(values, dead_value))
            if (class_index_value >= values.size
                    or int(values[class_index_value]) != dead_value
                    or int(counts[class_index_value]) != height * width):
                isolated = False
                break
            class_indices[int(channel)] = class_index_value
        if (isolated and np.any(records[-1]["input_map"])
                and np.any(image)):
            return {
                "attempt": int(attempt),
                "image": image,
                "records": records,
                "source": source,
                "source_input": records[-1]["input_map"],
                "class_values": values,
                "inverse": inverse,
                "class_counts": counts,
                "dead_class_indices": class_indices,
            }
    return None


def predict_deeper_consumer(rounds, source_round, primary, retained=None):
    """Predict the complete immediate consumer reply of a source round."""
    consumer = rounds[int(source_round) + 1]
    predicted = consumer.bias_flat()
    for input_spec in consumer.inputs:
        if input_spec["kind"] == "new":
            value = np.asarray(primary, dtype=np.int64)
        elif retained is not None:
            value = np.asarray(retained, dtype=np.int64)
        else:
            raise ValueError("consumer requires an unavailable retained input")
        predicted = predicted + fp.apply_input(
            input_spec, value, consumer.out_shape)
    return predicted.reshape(consumer.out_shape)


def predict_shortcut_round(rounds, source_round, primary):
    """Predict the round after the consumer with a zero new input.

    Its retained input is the primary written in the consumer round, so the
    reply isolates the block's shortcut contribution of that primary.
    """
    consumer_round = int(source_round) + 1
    target = rounds[consumer_round + 1]
    predicted = target.bias_flat()
    for input_spec in target.inputs:
        if input_spec["kind"] == "new":
            value = np.zeros(input_spec["in_shape"], dtype=np.int64)
        else:
            if int(input_spec["src"][0]) != consumer_round:
                raise StrictCarrierFailure(
                    "shortcut round retains an input outside the consumer")
            value = np.asarray(primary, dtype=np.int64)
        predicted = predicted + fp.apply_input(
            input_spec, value, target.out_shape)
    return predicted.reshape(target.out_shape)


def run_deeper_anchor(proxy, net, rounds, meta, prefix, source_round,
                      class_targets, prefix_zero_pins=None, followups=()):
    """Traverse a replayed prefix while pinning completed constant classes.

    With ``followups``, each vector is sent in the next round after the
    consumer and the list of consumer and follow-up replies is returned.
    """
    eta_by_round = {
        int(item["round"]): item["eta"]
        for item in meta if "eta" in item
    }
    prefix_zero_pins = {
        int(round_index): {int(value) for value in values}
        for round_index, values in (prefix_zero_pins or {}).items()
    }
    session = proxy.session()
    previous_reply = None
    for round_index in range(int(source_round) + 1):
        record = prefix["records"][round_index]
        if round_index == 0:
            vector = prefix["image"].reshape(-1)
        else:
            previous_prediction = prefix["records"][round_index - 1][
                "predicted"]
            values = np.unique(previous_prediction.reshape(-1))
            targets = activate_affine(values, eta_by_round[round_index - 1], net.A)
            for affine_value in prefix_zero_pins.get(round_index - 1, ()):
                index = int(np.searchsorted(values, int(affine_value)))
                if index < values.size and int(values[index]) == int(affine_value):
                    targets[index] = 0
            vector = targets[class_index(values, previous_reply)]
        previous_reply = session.round([vector], read=True)
        if not exact_multiset_replay(record["predicted"], previous_reply):
            raise AssertionError(
                "recovered nonzero prefix mismatch at round %d" % round_index)
    source_reply = previous_reply
    primary = np.asarray(class_targets, dtype=np.int64)[class_index(
        prefix["class_values"], source_reply)]
    consumer_reply = session.round([primary], read=True)
    if not followups:
        return consumer_reply
    replies = [consumer_reply]
    for vector in followups:
        replies.append(session.round(
            [np.asarray(vector, dtype=np.int64).reshape(-1)], read=True))
    return replies


def reachable_equivalence_fallback(block, spec, activation_max, reason):
    """Install and certify the canonical zero representative only."""
    dead_channels = [int(channel) for channel in spec["dead_channels"]]
    for channel in dead_channels:
        start = channel * 9
        block["W2"][:, start:start + 9] = 0
    source_rows = np.asarray(block["W1"], dtype=np.int64)[dead_channels]
    source_bias = np.asarray(block["b1"], dtype=np.int64)[dead_channels]
    upper = source_bias + int(activation_max) * np.maximum(
        source_rows, 0).sum(axis=1)
    return {
        "certificate_kind": "reachable_function_equivalence",
        "strict_chosen_message_certificate": False,
        "weaker_than_strict_certificate": True,
        "strict_failure_reason": str(reason),
        "dead_source_channels": dead_channels,
        "source_rows_identically_zero": bool(np.all(source_rows == 0)),
        "source_affine_upper_bounds": [int(value) for value in upper],
        "source_activation_identically_zero": bool(np.all(upper <= 0)),
        "canonical_dead_columns_zero": bool(all(
            not np.any(block["W2"][:, channel * 9:(channel + 1) * 9])
            for channel in dead_channels)),
        "projected_live_map_shortcut_and_bias_preserved": True,
        "equivalence_scope": (
            "shortcut, combined bias, and live W2 columns are preserved; "
            "W2 columns fed by certified identically-zero source channels "
            "use the canonical zero representative"
        ),
    }


def recover_deeper_dead_columns(net, proxy, rng, control_values,
                                search_limit=256, min_cover=1,
                                discovered=None):
    """Strictly complete omitted conv1 columns below the stem, or fail closed."""
    specs = deeper_dead_channel_specs(net, discovered=discovered)
    specs.extend(block_output_specs(net, discovered))
    if not specs:
        return {
            "deeper_path_entered": False,
            "deeper_dead_channel_groups": [],
            "deeper_changed_coefficients": 0,
            "deeper_columns_certified": True,
            "deeper_replay_success": True,
            "reachable_equivalence_fallbacks": [],
        }
    rounds, meta = fp.build_r3_rounds(net, 32)
    source_rounds = {"conv1": 0}
    for block_index, block in enumerate(net.blocks):
        source_rounds[str(block["name"]) + ".conv1"] = 1 + 2 * block_index
        source_rounds[str(block["name"]) + ".conv2"] = 2 + 2 * block_index
    completed_sources = set()
    if discovered is not None:
        completed_sources.update(
            (str(item["layer"]), int(channel))
            for item in discovered if str(item["layer"]) == "conv1"
            for channel in item.get("channels", []))
    reports = []
    fallbacks = []
    total_changed = 0
    all_strict = True
    all_replay = True
    for spec in specs:
        current_partitions = (repartition_pending_sources(net, discovered)
                              if discovered is not None else [])
        prefix_zero_pins = defaultdict(set)
        for source_layer, channel in completed_sources:
            if source_layer not in source_rounds:
                continue
            tensor = source_tensor(net, source_layer, channel)
            if tensor["constant"]:
                prefix_zero_pins[source_rounds[source_layer]].add(
                    int(tensor["bias"]))
        # A pending source with a positive constant activation would feed its
        # unknown outgoing column into the prefix; write it as zero instead.
        for item in discovered or []:
            pending_layer = str(item["layer"])
            if pending_layer not in source_rounds:
                continue
            for pending_channel in item.get("channels", []):
                key = (pending_layer, int(pending_channel))
                if key in completed_sources:
                    continue
                tensor = source_tensor(net, pending_layer, pending_channel)
                if tensor["constant"] and tensor["constant_activation"] > 0:
                    prefix_zero_pins[source_rounds[pending_layer]].add(
                        int(tensor["bias"]))
        source_kind = str(spec.get("source_kind", "conv1"))
        consumer_block_index = int(spec.get(
            "consumer_block_index", spec["block_index"]))
        block = net.blocks[consumer_block_index]
        parameter = str(spec.get("consumer_parameter", "W2"))
        original = np.asarray(block[parameter], dtype=np.int64).copy()
        original_s = np.asarray(block["S"], dtype=np.int64).copy()
        try:
            if source_kind == "block-output":
                if int(spec.get("stride", 1)) != 1:
                    raise StrictCarrierFailure(
                        "%s has a stride-2 consumer pending phase 5" %
                        spec["source_layer"])
                if len(spec["dead_channels"]) != 1:
                    raise StrictCarrierFailure(
                        "%s block-output class is not singleton" %
                        spec["source_layer"])
            prefix = find_deeper_prefix_anchor(
                net, rounds, meta, spec, rng, search_limit,
                prefix_zero_pins=prefix_zero_pins)
            if prefix is None:
                raise StrictCarrierFailure(
                    "%s has no isolated nonzero prefix carrier" %
                    spec["block_name"])
            source_shape = prefix["source"].shape
            _channels, height, width = source_shape
            required = universe(block["C_out"])
            candidates = []
            coverage = {key: 0 for key in required}
            for attempt in range(1, int(search_limit) + 1):
                targets = rng.integers(
                    0, net.A + 1, size=prefix["class_values"].size,
                    dtype=np.int64)
                for class_index_value in prefix["dead_class_indices"].values():
                    targets[class_index_value] = 0
                primary = targets[prefix["inverse"]].reshape(source_shape)
                baseline = predict_deeper_consumer(
                    rounds, spec["source_round"], primary,
                    prefix["source_input"] if source_kind == "conv1" else None)
                markers, _unused = candidate_markers(baseline, baseline)
                candidate = {
                    "attempt": int(attempt),
                    "class_targets": targets,
                    "primary": primary,
                    "baseline": baseline,
                    "w_markers": markers,
                }
                candidates.append(candidate)
                for key in anchor_coverage(candidate):
                    if key in coverage:
                        coverage[key] += 1
                if all(count >= int(min_cover)
                       for count in coverage.values()):
                    break
            if not all(count >= int(min_cover)
                       for count in coverage.values()):
                missing = [key for key, count in coverage.items()
                           if count < int(min_cover)]
                raise StrictCarrierFailure(
                    "%s deeper marker multicover missed %d entries" %
                    (spec["block_name"], len(missing)))
            anchors = choose_anchors(candidates, required, int(min_cover))
            observations = {}
            for anchor_index, anchor in enumerate(anchors):
                observations[anchor_index] = {}
                for dead_channel in spec["dead_channels"].tolist():
                    observations[anchor_index][dead_channel] = {}
                    for value in control_values:
                        targets = anchor["class_targets"].copy()
                        targets[prefix["dead_class_indices"][
                            int(dead_channel)]] = int(value)
                        observations[anchor_index][dead_channel][int(value)] = (
                            run_deeper_anchor(
                                proxy, net, rounds, meta, prefix,
                                spec["source_round"], targets,
                                prefix_zero_pins=prefix_zero_pins))
            recovered = original.copy()
            channel_reports = []
            line_histogram = {}
            for dead_channel in spec["dead_channels"].tolist():
                row_reports = []
                for row in range(block["C_out"]):
                    equations = []
                    for anchor_index, anchor in enumerate(anchors):
                        replies = observations[anchor_index][dead_channel]
                        for (marker_row, kind), (y, x) in (
                                anchor["w_markers"].items()):
                            if int(marker_row) != int(row):
                                continue
                            slopes = line_candidates(
                                int(anchor["baseline"][row, y, x]),
                                replies, control_values)
                            key = str(int(slopes.size))
                            line_histogram[key] = line_histogram.get(key, 0) + 1
                            if slopes.size == 1:
                                equations.append({
                                    "mask": boundary_mask(
                                        y, x, height, width),
                                    "slope": int(slopes[0]),
                                    "kind": int(kind),
                                    "anchor": int(anchor_index),
                                    "coordinate": [int(y), int(x)],
                                })
                    selected = []
                    for kind in range(9):
                        matching = [item for item in equations
                                    if item["kind"] == kind]
                        if not matching:
                            raise StrictCarrierFailure(
                                "%s lacks a singleton line for input %d "
                                "output %d boundary %d" % (
                                    spec["block_name"], dead_channel,
                                    row, kind))
                        selected.append(matching[0])
                    matrix = np.stack([item["mask"] for item in selected])
                    rhs = np.asarray(
                        [item["slope"] for item in selected], dtype=np.int64)
                    try:
                        estimate, determinant = solve_unimodular_system(
                            matrix, rhs)
                    except (ValueError, AssertionError) as error:
                        raise StrictCarrierFailure(
                            "%s non-unimodular boundary system: %s" %
                            (spec["block_name"], error))
                    all_matrix = np.stack([item["mask"] for item in equations])
                    all_rhs = np.asarray(
                        [item["slope"] for item in equations], dtype=np.int64)
                    if not np.array_equal(all_matrix @ estimate, all_rhs):
                        raise StrictCarrierFailure(
                            "%s singleton boundary lines disagree" %
                            spec["block_name"])
                    start = int(dead_channel) * 9
                    recovered[row, start:start + 9] = estimate
                    row_reports.append({
                        "output_row": int(row),
                        "kernel": estimate.tolist(),
                        "determinant": int(determinant),
                        "singleton_equations": int(len(equations)),
                        "boundary_types": sorted(set(
                            int(item["kind"]) for item in equations)),
                    })
                channel_reports.append({
                    "input_channel": int(dead_channel),
                    "rows": row_reports,
                })
            block[parameter][...] = recovered
            shortcut_changed = 0
            shortcut_row = None
            if source_kind == "block-output":
                if str(block["shortcut"]) != "identity":
                    raise StrictCarrierFailure(
                        "%s projection shortcut is pending phase 5" %
                        spec["consumer_block_name"])
                shortcut_scale, unused_rows = identity_shortcut_structure(
                    block, spec["dead_channels"])
                if len(unused_rows) != 1:
                    raise StrictCarrierFailure(
                        "%s identity shortcut has no singleton unused row" %
                        spec["consumer_block_name"])
                shortcut_row = int(unused_rows[0])
                source_channel = int(spec["dead_channels"][0])
                block["S"][shortcut_row, source_channel] = int(shortcut_scale)
                shortcut_changed = int(np.count_nonzero(
                    np.asarray(block["S"], dtype=np.int64)
                    - original_s))
            replay_checks = []
            for anchor_index, anchor in enumerate(anchors):
                for dead_channel in spec["dead_channels"].tolist():
                    for value in control_values:
                        primary = np.asarray(
                            anchor["primary"], dtype=np.int64).copy()
                        primary[int(dead_channel), :, :] = int(value)
                        predicted = predict_deeper_consumer(
                            rounds, spec["source_round"], primary,
                            prefix["source_input"]
                            if source_kind == "conv1" else None)
                        observed = observations[anchor_index][dead_channel][
                            int(value)]
                        replay_checks.append(exact_multiset_replay(
                            predicted, observed))
            replay_ok = bool(replay_checks and all(replay_checks))
            if not replay_ok:
                raise StrictCarrierFailure(
                    "%s failed exact full-reply replay" % spec["block_name"])
            changed = int(np.count_nonzero(recovered - original))
            total_changed += changed + int(shortcut_changed)
            reports.append({
                "block": spec["block_name"],
                "source_kind": source_kind,
                "source_layer": spec["source_layer"],
                "consumer_layer": str(spec.get(
                    "consumer_layer", spec["block_name"] + ".conv2+shortcut")),
                "consumer_parameter": parameter,
                "dead_channels": spec["dead_channels"].tolist(),
                "source_partitions_at_first_query": current_partitions,
                "prefix_zero_pins": {
                    str(int(round_index)): sorted(int(value) for value in values)
                    for round_index, values in sorted(prefix_zero_pins.items())
                },
                "prefix_image_attempt": int(prefix["attempt"]),
                "prefix_image_sha256": sha256_bytes(
                    np.ascontiguousarray(prefix["image"]).tobytes()),
                "source_distinct_reply_values": int(
                    prefix["class_values"].size),
                "dead_reply_class_sizes": {
                    str(int(channel)): int(prefix["class_counts"][
                        prefix["dead_class_indices"][int(channel)]])
                    for channel in spec["dead_channels"]
                },
                "marker_candidates": int(len(candidates)),
                "marker_multicover": int(min_cover),
                "anchors": int(len(anchors)),
                "line_candidate_count_histogram": line_histogram,
                "changed_coefficients": changed,
                "shortcut_changed_coefficients": int(shortcut_changed),
                "shortcut_output_row": shortcut_row,
                "columns_certified": True,
                "strict_chosen_message_certificate": True,
                "replay_checks": int(len(replay_checks)),
                "replay_success": True,
                "channels": channel_reports,
            })
            completed_sources.update(
                (spec["source_layer"], int(channel))
                for channel in spec["dead_channels"])
        except StrictCarrierFailure as error:
            all_strict = False
            all_replay = False
            block[parameter][...] = original
            block["S"][...] = original_s
            if source_kind == "conv1":
                fallback = reachable_equivalence_fallback(
                    block, spec, net.A, error)
            else:
                fallback = {
                    "certificate_kind": "recorded-outcome-d",
                    "strict_chosen_message_certificate": False,
                    "weaker_than_strict_certificate": False,
                    "strict_failure_reason": str(error),
                }
            fallbacks.append({
                "block": spec["block_name"],
                "source_kind": source_kind,
                "source_layer": spec["source_layer"],
                "consumer_layer": str(spec.get(
                    "consumer_layer", spec["block_name"] + ".conv2+shortcut")),
                "consumer_parameter": parameter,
                **fallback,
            })
            reports.append({
                "block": spec["block_name"],
                "source_kind": source_kind,
                "source_layer": spec["source_layer"],
                "consumer_layer": str(spec.get(
                    "consumer_layer", spec["block_name"] + ".conv2+shortcut")),
                "consumer_parameter": parameter,
                "dead_channels": spec["dead_channels"].tolist(),
                "changed_coefficients": 0,
                "columns_certified": False,
                "strict_chosen_message_certificate": False,
                "replay_success": False,
                "reachable_equivalence_fallback": fallback,
            })
    return {
        "deeper_path_entered": True,
        "deeper_dead_channel_groups": reports,
        "deeper_changed_coefficients": int(total_changed),
        "deeper_columns_certified": bool(all_strict),
        "deeper_replay_success": bool(all_replay),
        "reachable_equivalence_fallbacks": fallbacks,
    }


def fresh_completed_edge_verification(proxy, net, expected_edges, rng,
                                      used_carrier_digests=()):
    """Verify completed edges on fresh carriers at controls {1,U}."""
    pool = FreshCarrierPool(
        rng, (3, 32, 32), 0, net.A,
        used_digests=used_carrier_digests)
    block = net.blocks[0]
    rounds, meta = fp.build_r3_rounds(net, 32)
    records = []
    used = set(str(value) for value in used_carrier_digests)
    for edge in expected_edges:
        source_layer = str(edge["source_layer"])
        if source_layer != "conv1":
            block_output = source_layer.endswith(".conv2")
            if not (source_layer.endswith(".conv1") or block_output):
                records.append({
                    "edge_id": str(edge["edge_id"]),
                    "success": False,
                    "outcome": "d",
                    "reason": (
                        "fresh verification path is not installed for this source"),
                })
                continue
            suffix = ".conv2" if block_output else ".conv1"
            block_name = source_layer[:-len(suffix)]
            block_index = next(index for index, candidate in enumerate(net.blocks)
                               if str(candidate["name"]) == block_name)
            spec = {
                "block_index": int(block_index),
                "block_name": block_name,
                "source_layer": source_layer,
                "source_round": int((2 if block_output else 1)
                                    + 2 * block_index),
                "dead_channels": np.asarray(
                    [int(edge["source_channel"])], dtype=np.int64),
            }
            if block_output:
                source_block = net.blocks[block_index]
                spec["source_biases"] = np.asarray(
                    source_block["b2"] + source_block["bs"], dtype=np.int64)
            shortcut_edge = bool(block_output and str(edge["parameter"]) == "S")
            retained_input = None
            prefix = None
            for _attempt in range(64):
                candidate = find_deeper_prefix_anchor(
                    net, rounds, meta, spec, rng, 256)
                if candidate is None:
                    break
                digest = sha256_bytes(np.ascontiguousarray(
                    candidate["image"]).tobytes())
                if digest not in used:
                    prefix = candidate
                    used.add(digest)
                    break
            if prefix is None:
                records.append({
                    "edge_id": str(edge["edge_id"]),
                    "success": False, "outcome": "d",
                    "reason": "no unused fresh deeper carrier",
                })
                continue
            source_channel = int(edge["source_channel"])
            source_class = prefix["dead_class_indices"][source_channel]
            if not block_output:
                retained_input = prefix["source_input"]
            predictions = {}
            observations = {}
            admissible = []

            def fresh_prediction(primary):
                consumer = predict_deeper_consumer(
                    rounds, spec["source_round"], primary, retained_input)
                if not shortcut_edge:
                    return consumer, None
                return consumer, predict_shortcut_round(
                    rounds, spec["source_round"], primary)

            for control in range(1, int(net.A) + 1):
                targets = np.zeros(prefix["class_values"].size,
                                   dtype=np.int64)
                targets[source_class] = int(control)
                primary = targets[prefix["inverse"]].reshape(
                    prefix["source"].shape)
                consumer, following = fresh_prediction(primary)
                bound = int(np.abs(consumer).max())
                if following is not None:
                    bound = max(bound, int(np.abs(following).max()))
                limit = ((1 << (REPLY_BITS - 1)) - 1
                         if REPLY_BITS else None)
                if limit is None or bound <= limit:
                    admissible.append(int(control))
            if not admissible:
                records.append({
                    "edge_id": str(edge["edge_id"]),
                    "success": False, "outcome": "d",
                    "reason": "fresh deeper carrier has no admissible control",
                })
                continue
            maximum = max(admissible)
            consumer_replayed = True
            for control in sorted(set((1, maximum))):
                targets = np.zeros(prefix["class_values"].size,
                                   dtype=np.int64)
                targets[source_class] = int(control)
                primary = targets[prefix["inverse"]].reshape(
                    prefix["source"].shape)
                consumer, following = fresh_prediction(primary)
                if following is None:
                    predictions[int(control)] = consumer
                    observations[int(control)] = run_deeper_anchor(
                        proxy, net, rounds, meta, prefix,
                        spec["source_round"], targets)
                else:
                    shortcut_round = rounds[int(spec["source_round"]) + 2]
                    zero_message = np.zeros(
                        int(np.prod(next(
                            item["in_shape"] for item in shortcut_round.inputs
                            if item["kind"] == "new"))), dtype=np.int64)
                    replies = run_deeper_anchor(
                        proxy, net, rounds, meta, prefix,
                        spec["source_round"], targets,
                        followups=(zero_message,))
                    consumer_replayed = (consumer_replayed and
                                         exact_multiset_replay(
                                             consumer, replies[0]))
                    predictions[int(control)] = following
                    observations[int(control)] = replies[1]
            reservation = {
                "carrier_sha256": digest,
                "reservation_index": len(pool.records),
            }
            record = fresh_verification_record(
                edge, reservation, maximum, predictions, observations)
            if not consumer_replayed:
                record["success"] = False
                record["reason"] = "fresh consumer reply did not replay"
            record.update({
                "outcome": "b-det" if record["success"] else "d",
                "derived_control_max": int(maximum),
                "source": ("block-output-class-constant" if block_output
                           else "deeper-class-constant"),
            })
            records.append(record)
            continue
        reservation = pool.reserve(edge["edge_id"])
        used.add(str(reservation["carrier_sha256"]))
        image = reservation["carrier"]
        predicted0 = conv_int(image, net.stem["W"], net.stem["b"], 1, 3)
        class_values, inverse = np.unique(
            predicted0.reshape(-1), return_inverse=True)
        source_value = int(net.stem["b"][int(edge["source_channel"])])
        source_index = int(np.searchsorted(class_values, source_value))
        if (source_index >= class_values.size
                or int(class_values[source_index]) != source_value):
            records.append({
                "edge_id": str(edge["edge_id"]),
                "success": False,
                "outcome": "d",
                "reason": "fresh carrier does not expose the source class",
            })
            continue

        def predict(control):
            targets = np.zeros(class_values.size, dtype=np.int64)
            targets[source_index] = int(control)
            retained = targets[inverse].reshape(predicted0.shape)
            predicted1 = conv_int(retained, block["W1"], block["b1"], 1, 3)
            if str(edge["parameter"]) == "W1":
                return retained, predicted1, None
            primary = np.zeros(
                (int(block["C_out"]), 32, 32), dtype=np.int64)
            predicted2 = (
                conv_int(primary, block["W2"], block["b2"] + block["bs"], 1, 3)
                + conv_int(retained, block["S"],
                           np.zeros(block["C_out"], dtype=np.int64), 1, 1))
            return retained, predicted1, predicted2

        admissible = []
        limit = ((1 << (REPLY_BITS - 1)) - 1 if REPLY_BITS else None)
        for control in range(1, int(net.A) + 1):
            _retained, predicted1, predicted2 = predict(control)
            bound = int(np.abs(predicted1).max())
            if predicted2 is not None:
                bound = max(bound, int(np.abs(predicted2).max()))
            if limit is None or bound <= limit:
                admissible.append(int(control))
        if not admissible:
            records.append({
                "edge_id": str(edge["edge_id"]),
                "success": False,
                "outcome": "d",
                "reason": "fresh carrier has no admissible control",
            })
            continue
        maximum = max(admissible)
        predictions = {}
        observations = {}
        source_counters = {}
        for control in sorted(set((1, maximum))):
            retained, predicted1, predicted2 = predict(control)
            predictions[int(control)] = (
                predicted1 if predicted2 is None else predicted2)
            session = proxy.session()
            observed0 = session.round([image.reshape(-1)], read=True)
            if value_counter(observed0) != value_counter(predicted0):
                raise AssertionError("fresh verification source replay failed")
            targets = np.zeros(class_values.size, dtype=np.int64)
            targets[source_index] = int(control)
            message = targets[class_index(class_values, observed0)]
            observed1 = session.round([message], read=True)
            if predicted2 is None:
                observations[int(control)] = observed1
            else:
                observed2 = session.round([
                    np.zeros(int(block["C_out"]) * 32 * 32,
                             dtype=np.int64)], read=True)
                observations[int(control)] = observed2
            source_counters[str(int(control))] = value_counter(observed0)
        record = fresh_verification_record(
            edge, reservation, maximum, predictions, observations)
        record.update({
            "outcome": "b-det" if record["success"] else "d",
            "derived_control_max": int(maximum),
            "source_reply_counters": source_counters,
        })
        records.append(record)
    return {
        "records": records,
        "edges_expected": len(expected_edges),
        "edges_verified": int(sum(record.get("success") is True
                                  for record in records)),
        "fresh_carriers": int(sum(
            "carrier_sha256" in record for record in records)),
        "all_carriers_distinct": bool(
            len([record for record in records if "carrier_sha256" in record])
            == len({record["carrier_sha256"] for record in records
                    if "carrier_sha256" in record})),
        "success": bool(len(records) == len(expected_edges)
                        and records
                        and all(record.get("success") is True
                                for record in records)),
    }


def attacker_worker(connection, manifest, config):
    started = time.time()
    stage_handle = open_stage_diagnostics(config["stage_log"])
    stage_progress(stage_handle, "completion-attacker-start", started)
    report = {
        **config["run_binding"],
        "schema": "p050-class-aware-attacker-v3",
        "status": "initialising",
        "pid": os.getpid(),
        "start_method": "spawn",
    }
    proxy = None
    try:
        view_audit = audit_attacker_view(config, globals())
        guard = install_data_guard(config["forbidden_roots"])
        public_net = zero_network_from_manifest(manifest)
        if secret_nonzero_count(public_net) != 0:
            raise AssertionError("public network contains a nonzero secret entry")
        if sha256_bytes(canonical_json(manifest)) != config[
                "public_manifest_sha256"]:
            raise AssertionError("public manifest hash mismatch")
        recovered = load_network(
            config["source_arrays"], config["source_meta"])
        source_digest = model_digest(recovered)
        expected_edges = verifier_owned_edge_inventory(
            recovered, config["expected_dead_channels"])
        inventory_reconciliation = reconcile_reported_inventory(
            expected_edges, config["expected_omission_ledger"])
        if not inventory_reconciliation["success"]:
            raise RuntimeError(
                "extraction omission ledger disagrees with verifier inventory")
        source_partitions_before = repartition_pending_sources(
            recovered, config["expected_dead_channels"])
        rng = np.random.default_rng([config["attack_seed"], 41])
        public_rounds, _ = fp.build_r3_rounds(public_net, 32)
        proxy = RpcOracleView(connection, public_rounds, public_net.A)
        tied_mode = tied_completion_trigger(recovered)
        deeper_specs = deeper_dead_channel_specs(
            recovered, discovered=config["expected_dead_channels"])
        labelled_trigger = "tied-stem-members" if tied_mode else None
        distinct_plan = None
        if (not tied_mode
                and constant_stem_source_channels(recovered).size):
            # The distinct anchor search is offline.  When it cannot cover
            # every marker, the labelled schedule decodes each stem class
            # (all of size one) without having issued any query.
            try:
                distinct_plan = find_public_image_and_anchors(
                    recovered, rng, config["search_limit"],
                    config["min_cover"],
                    force_contaminated=config.get(
                        "force_contaminated_plan", False))
            except RuntimeError as error:
                if not str(error).startswith("anchor search exhausted"):
                    raise
                tied_mode = True
                labelled_trigger = (
                    "distinct-anchor-search-exhausted: %s" % str(error)[:200])
        if tied_mode:
            plans = find_tied_public_plans(
                recovered, rng, allow_singletons_only=True)
            available_rows = list(plans[0]["unused_shortcut_rows"])
            tied_groups = []
            for class_plan in plans:
                class_plan["available_shortcut_rows"] = list(available_rows)
                group = tied_class_completion(
                    recovered, class_plan, proxy, rng,
                    config["control_values"])
                tied_groups.append(group)
                assigned = set(int(row) for row in
                               group["assigned_shortcut_rows"])
                available_rows = [row for row in available_rows
                                  if int(row) not in assigned]
            candidate_histogram = Counter()
            for group in tied_groups:
                candidate_histogram.update({
                    int(size): int(count) for size, count in
                    group["coefficient_candidate_size_histogram"].items()
                })
            all_dead = sorted(channel for group in tied_groups
                              for channel in group["dead_channels"])
            recovery = {
                "mode": "labelled-impulse-tied-classes-v2",
                "completion_trigger": labelled_trigger,
                "tied_class_groups": tied_groups,
                "dead_channels": all_dead,
                "w1_columns_certified": bool(all(
                    group["w1_columns_certified"] for group in tied_groups)),
                "shortcut_columns_certified": bool(all(
                    group["shortcut_columns_certified"]
                    for group in tied_groups)),
                "w1_expected_output_rows": int(sum(
                    group["w1_expected_output_rows"]
                    for group in tied_groups)),
                "w1_certified_output_rows": int(sum(
                    group["w1_certified_output_rows"]
                    for group in tied_groups)),
                "shortcut_expected_output_rows": int(sum(
                    group["shortcut_expected_output_rows"]
                    for group in tied_groups)),
                "shortcut_certified_output_rows": int(sum(
                    group["shortcut_certified_output_rows"]
                    for group in tied_groups)),
                "w1_changed_coefficients": int(sum(
                    group["w1_changed_coefficients"]
                    for group in tied_groups)),
                "shortcut_changed_coefficients": int(sum(
                    group["shortcut_changed_coefficients"]
                    for group in tied_groups)),
                "aggregate_records_replayed": int(sum(
                    group["aggregate_records_replayed"]
                    for group in tied_groups)),
                "isolated_records_replayed": int(sum(
                    group["isolated_records_replayed"]
                    for group in tied_groups)),
                "isolated_attempts": int(max(
                    group["isolated_attempts"] for group in tied_groups)),
                "session_bound": int(sum(
                    group["session_bound"] for group in tied_groups)),
                "member_identity_certificate": "identity-shortcut-bijection",
                "coefficient_candidate_size_histogram": {
                    str(size): int(count) for size, count in
                    sorted(candidate_histogram.items())},
            }
            deeper_recovery = recover_deeper_dead_columns(
                recovered, proxy, rng, config["control_values"],
                search_limit=config["search_limit"],
                min_cover=config["min_cover"],
                discovered=config["expected_dead_channels"])
            recovery.update(deeper_recovery)
            plan = {
                "dead_channels": np.asarray(all_dead, dtype=np.int64),
                "plans": plans,
                "image": plans[0]["image"],
            }
            baseline_checks = [{
                "kind": "aggregate-and-isolated-exact-replay",
                "round1_multiset_equal": True,
                "records": int(
                    recovery["aggregate_records_replayed"]
                    + recovery["isolated_records_replayed"]),
            }]
            closure_audit = {
                "probes": int(recovery["isolated_records_replayed"]),
                "round1_equal": int(recovery["isolated_records_replayed"]),
                "round2_equal": int(recovery["isolated_records_replayed"]),
                "success": True,
                "certificate": "labelled impulse complete-Counter replay",
            }
        else:
            stem_dead = constant_stem_source_channels(recovered)
            if stem_dead.size:
                plan = distinct_plan
                observations = {}
                baseline_checks = []
                for anchor_index, anchor in enumerate(plan["anchors"]):
                    base1 = run_anchor(proxy, plan, anchor, None, 0)
                    check1 = bool(np.array_equal(
                        np.sort(base1),
                        np.sort(anchor["baseline1"].reshape(-1))))
                    baseline_checks.append({
                        "anchor": int(anchor_index),
                        "round1_multiset_equal": check1,
                    })
                    if not check1:
                        raise AssertionError(
                            "zero-tied-class baseline does not match clone")
                    observations[anchor_index] = {}
                    for dead_channel in plan["dead_channels"].tolist():
                        observations[anchor_index][dead_channel] = {}
                        for value in config["control_values"]:
                            y1 = run_anchor(
                                proxy, plan, anchor, dead_channel, value)
                            observations[anchor_index][dead_channel][int(value)] = y1
                w1_recovery = recover_w1_columns(
                    recovered, plan, observations, config["control_values"])
                shortcut_recovery = recover_shortcut_columns(
                    recovered, plan, proxy, rng, config["control_values"],
                    config["shortcut_carrier_repeats"])
                closure_audit = {
                    "success": None,
                    "certificate": "superseded by fresh per-edge verification",
                }
            else:
                plan = {
                    "dead_channels": np.asarray([], dtype=np.int64),
                    "candidates_tested": 0,
                    "anchors": [],
                }
                baseline_checks = [{
                    "kind": "no-constant-zero-stem-channel",
                    "round1_multiset_equal": True,
                }]
                w1_recovery = {
                    "dead_channels": [],
                    "w1_changed_coefficients": 0,
                    "w1_expected_output_rows": 0,
                    "w1_certified_output_rows": 0,
                    "w1_columns_certified": True,
                }
                shortcut_recovery = {
                    "shortcut_changed_coefficients": 0,
                    "shortcut_expected_output_rows": 0,
                    "shortcut_certified_output_rows": 0,
                    "shortcut_columns_certified": True,
                }
                closure_audit = {
                    "probes": 0,
                    "round1_equal": 0,
                    "round2_equal": 0,
                    "success": True,
                    "certificate": "no constant-zero stem channel to audit",
                }
            deeper_recovery = recover_deeper_dead_columns(
                recovered, proxy, rng, config["control_values"],
                search_limit=config["search_limit"],
                min_cover=config["min_cover"],
                discovered=config["expected_dead_channels"])
            recovery = dict(w1_recovery)
            recovery.update(shortcut_recovery)
            recovery.update(deeper_recovery)
            recovery["dead_channels"] = plan["dead_channels"].tolist()
            recovery["completion_trigger"] = "distinct-stem-or-deeper-dead-channel"
        coverage = reconcile_completion_coverage(
            config["expected_dead_channels"], recovery)
        used_carrier_digests = []
        if isinstance(plan, dict) and "image" in plan:
            used_carrier_digests.append(sha256_bytes(
                np.ascontiguousarray(plan["image"]).tobytes()))
        used_carrier_digests.extend(
            str(group["prefix_image_sha256"])
            for group in recovery.get("deeper_dead_channel_groups", [])
            if group.get("prefix_image_sha256"))
        fresh_verification = fresh_completed_edge_verification(
            proxy, recovered, expected_edges, rng,
            used_carrier_digests=used_carrier_digests)
        closure_audit = fresh_verification
        edge_reports = edge_reports_from_recovery(expected_edges, recovery)
        deterministic_completion_closure = deterministic_closure(
            expected_edges, edge_reports, config["expected_dead_channels"])
        source_partitions_after = repartition_pending_sources(
            recovered, config["expected_dead_channels"])
        save_network(
            recovered, config["completed_arrays"], config["completed_meta"])
        oracle_stats = proxy._stats()
        server_close = proxy.close()
        success = bool(
            all(item["round1_multiset_equal"] for item in baseline_checks)
            and completion_columns_certified(recovery)
            and coverage["success"]
            and inventory_reconciliation["success"]
            and deterministic_completion_closure["success"]
            and closure_audit["success"]
            and guard["forbidden_open_attempts"] == 0
            and oracle_stats.get("inadmissible_entries") == 0
            and oracle_stats.get("n_rounding_failures") == 0
            and server_close.get("transcript_hash_match")
        )
        report.update({
            "status": "complete",
            "success": success,
            "public_manifest_sha256": config["public_manifest_sha256"],
            "public_secret_nonzero_entries": secret_nonzero_count(public_net),
            "forbidden_open_attempts": int(guard["forbidden_open_attempts"]),
            "forbidden_open_sample": guard["sample"],
            "attacker_view_audit": view_audit,
            "source_model_sha256": source_digest,
            "completed_model_sha256": model_digest(recovered),
            "source_arrays_sha256": sha256_file(config["source_arrays"]),
            "source_meta_sha256": sha256_file(config["source_meta"]),
            "completed_arrays_sha256": sha256_file(config["completed_arrays"]),
            "completed_meta_sha256": sha256_file(config["completed_meta"]),
            "completion_mode": (
                "labelled-impulse-tied-classes-v2" if tied_mode
                else "distinct-dead-class-v1"),
            "dead_channels_discovered_from_clone": plan[
                "dead_channels"].tolist(),
            "stem_reply_class_sizes": ({
                str(int(channel)): int(np.sum(
                    plan["pred0"] == recovered.stem["b"][channel]))
                for channel in plan["dead_channels"]
            } if "pred0" in plan else {}),
            "chosen_image_path": plan.get("chosen_image_path"),
            "chosen_image_accidental_count": plan.get("accidental_count"),
            "anchor_candidates_tested": (
                int(plan["candidates_tested"]) if not tied_mode else None),
            "anchors_selected": (
                len(plan["anchors"]) if not tied_mode else None),
            "selected_anchor_attempts": (
                [int(anchor["attempt"]) for anchor in plan["anchors"]]
                if not tied_mode else []),
            "minimum_marker_cover": int(config["min_cover"]),
            "shortcut_carrier_repeats": int(
                config["shortcut_carrier_repeats"]),
            "control_values": list(config["control_values"]),
            "baseline_checks": baseline_checks,
            "recovery": recovery,
            "completion_coverage": coverage,
            "verifier_owned_edge_inventory": expected_edges,
            "extraction_inventory_reconciliation": inventory_reconciliation,
            "edge_completion_reports": edge_reports,
            "deterministic_completion_closure": deterministic_completion_closure,
            "fresh_edge_verification": fresh_verification,
            "source_partitions_before": source_partitions_before,
            "source_partitions_after": source_partitions_after,
            "uncovered_dead_channel_pairs": coverage["uncovered_pairs"],
            "completed_clone_closure_audit": closure_audit,
            "oracle_stats_before_close": oracle_stats,
            "server_close": server_close,
        })
    except Exception as exc:
        report.update({
            "status": "error",
            "success": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
        if proxy is not None:
            try:
                report["server_close"] = proxy.close()
            except Exception:
                pass
    finally:
        report["wall_time_sec"] = round(time.time() - started, 3)
        with open(config["attacker_report"], "w", encoding="utf-8") as handle:
            json.dump(jsonable(report), handle, indent=2, sort_keys=True)
            handle.write("\n")
        try:
            connection.close()
        except Exception:
            pass
        stage_progress(stage_handle, "completion-attacker-stop", started,
                       status=report.get("status"))
        close_stage_diagnostics(stage_handle)
    raise SystemExit(0 if report.get("success") else 1)


class StrictPermutationLimit(RuntimeError):
    """The declared exact row-permutation enumeration bound was exceeded."""


def tensor_identical_row_permutations(
        recovered_w, recovered_b, expected_w, expected_b, limit=4096):
    """All exact row maps induced only by tensor-identical row classes."""
    recovered_w = np.asarray(recovered_w, dtype=np.int64)
    recovered_b = np.asarray(recovered_b, dtype=np.int64)
    expected_w = np.asarray(expected_w, dtype=np.int64)
    expected_b = np.asarray(expected_b, dtype=np.int64)
    if recovered_w.shape != expected_w.shape or recovered_b.shape != expected_b.shape:
        return []
    recovered_buckets = defaultdict(list)
    expected_buckets = defaultdict(list)
    for index in range(recovered_w.shape[0]):
        recovered_buckets[
            recovered_w[index].tobytes() + recovered_b[index].tobytes()
        ].append(index)
        expected_buckets[
            expected_w[index].tobytes() + expected_b[index].tobytes()
        ].append(index)
    if set(recovered_buckets) != set(expected_buckets):
        return []
    keys = sorted(recovered_buckets)
    choices = []
    total = 1
    for key in keys:
        recovered_indices = sorted(recovered_buckets[key])
        expected_indices = sorted(expected_buckets[key])
        if len(recovered_indices) != len(expected_indices):
            return []
        class_count = math.factorial(len(expected_indices))
        if total * class_count > int(limit):
            raise StrictPermutationLimit(
                "tensor-identical row permutation bound exceeded: %d > %d" %
                (total * class_count, int(limit)))
        permutations = list(itertools.permutations(expected_indices))
        total *= class_count
        choices.append((recovered_indices, permutations))
    results = []
    for selected in itertools.product(*(item[1] for item in choices)):
        permutation = np.full(recovered_w.shape[0], -1, dtype=np.int64)
        for (recovered_indices, _), expected_indices in zip(choices, selected):
            for recovered_index, expected_index in zip(
                    recovered_indices, expected_indices):
                permutation[int(recovered_index)] = int(expected_index)
        results.append(permutation)
    return results


def strict_structural_certificate(private, recovered, enumeration_bound=4096):
    """Backtrack exact coherent gauges across every tensor-identical row class."""
    enumeration_bound = int(enumeration_bound)
    if enumeration_bound <= 0:
        raise ValueError("enumeration_bound must be positive")
    eta_exact = bool(
        private.A == recovered.A
        and private.stem["eta"] == recovered.stem["eta"]
        and len(private.blocks) == len(recovered.blocks)
        and all(
            truth["name"] == clone["name"]
            and truth["shortcut"] == clone["shortcut"]
            and truth["eta1"] == clone["eta1"]
            and truth["eta"] == clone["eta"]
            for truth, clone in zip(private.blocks, recovered.blocks)))
    record_specs = [("conv1", "stem")]
    for truth in private.blocks:
        name = str(truth["name"])
        record_specs.extend([
            (name + ".conv1", "conv1"),
            (name + ".shortcut", "shortcut"),
            (name + ".conv2", "conv2"),
        ])
    record_specs.append(("fc", "labelled_fc"))
    expected_records = len(record_specs)
    state = {
        "assignments_tested": 0,
        "bound_exceeded": False,
        "unresolved_layer": None,
        "unresolved_reason": None,
        "best_records": None,
        "accepted_records": None,
        "accepted_stem": None,
        "stem_available": 0,
        "stem_tested": 0,
    }

    def failure_record(name, kind, reason, **fields):
        record = {
            "name": name,
            "kind": kind,
            "success": False,
            "unresolved": True,
            "unresolved_reason": str(reason),
        }
        record.update(fields)
        return record

    def consider(records, reason, fields=None):
        candidate = list(records)
        if len(candidate) < expected_records:
            name, kind = record_specs[len(candidate)]
            candidate.append(failure_record(
                name, kind, reason, **(fields or {})))
        while len(candidate) < expected_records:
            name, kind = record_specs[len(candidate)]
            candidate.append(failure_record(
                name, kind, "downstream frame unresolved"))
        successful = sum(bool(item.get("success")) for item in candidate)
        previous = state["best_records"]
        previous_successful = (-1 if previous is None else sum(
            bool(item.get("success")) for item in previous))
        if successful > previous_successful:
            state["best_records"] = candidate

    def candidates(recovered_w, recovered_b, expected_w, expected_b, layer):
        remaining = enumeration_bound - state["assignments_tested"]
        try:
            return tensor_identical_row_permutations(
                recovered_w, recovered_b, expected_w, expected_b,
                limit=remaining)
        except StrictPermutationLimit as error:
            state["bound_exceeded"] = True
            if state["unresolved_layer"] is None:
                state["unresolved_layer"] = str(layer)
                state["unresolved_reason"] = str(error)
            return None

    def consume_assignment(layer):
        if state["assignments_tested"] >= enumeration_bound:
            state["bound_exceeded"] = True
            if state["unresolved_layer"] is None:
                state["unresolved_layer"] = str(layer)
                state["unresolved_reason"] = (
                    "global coherent permutation enumeration bound exceeded")
            return False
        state["assignments_tested"] += 1
        return True

    def record_conv1(clone, truth, expected_w, permutation):
        exact, error = frame_check(
            clone["W1"], clone["b1"], expected_w, truth["b1"], permutation)
        return {
            "name": str(truth["name"]) + ".conv1",
            "kind": "conv1",
            "rows_matched": int(clone["W1"].shape[0]),
            "row_count": int(clone["W1"].shape[0]),
            "frame_exact": bool(exact),
            "max_abs_error": int(error),
            "success": bool(exact),
        }

    def descend(block_index, previous, records):
        if block_index == len(private.blocks):
            fc_expected = canonical_column_matrix(private.fc["W"], previous, 1)
            fc_w_error = integer_error(recovered.fc["W"], fc_expected)
            fc_b_error = integer_error(recovered.fc["b"], private.fc["b"])
            final = records + [{
                "name": "fc",
                "kind": "labelled_fc",
                "weight_max_abs_error": fc_w_error,
                "bias_max_abs_error": fc_b_error,
                "success": bool(fc_w_error == 0 and fc_b_error == 0),
            }]
            if eta_exact and all(item["success"] for item in final):
                state["accepted_records"] = final
                return True
            consider(final, "classifier mismatch")
            return False

        truth = private.blocks[block_index]
        clone = recovered.blocks[block_index]
        name = str(truth["name"])
        w1_expected = canonical_column_matrix(truth["W1"], previous, 9)
        p1_choices = candidates(
            clone["W1"], clone["b1"], w1_expected, truth["b1"],
            name + ".conv1")
        if p1_choices is None:
            consider(records, state["unresolved_reason"])
            return False
        if not p1_choices:
            consider(records, "recovered row equals no true row", {
                "rows_matched": 0,
                "row_count": int(clone["W1"].shape[0]),
            })
            return False
        for p1 in p1_choices:
            if not consume_assignment(name + ".conv1"):
                consider(records, state["unresolved_reason"])
                return False
            conv1_record = record_conv1(clone, truth, w1_expected, p1)
            branch = records + [conv1_record]
            if not conv1_record["success"]:
                consider(branch, "conv1 frame mismatch")
                continue
            shortcut_expected = canonical_column_matrix(
                truth["S"], previous, 1)
            w2_expected = canonical_column_matrix(truth["W2"], p1, 9)
            combined_expected = np.concatenate(
                [shortcut_expected, w2_expected], axis=1)
            combined_recovered = np.concatenate(
                [clone["S"], clone["W2"]], axis=1)
            expected_bias = np.asarray(
                truth["b2"] + truth["bs"], dtype=np.int64)
            recovered_bias = np.asarray(
                clone["b2"] + clone["bs"], dtype=np.int64)
            p2_choices = candidates(
                combined_recovered, recovered_bias,
                combined_expected, expected_bias, name + ".conv2+shortcut")
            if p2_choices is None:
                consider(branch, state["unresolved_reason"])
                return False
            if not p2_choices:
                branch.extend([
                    failure_record(
                        name + ".shortcut", "shortcut",
                        "shared residual output frame has no exact row assignment"),
                    failure_record(
                        name + ".conv2", "conv2",
                        "shared residual output frame has no exact row assignment",
                        combined_rows_matched=0,
                        combined_row_count=int(combined_recovered.shape[0])),
                ])
                consider(branch, "shared residual output frame mismatch")
                continue
            for p2 in p2_choices:
                if not consume_assignment(name + ".conv2+shortcut"):
                    consider(branch, state["unresolved_reason"])
                    return False
                shortcut_error = integer_error(
                    clone["S"], shortcut_expected[p2])
                conv2_error = integer_error(clone["W2"], w2_expected[p2])
                bias_error = integer_error(recovered_bias, expected_bias[p2])
                branch2 = branch + [{
                    "name": name + ".shortcut",
                    "kind": "shortcut",
                    "max_abs_error": shortcut_error,
                    "success": bool(shortcut_error == 0),
                }, {
                    "name": name + ".conv2",
                    "kind": "conv2",
                    "combined_rows_matched": int(combined_recovered.shape[0]),
                    "combined_row_count": int(combined_recovered.shape[0]),
                    "combined_frame_exact": bool(
                        shortcut_error == 0 and conv2_error == 0
                        and bias_error == 0),
                    "combined_max_abs_error": max(
                        value for value in (
                            shortcut_error, conv2_error, bias_error)
                        if value is not None),
                    "weight_max_abs_error": conv2_error,
                    "combined_bias_max_abs_error": bias_error,
                    "bias_scope": "b2+bs is observable; the separate split is not",
                    "success": bool(
                        shortcut_error == 0 and conv2_error == 0
                        and bias_error == 0),
                }]
                if (branch2[-2]["success"] and branch2[-1]["success"]
                        and descend(block_index + 1, p2, branch2)):
                    return True
        return False

    stem_choices = candidates(
        recovered.stem["W"], recovered.stem["b"],
        private.stem["W"], private.stem["b"], "conv1")
    if stem_choices is None:
        consider([], state["unresolved_reason"])
        stem_choices = []
    state["stem_available"] = len(stem_choices)
    for stem_permutation in stem_choices:
        if not consume_assignment("conv1"):
            consider([], state["unresolved_reason"])
            break
        state["stem_tested"] += 1
        exact, error = frame_check(
            recovered.stem["W"], recovered.stem["b"],
            private.stem["W"], private.stem["b"], stem_permutation)
        records = [{
            "name": "conv1",
            "kind": "stem",
            "rows_matched": int(recovered.stem["W"].shape[0]),
            "row_count": int(recovered.stem["W"].shape[0]),
            "frame_exact": bool(exact),
            "max_abs_error": int(error),
            "success": bool(exact),
        }]
        if exact and descend(0, stem_permutation, records):
            state["accepted_stem"] = stem_permutation.astype(
                np.int64).tolist()
            break
        consider(records, "stem frame mismatch")
    if not stem_choices and state["best_records"] is None:
        consider([], "stem rows do not match exactly")
    records = state["accepted_records"] or state["best_records"]
    success = bool(
        eta_exact and state["accepted_records"] is not None
        and not state["bound_exceeded"])
    return {
        "success": success,
        "eta_metadata_exact": eta_exact,
        "parameter_records_checked": len(records),
        "parameter_records_successful": int(sum(
            bool(item.get("success")) for item in records)),
        "tensor_identical_stem_permutations_available": state["stem_available"],
        "tensor_identical_stem_permutations_tested": state["stem_tested"],
        "accepted_stem_permutation": state["accepted_stem"] if success else None,
        "enumeration_bound": enumeration_bound,
        "enumeration_assignments_tested": state["assignments_tested"],
        "enumeration_bound_exceeded": state["bound_exceeded"],
        "unresolved_layer": state["unresolved_layer"],
        "unresolved_reason": state["unresolved_reason"],
        "equivalence_scope": (
            "all observable affine round maps in one coherent channel gauge; "
            "tensor-identical row classes at every layer are enumerated exactly; "
            "next-convolution, shortcut, residual, and classifier columns are "
            "compared individually under the same frame; residual bias is b2+bs"),
        "records": records,
    }


def evaluator_worker(config):
    started = time.time()
    stage_handle = open_stage_diagnostics(config["stage_log"])
    stage_progress(stage_handle, "completion-evaluator-start", started)
    report = {
        **config["run_binding"],
        "schema": "p050-class-aware-independent-evaluator-v2",
        "status": "initialising",
        "pid": os.getpid(),
        "start_method": "spawn",
    }
    try:
        from lib import cifar10
        from lib.fmap import (accumulator_range_report, forward_fmap_batched,
                              forward_fmap_parallel, quantise_resnet_fmap)
        from lib.models import env_info
        from lib.resnet20 import load_resnet_cifar

        data = cifar10.load(
            config["cifar"], expected_sha256=config["dataset_sha256"],
            dataset_id=config["dataset_id"])
        images, labels = data["test_batch"]
        if config.get("integer_model_arrays"):
            private = load_network(
                config["integer_model_arrays"], config["integer_model_meta"])
            checkpoint_info = {
                "architecture": str(config["model_arch"]),
                "checkpoint_format": "exported-integer-simulator",
                "checkpoint_sha256": config["checkpoint_sha256"],
            }
            range_report = accumulator_range_report(private)
            qinfo = {
                "accumulator_bits_calibration": range_report[
                    "minimum_signed_bits"],
                "accumulator_absmax_calibration": range_report["global_absmax"],
            }
        else:
            model, checkpoint_info = load_resnet_cifar(
                config["checkpoint"], config["model_arch"],
                config["checkpoint_sha256"], config["num_classes"])
            default_mean, default_std = cifar10.normalisation(
                config["dataset_id"])
            mean = checkpoint_info.get("normalise_mean") or default_mean
            std = checkpoint_info.get("normalise_std") or default_std
            private, qinfo = quantise_resnet_fmap(
                model, config["w_bits"], config["w_bits"], images[:64],
                normalise=(mean, std))
        private.model_name = str(config["model_arch"])
        recovered = load_network(
            config["completed_arrays"], config["completed_meta"])
        certificate = strict_structural_certificate(private, recovered)
        evaluated = images[:config["n_test"]]
        truth = forward_fmap_parallel(private, evaluated, workers=4)
        candidate = forward_fmap_parallel(recovered, evaluated, workers=4)
        crosscheck_n = min(4, int(config["n_test"]))
        batched_truth = forward_fmap_batched(
            private, evaluated[:crosscheck_n])
        batched_candidate = forward_fmap_batched(
            recovered, evaluated[:crosscheck_n])
        parallel_batched_exact = bool(
            np.array_equal(truth[:crosscheck_n], batched_truth)
            and np.array_equal(candidate[:crosscheck_n], batched_candidate))
        equal = np.all(truth == candidate, axis=1)
        calibration_count = min(64, int(config["n_test"]))
        post_truth = truth[calibration_count:]
        post_candidate = candidate[calibration_count:]
        post_labels = labels[calibration_count:config["n_test"]]
        post_equal = np.all(post_truth == post_candidate, axis=1)
        report.update({
            "status": "complete",
            "environment": env_info(),
            "checkpoint_loader": checkpoint_info,
            "n_images": int(config["n_test"]),
            "identical_logit_vectors": int(np.sum(equal)),
            "identical_logit_fraction": float(np.mean(equal)),
            "identical_argmax_fraction": float(np.mean(
                truth.argmax(1) == candidate.argmax(1))),
            "max_abs_logit_difference": int(np.abs(truth - candidate).max()),
            "accuracy_private": 100.0 * float(np.mean(
                truth.argmax(1) == labels[:config["n_test"]])),
            "accuracy_recovered": 100.0 * float(np.mean(
                candidate.argmax(1) == labels[:config["n_test"]])),
            "forward_implementation": "exact-integer threaded reference v1",
            "forward_workers": 4,
            "batched_crosscheck_images": int(crosscheck_n),
            "parallel_batched_exact": parallel_batched_exact,
            "accuracy_scope": (
                "descriptive score on all n_images; the first 64 images were "
                "also used only to calibrate the public integer range"),
            "calibration_images": int(calibration_count),
            "accuracy_images_overlapping_calibration": int(calibration_count),
            "post_calibration_images": int(post_truth.shape[0]),
            "post_calibration_identical_logit_vectors": int(
                np.sum(post_equal)),
            "post_calibration_identical_logit_fraction": float(
                np.mean(post_equal)) if post_equal.size else None,
            "post_calibration_accuracy_private": (
                100.0 * float(np.mean(
                    post_truth.argmax(1) == post_labels))
                if post_truth.shape[0] else None),
            "post_calibration_accuracy_recovered": (
                100.0 * float(np.mean(
                    post_candidate.argmax(1) == post_labels))
                if post_candidate.shape[0] else None),
            "private_model_sha256": model_digest(private),
            "completed_model_sha256": model_digest(recovered),
            "completed_arrays_sha256": sha256_file(config["completed_arrays"]),
            "completed_meta_sha256": sha256_file(config["completed_meta"]),
            "quantisation": {
                "accumulator_bits_calibration": int(
                    qinfo["accumulator_bits_calibration"]),
                "accumulator_absmax_calibration": int(
                    qinfo["accumulator_absmax_calibration"]),
            },
            "structural_certificate": certificate,
        })
        report["success"] = bool(
            certificate["success"]
            and report["identical_logit_vectors"] == config["n_test"]
            and report["post_calibration_identical_logit_vectors"]
                == report["post_calibration_images"]
            and report["max_abs_logit_difference"] == 0
            and report["parallel_batched_exact"])
    except Exception as exc:
        report.update({
            "status": "error", "success": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
    finally:
        report["wall_time_sec"] = round(time.time() - started, 3)
        with open(config["evaluator_report"], "w", encoding="utf-8") as handle:
            json.dump(jsonable(report), handle, indent=2, sort_keys=True)
            handle.write("\n")
        stage_progress(stage_handle, "completion-evaluator-stop", started,
                       status=report.get("status"))
        close_stage_diagnostics(stage_handle)
    raise SystemExit(0 if report.get("success") else 1)


def main():
    started = time.time()
    os.makedirs(OUT_DIR, exist_ok=False)
    legacy_seed = os.environ.get("TDSC_CLASS_SEED")
    attack_seed = int(os.environ.get(
        "TDSC_CLASS_ATTACK_SEED", legacy_seed or "20260923"))
    oracle_seed = int(os.environ.get(
        "TDSC_CLASS_ORACLE_SEED", legacy_seed or "20260925"))
    run_binding = run_binding_from_environment()
    dataset_id = os.environ.get("TDSC_DATASET_ID", "").lower()
    if dataset_id not in ("cifar10", "cifar100"):
        raise ValueError("TDSC_DATASET_ID must be cifar10 or cifar100")
    num_classes = int(os.environ.get("TDSC_NUM_CLASSES", "0"))
    expected_classes = 10 if dataset_id == "cifar10" else 100
    if num_classes != expected_classes:
        raise ValueError(
            "%s requires %d classes, got %d" %
            (dataset_id, expected_classes, num_classes))
    checkpoint = os.path.abspath(os.environ["TDSC_MODEL_CHECKPOINT"])
    checkpoint_sha256 = os.environ["TDSC_MODEL_CHECKPOINT_SHA256"].lower()
    if checkpoint_sha256 != run_binding["checkpoint_sha256"]:
        raise ValueError("checkpoint digest differs from run binding")
    cifar = os.path.abspath(os.environ["TDSC_DATASET_ARCHIVE"])
    dataset_sha256 = os.environ["TDSC_DATASET_SHA256"].lower()
    expected_dead_channels = json.loads(os.environ.get(
        "TDSC_EXPECTED_DEAD_CHANNELS_JSON", "[]"))
    if not isinstance(expected_dead_channels, list):
        raise ValueError("TDSC_EXPECTED_DEAD_CHANNELS_JSON must encode a list")
    expected_omission_ledger = json.loads(os.environ.get(
        "TDSC_EXPECTED_OMISSION_LEDGER_JSON", "[]"))
    if not isinstance(expected_omission_ledger, list):
        raise ValueError("TDSC_EXPECTED_OMISSION_LEDGER_JSON must encode a list")
    paths = {
        "oracle_report": os.path.join(OUT_DIR, "oracle.json"),
        "attacker_report": os.path.join(OUT_DIR, "attacker.json"),
        "evaluator_report": os.path.join(OUT_DIR, "evaluator.json"),
        "source_arrays": os.path.join(SOURCE_DIR, "recovered.npz"),
        "source_meta": os.path.join(SOURCE_DIR, "recovered.json"),
        "completed_arrays": os.path.join(OUT_DIR, "completed.npz"),
        "completed_meta": os.path.join(OUT_DIR, "completed.json"),
        "arithmetic_trace": os.path.join(OUT_DIR, "arithmetic.ndjson.gz"),
        "oracle_stage_log": os.path.join(OUT_DIR, "oracle-stage.log"),
        "attacker_stage_log": os.path.join(OUT_DIR, "attacker-stage.log"),
        "evaluator_stage_log": os.path.join(OUT_DIR, "evaluator-stage.log"),
        "result": os.path.join(OUT_DIR, "result.json"),
    }
    integer_arrays = (os.path.join(INTEGER_MODEL_DIR, "integer_model.npz")
                      if INTEGER_MODEL_DIR else "")
    integer_meta = (os.path.join(INTEGER_MODEL_DIR, "integer_model.json")
                    if INTEGER_MODEL_DIR else "")
    if INTEGER_MODEL_DIR and not (
            os.path.isfile(integer_arrays) and os.path.isfile(integer_meta)):
        raise ValueError("integer model export is incomplete: %s" % INTEGER_MODEL_DIR)
    integer_digests = None
    if INTEGER_MODEL_DIR:
        arrays_digest = verify_file_sha256(
            integer_arrays, os.environ.get(
                "TDSC_INTEGER_MODEL_ARRAYS_SHA256", ""),
            "integer_model.npz")
        meta_digest = verify_file_sha256(
            integer_meta, os.environ.get(
                "TDSC_INTEGER_MODEL_META_SHA256", ""),
            "integer_model.json")
        integer_digests = {
            "arrays_sha256": arrays_digest,
            "meta_sha256": meta_digest,
        }
    oracle_config = {
        "run_binding": run_binding,
        "checkpoint": checkpoint,
        "model_arch": MODEL_ARCH,
        "num_classes": num_classes,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "integer_model_arrays": integer_arrays,
        "integer_model_meta": integer_meta,
        "checkpoint_sha256": checkpoint_sha256,
        "cifar": cifar,
        "oracle_seed": oracle_seed,
        "w_bits": W_BITS,
        "probe_range_bits": REPLY_BITS,
        "trace_arithmetic": TRACE_ARITHMETIC,
        "stage_log": paths["oracle_stage_log"],
        "oracle_report": paths["oracle_report"],
        "arithmetic_trace": paths["arithmetic_trace"],
    }
    attacker_config = {
        "run_binding": run_binding,
        "attack_seed": attack_seed,
        "forbidden_roots": forbidden_attacker_roots(
            DATA, checkpoint, cifar, INTEGER_MODEL_DIR, paths),
        "expected_dead_channels": expected_dead_channels,
        "expected_omission_ledger": expected_omission_ledger,
        "force_contaminated_plan": FORCE_CONTAMINATED_PLAN,
        "search_limit": SEARCH_LIMIT,
        "min_cover": MIN_MARKER_COVER,
        "shortcut_carrier_repeats": SHORTCUT_CARRIER_REPEATS,
        "control_values": CONTROL_VALUES,
        "stage_log": paths["attacker_stage_log"],
        "attacker_report": paths["attacker_report"],
        "source_arrays": paths["source_arrays"],
        "source_meta": paths["source_meta"],
        "completed_arrays": paths["completed_arrays"],
        "completed_meta": paths["completed_meta"],
    }
    evaluator_config = {
        "run_binding": run_binding,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "model_arch": MODEL_ARCH,
        "num_classes": num_classes,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "integer_model_arrays": integer_arrays,
        "integer_model_meta": integer_meta,
        "cifar": cifar,
        "w_bits": W_BITS,
        "n_test": N_TEST,
        "stage_log": paths["evaluator_stage_log"],
        "completed_arrays": paths["completed_arrays"],
        "completed_meta": paths["completed_meta"],
        "evaluator_report": paths["evaluator_report"],
    }

    ctx = mp.get_context("spawn")
    rpc_attacker, rpc_oracle = ctx.Pipe(duplex=True)
    ready_parent, ready_oracle = ctx.Pipe(duplex=True)
    oracle = ctx.Process(
        name="p050-class-oracle", target=oracle_worker,
        args=(rpc_oracle, ready_oracle, oracle_config))
    oracle.start()
    rpc_oracle.close()
    ready_oracle.close()
    if not ready_parent.poll(600):
        terminate_child(oracle)
        raise RuntimeError("oracle did not publish a public manifest")
    ready = json.loads(ready_parent.recv_bytes().decode("utf-8"))
    ready_parent.close()
    if ready.get("status") != "ready":
        raise RuntimeError("oracle setup failed: %s" % ready.get("error"))
    attacker_config["public_manifest_sha256"] = ready[
        "public_manifest_sha256"]

    attacker = ctx.Process(
        name="p050-class-attacker", target=attacker_worker,
        args=(rpc_attacker, ready["manifest"], attacker_config))
    saved_private_environment = remove_private_environment_for_spawn()
    try:
        attacker.start()
    finally:
        restore_private_environment(saved_private_environment)
    rpc_attacker.close()
    wait_for_child(
        attacker, ATTACKER_TIMEOUT, "attacker", companions=(oracle,))
    wait_for_child(
        oracle, 180, "oracle", companions=(attacker,))

    attacker_report = read_json(paths["attacker_report"])
    oracle_report = read_json(paths["oracle_report"])
    evaluator_exitcode = None
    if SKIP_EVALUATOR:
        evaluator_report = {
            **run_binding,
            "schema": "p050-class-aware-independent-evaluator-v2",
            "status": "skipped",
            "success": None,
            "reason": "TDSC_CLASS_SKIP_EVAL=1",
        }
        with open(paths["evaluator_report"], "w", encoding="utf-8") as handle:
            json.dump(evaluator_report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    elif attacker.exitcode == 0 and os.path.isfile(paths["completed_meta"]):
        evaluator = ctx.Process(
            name="p050-class-evaluator", target=evaluator_worker,
            args=(evaluator_config,))
        evaluator.start()
        wait_for_child(
            evaluator, EVALUATOR_TIMEOUT, "evaluator",
            companions=(attacker, oracle))
        evaluator_exitcode = evaluator.exitcode
        evaluator_report = read_json(paths["evaluator_report"])
    else:
        evaluator_report = {
            **run_binding,
            "schema": "p050-class-aware-independent-evaluator-v2",
            "status": "not-run",
            "success": False,
            "reason": "attacker did not produce a completed artifact",
        }
        with open(paths["evaluator_report"], "w", encoding="utf-8") as handle:
            json.dump(evaluator_report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    overflow16 = (oracle_report.get("arithmetic", {})
                  .get("candidate_signed_widths", {})
                  .get("16", {})
                  .get("overflow_evaluations"))
    signed_width_ok = bool(REPLY_BITS != 16 or overflow16 == 0)
    success = bool(
        attacker.exitcode == 0 and oracle.exitcode == 0
        and attacker_report.get("success")
        and signed_width_ok
        and (SKIP_EVALUATOR or (
            evaluator_exitcode == 0 and evaluator_report.get("success")))
        and oracle_report.get("status") == "closed"
        and oracle_report.get("oracle_counters", {}).get(
            "inadmissible_entries") == 0
        and oracle_report.get("oracle_counters", {}).get(
            "rounding_failures") == 0)
    if not SKIP_EVALUATOR:
        success = bool(
            success
            and attacker_report.get("completed_model_sha256")
                == evaluator_report.get("completed_model_sha256")
            and oracle_report.get("private_model_sha256")
                == evaluator_report.get("private_model_sha256"))
    result = {
        **run_binding,
        "schema": "p050-class-aware-completion-v3",
        "run_name": RUN_NAME,
        "status": "complete",
        "success": success,
        "source_sha256": sha256_file(os.path.abspath(__file__)),
        "source_run": SOURCE_RUN,
        "resolved_working_directory": os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))),
        "command": (
            "TDSC_CLASS_RUN=%s TDSC_CLASS_SOURCE=%s "
            "TDSC_CLASS_ATTACK_SEED=%d TDSC_CLASS_ORACLE_SEED=%d "
            "TDSC_CLASS_WBITS=%d TDSC_CLASS_NTEST=%d TDSC_CLASS_SEARCH=%d "
            "TDSC_CLASS_COVER=%d TDSC_CLASS_SREPEATS=%d "
            "TDSC_CLASS_VALUES=%s TDSC_CLASS_REPLY_BITS=%d "
            "TDSC_TIED_CARRIERS=%d TDSC_TIED_ATTEMPTS=%d "
            "TDSC_TIED_RETAINED_MAX=%d TDSC_TIED_PRIMARY_MAX=%d "
            "TDSC_FORCE_CONTAMINATED_PLAN=%d "
            "TDSC_CLASS_TRACE=%d TDSC_CLASS_SKIP_EVAL=%d "
            "TDSC_CLASS_ATTACK_TIMEOUT=%g TDSC_CLASS_EVAL_TIMEOUT=%g "
            "PYTHONPATH=scripts:. python3 scripts/run_completion.py" % (
                RUN_NAME, SOURCE_RUN, attack_seed, oracle_seed,
                W_BITS, N_TEST, SEARCH_LIMIT,
                MIN_MARKER_COVER, SHORTCUT_CARRIER_REPEATS,
                ",".join(str(value) for value in CONTROL_VALUES),
                REPLY_BITS, TIED_CARRIER_COUNT, TIED_ATTEMPT_BOUND,
                TIED_RETAINED_MAX, TIED_PRIMARY_MAX,
                int(FORCE_CONTAMINATED_PLAN),
                int(TRACE_ARITHMETIC), int(SKIP_EVALUATOR),
                ATTACKER_TIMEOUT, EVALUATOR_TIMEOUT)),
        "attack_seed": attack_seed,
        "oracle_seed": oracle_seed,
        "seed_disclosed_to_attacker": False,
        "truth_comparison_stage": "independent evaluator after attacker exit",
        "checkpoint_name": os.path.basename(checkpoint),
        "checkpoint_path": checkpoint,
        "dataset_archive": cifar,
        "dataset_sha256": dataset_sha256,
        "num_classes": num_classes,
        "model_arch": MODEL_ARCH,
        "integer_model_dir": INTEGER_MODEL_DIR or None,
        "integer_model_digests": integer_digests,
        "expected_dead_channels": expected_dead_channels,
        "expected_omission_ledger": expected_omission_ledger,
        "w_bits": W_BITS,
        "reply_bits": REPLY_BITS,
        "n_test": N_TEST,
        "control_values": list(CONTROL_VALUES),
        "tied_carrier_count": TIED_CARRIER_COUNT,
        "tied_attempt_bound": TIED_ATTEMPT_BOUND,
        "tied_retained_max": TIED_RETAINED_MAX,
        "tied_primary_max": TIED_PRIMARY_MAX,
        "tied_aggregate_carriers": TIED_AGGREGATE_CARRIERS,
        "force_contaminated_plan": FORCE_CONTAMINATED_PLAN,
        "search_limit": SEARCH_LIMIT,
        "minimum_marker_cover": MIN_MARKER_COVER,
        "shortcut_carrier_repeats": SHORTCUT_CARRIER_REPEATS,
        "trace_arithmetic": TRACE_ARITHMETIC,
        "signed16_overflow_evaluations": overflow16,
        "signed_width_acceptance": signed_width_ok,
        "skip_evaluator": SKIP_EVALUATOR,
        "attacker_timeout_sec": ATTACKER_TIMEOUT,
        "evaluator_timeout_sec": EVALUATOR_TIMEOUT,
        "process_exit_codes": {
            "attacker": attacker.exitcode,
            "oracle": oracle.exitcode,
            "evaluator": evaluator_exitcode,
        },
        "attacker": attacker_report,
        "oracle": oracle_report,
        "evaluator": evaluator_report,
        "wall_time_sec": round(time.time() - started, 3),
    }
    with open(paths["result"], "w", encoding="utf-8") as handle:
        json.dump(jsonable(result), handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "output": paths["result"],
        "success": success,
        "dead_channels": attacker_report.get(
            "dead_channels_discovered_from_clone"),
        "anchors_selected": attacker_report.get("anchors_selected"),
        "w1_changed": attacker_report.get(
            "recovery", {}).get("w1_changed_coefficients"),
        "shortcut_changed": attacker_report.get(
            "recovery", {}).get("shortcut_changed_coefficients"),
        "strict_records": evaluator_report.get(
            "structural_certificate", {}).get("parameter_records_successful"),
        "identical_logits": evaluator_report.get("identical_logit_vectors"),
    }, sort_keys=True), flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
