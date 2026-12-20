"""Verifier-owned omission ledger and deterministic completion closure.

The extraction report names omitted source channels.  This module rebuilds the
complete outgoing edge inventory from the public ResNet manifest represented by
an integer clone.  Completion reports may add evidence, but they cannot add or
remove expected edges.
"""

from collections import defaultdict
import hashlib

import numpy as np

from .fmap import block_stride, out_size


def normalise_source_layer(layer):
    layer = str(layer)
    suffix = ".conv2+shortcut"
    return layer[:-len(suffix)] + ".conv2" if layer.endswith(suffix) else layer


def source_pairs(discovered):
    pairs = set()
    for item in discovered:
        layer = normalise_source_layer(item["layer"])
        for channel in item.get("channels", ()):
            pair = (layer, int(channel))
            if pair in pairs:
                raise ValueError("duplicate omitted source pair %r" % (pair,))
            pairs.add(pair)
    return pairs


def _edge(source_layer, source_channel, consumer_layer, owner, parameter,
          block_index, output_rows, kernel, stride, source_shape, output_shape,
          shortcut_type, pooling, dependencies):
    width = int(kernel) * int(kernel)
    start = int(source_channel) * width
    stop = start + width
    edge_id = "%s:%d->%s:%s[%d:%d]" % (
        source_layer, int(source_channel), consumer_layer, parameter,
        start, stop)
    return {
        "edge_id": edge_id,
        "source_layer": str(source_layer),
        "source_channel": int(source_channel),
        "consumer_edge": str(consumer_layer),
        "owner": str(owner),
        "block_index": (None if block_index is None else int(block_index)),
        "parameter": str(parameter),
        "column_start": int(start),
        "column_stop": int(stop),
        "expected_coefficient_count": int(output_rows) * width,
        "kernel": int(kernel),
        "stride": int(stride),
        "padding": int(kernel) // 2 if int(kernel) > 1 else 0,
        "source_shape": [int(value) for value in source_shape],
        "output_shape": [int(value) for value in output_shape],
        "shortcut_type": (None if shortcut_type is None
                          else str(shortcut_type)),
        "pooling": (None if pooling is None else str(pooling)),
        "dependency_set": [[str(layer), int(channel)]
                           for layer, channel in sorted(dependencies)],
    }


def verifier_owned_edge_inventory(net, discovered, spatial_size=32):
    """Rebuild all outgoing edges for the omitted source pairs."""
    pending = source_pairs(discovered)
    known_layers = {"conv1"}
    known_layers.update(str(block["name"]) + suffix
                        for block in net.blocks
                        for suffix in (".conv1", ".conv2"))
    unknown = sorted(layer for layer, _channel in pending
                     if layer not in known_layers)
    if unknown:
        raise ValueError("unknown omitted source layer(s): %r" % unknown)

    height = int(spatial_size)
    block_heights = []
    for block in net.blocks:
        height = out_size(height, block_stride(block["name"]))
        block_heights.append(int(height))

    by_layer = defaultdict(list)
    for layer, channel in sorted(pending):
        by_layer[layer].append(int(channel))
    edges = []

    def deps_before(layer):
        if layer == "conv1":
            return set()
        if layer.endswith(".conv1"):
            block_index = next(index for index, block in enumerate(net.blocks)
                               if str(block["name"]) + ".conv1" == layer)
            predecessor = "conv1" if block_index == 0 else (
                str(net.blocks[block_index - 1]["name"]) + ".conv2")
            return {(predecessor, channel)
                    for channel in by_layer.get(predecessor, ())}
        block_name = layer[:-len(".conv2")]
        return {(block_name + ".conv1", channel)
                for channel in by_layer.get(block_name + ".conv1", ())}

    if "conv1" in by_layer:
        block = net.blocks[0]
        source_shape = (int(block["C_in"]), spatial_size, spatial_size)
        output_shape = (int(block["C_out"]), block_heights[0], block_heights[0])
        for channel in by_layer["conv1"]:
            edges.append(_edge(
                "conv1", channel, str(block["name"]) + ".conv1",
                "block", "W1", 0, block["C_out"], 3,
                block_stride(block["name"]), source_shape, output_shape,
                block.get("shortcut"), None, deps_before("conv1")))
            edges.append(_edge(
                "conv1", channel, str(block["name"]) + ".shortcut",
                "block", "S", 0, block["C_out"], 1,
                block_stride(block["name"]), source_shape, output_shape,
                block.get("shortcut"), None, deps_before("conv1")))

    for block_index, block in enumerate(net.blocks):
        name = str(block["name"])
        conv1_layer = name + ".conv1"
        block_layer = name + ".conv2"
        height_out = block_heights[block_index]
        if conv1_layer in by_layer:
            shape = (int(block["C_out"]), height_out, height_out)
            for channel in by_layer[conv1_layer]:
                edges.append(_edge(
                    conv1_layer, channel, name + ".conv2", "block", "W2",
                    block_index, block["C_out"], 3, 1, shape, shape,
                    block.get("shortcut"), None, deps_before(conv1_layer)))
        if block_layer not in by_layer:
            continue
        source_shape = (int(block["C_out"]), height_out, height_out)
        if block_index + 1 < len(net.blocks):
            consumer = net.blocks[block_index + 1]
            consumer_height = block_heights[block_index + 1]
            output_shape = (int(consumer["C_out"]), consumer_height,
                            consumer_height)
            stride = block_stride(consumer["name"])
            for channel in by_layer[block_layer]:
                edges.append(_edge(
                    block_layer, channel, str(consumer["name"]) + ".conv1",
                    "block", "W1", block_index + 1, consumer["C_out"], 3,
                    stride, source_shape, output_shape,
                    consumer.get("shortcut"), None,
                    deps_before(block_layer)))
                edges.append(_edge(
                    block_layer, channel, str(consumer["name"]) + ".shortcut",
                    "block", "S", block_index + 1, consumer["C_out"], 1,
                    stride, source_shape, output_shape,
                    consumer.get("shortcut"), None,
                    deps_before(block_layer)))
        else:
            output_shape = (int(net.fc["W"].shape[0]),)
            for channel in by_layer[block_layer]:
                edges.append(_edge(
                    block_layer, channel, "fc", "fc", "W", None,
                    net.fc["W"].shape[0], 1, 1, source_shape, output_shape,
                    None, "rint(mean)", deps_before(block_layer)))
    identifiers = [edge["edge_id"] for edge in edges]
    if len(identifiers) != len(set(identifiers)):
        raise AssertionError("verifier-owned edge inventory is not unique")
    return sorted(edges, key=lambda edge: edge["edge_id"])


def edge_key(edge):
    return (
        str(edge["source_layer"]), int(edge["source_channel"]),
        str(edge["consumer_edge"]), str(edge["parameter"]),
        int(edge["column_start"]), int(edge["column_stop"]),
        int(edge["expected_coefficient_count"]), int(edge["kernel"]),
        int(edge["stride"]), str(edge.get("pooling")),
    )


def reconcile_reported_inventory(expected, reported):
    expected_keys = [edge_key(edge) for edge in expected]
    reported_keys = [edge_key(edge) for edge in reported]
    expected_set = set(expected_keys)
    reported_set = set(reported_keys)
    duplicates = sorted(key for key in reported_set
                        if reported_keys.count(key) != 1)
    return {
        "success": bool(
            len(expected_keys) == len(expected_set)
            and not duplicates and expected_set == reported_set),
        "expected_edges": len(expected_keys),
        "reported_edges": len(reported_keys),
        "missing_edges": [list(key) for key in sorted(
            expected_set - reported_set)],
        "unexpected_edges": [list(key) for key in sorted(
            reported_set - expected_set)],
        "duplicate_edges": [list(key) for key in duplicates],
    }


def source_tensor(net, layer, channel):
    """Return the completed source affine row, bias, and activation metadata."""
    layer = normalise_source_layer(layer)
    channel = int(channel)
    if layer == "conv1":
        row = np.asarray(net.stem["W"], dtype=np.int64)[channel]
        bias = int(net.stem["b"][channel])
        eta = float(net.stem["eta"])
    elif layer.endswith(".conv1"):
        name = layer[:-len(".conv1")]
        block = next(block for block in net.blocks
                     if str(block["name"]) == name)
        row = np.asarray(block["W1"], dtype=np.int64)[channel]
        bias = int(block["b1"][channel])
        eta = float(block["eta1"])
    elif layer.endswith(".conv2"):
        name = layer[:-len(".conv2")]
        block = next(block for block in net.blocks
                     if str(block["name"]) == name)
        row = np.concatenate([
            np.asarray(block["W2"], dtype=np.int64)[channel],
            np.asarray(block["S"], dtype=np.int64)[channel],
        ])
        bias = int(block["b2"][channel] + block["bs"][channel])
        eta = float(block["eta"])
    else:
        raise ValueError("unknown source layer %s" % layer)
    constant = bool(not np.any(row))
    activation = (int(np.clip(np.rint(max(bias, 0) / eta), 0, net.A))
                  if constant else None)
    digest = hashlib.sha256(
        np.ascontiguousarray(row, dtype=np.int64).tobytes()
        + np.asarray([bias], dtype=np.int64).tobytes()).hexdigest()
    return {
        "layer": layer,
        "channel": channel,
        "row": row,
        "bias": bias,
        "eta": eta,
        "constant": constant,
        "constant_activation": activation,
        "tensor_digest": digest,
    }


def repartition_pending_sources(net, discovered):
    """Recompute equal-value and tensor-identity classes from the current clone."""
    rows = [source_tensor(net, layer, channel)
            for layer, channel in sorted(source_pairs(discovered))]
    by_value = defaultdict(list)
    for row in rows:
        value_key = (row["layer"], row["bias"] if row["constant"] else None,
                     row["constant_activation"])
        by_value[value_key].append(row)
    classes = []
    for value_key, members in sorted(
            by_value.items(), key=lambda item: (
                item[0][0], item[0][1] is None,
                0 if item[0][1] is None else item[0][1],
                item[0][2] is None,
                0 if item[0][2] is None else item[0][2])):
        identity = defaultdict(list)
        for member in members:
            identity[member["tensor_digest"]].append(member["channel"])
        classes.append({
            "source_layer": value_key[0],
            "affine_value": value_key[1],
            "activation_value": value_key[2],
            "members": sorted(member["channel"] for member in members),
            "tensor_identity_classes": [sorted(channels) for _digest, channels
                                        in sorted(identity.items())],
            "all_constant": bool(all(member["constant"] for member in members)),
        })
    return classes


def deterministic_closure(expected_edges, edge_reports, expected_sources):
    """Fail closed unless every verifier-owned edge has one deterministic report."""
    expected_by_id = {edge["edge_id"]: edge for edge in expected_edges}
    reports_by_id = defaultdict(list)
    for report in edge_reports:
        reports_by_id[str(report.get("edge_id"))].append(report)
    missing = sorted(set(expected_by_id) - set(reports_by_id))
    unexpected = sorted(set(reports_by_id) - set(expected_by_id))
    duplicate = sorted(edge_id for edge_id, reports in reports_by_id.items()
                       if len(reports) != 1)
    bad = []
    for edge_id, edge in expected_by_id.items():
        reports = reports_by_id.get(edge_id, ())
        if len(reports) != 1:
            continue
        report = reports[0]
        if (report.get("outcome") != "b-det"
                or report.get("replay_success") is not True
                or int(report.get("certified_coefficient_count", -1))
                != int(edge["expected_coefficient_count"])):
            bad.append(edge_id)
    completed_sources = {
        (str(report.get("source_layer")), int(report.get("source_channel")))
        for report in edge_reports if report.get("outcome") == "b-det"}
    expected_source_pairs = source_pairs(expected_sources)
    missing_sources = sorted(expected_source_pairs - completed_sources)
    success = not (missing or unexpected or duplicate or bad or missing_sources)
    return {
        "success": bool(success),
        "expected_edges": len(expected_by_id),
        "certified_edges": int(sum(
            len(reports) == 1 and reports[0].get("outcome") == "b-det"
            for reports in reports_by_id.values())),
        "missing_edges": missing,
        "unexpected_edges": unexpected,
        "duplicate_edges": duplicate,
        "uncertified_edges": sorted(bad),
        "missing_sources": [[layer, channel]
                            for layer, channel in missing_sources],
    }


def recorded_outcome_d(edge, reason, detail=None):
    return {
        "edge_id": str(edge["edge_id"]),
        "source_layer": str(edge["source_layer"]),
        "source_channel": int(edge["source_channel"]),
        "outcome": "d",
        "reason": str(reason),
        "detail": detail,
        "replay_success": False,
        "certified_coefficient_count": 0,
    }
