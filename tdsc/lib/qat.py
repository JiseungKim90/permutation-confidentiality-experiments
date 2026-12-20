"""Fake-quantized ResNet forward matching the P050 integer simulator.

The forward path uses the simulator's per-tensor weight scales, integer bias
conversion, requantization scales, residual accumulator, and rounded pooling.
Rounding and accumulator row normalization use straight-through gradients.
Clipping uses the ordinary clamp derivative, which is zero outside the represented
interval. Exact mode evaluates integer-valued operations in float64 so the
result can be compared directly with the NumPy integer simulator.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def round_ste(value):
    rounded = torch.round(value)
    return value + (rounded - value).detach()


def clip_with_bounded_gradient(value, lower, upper):
    """Clamp with derivative one inside the interval and zero outside."""
    return torch.clamp(value, lower, upper)


def certified_probe_max(accumulator_bits, dimension, coefficient_absmax,
                        background_absmax):
    """Largest nonnegative coordinate bound certified by a triangle bound.

    If every varied coefficient has absolute value at most ``coefficient_absmax``
    and the zero-input background has absolute value at most
    ``background_absmax``, then every query in ``[0, Q]^dimension`` has reply
    magnitude at most the positive signed limit for the returned ``Q``.
    """
    bits = int(accumulator_bits)
    dimension = int(dimension)
    coefficient_absmax = int(coefficient_absmax)
    background_absmax = int(background_absmax)
    if bits < 2:
        raise ValueError("accumulator_bits must be at least 2")
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if coefficient_absmax <= 0:
        raise ValueError("coefficient_absmax must be positive")
    if background_absmax < 0:
        raise ValueError("background_absmax must be nonnegative")
    limit = (1 << (bits - 1)) - 1
    if background_absmax > limit:
        return -1
    return (limit - background_absmax) // (
        dimension * coefficient_absmax)


def certified_probe_max_for_matrix(accumulator_bits, weight, bias):
    """Largest bound for nonnegative probes using exact public row masses.

    For every row ``i`` and query in ``[0,Q]^d``, the reply lies between
    ``bias[i] + Q * sum(min(weight[i], 0))`` and
    ``bias[i] + Q * sum(max(weight[i], 0))``. The returned ``Q`` is the largest
    common integer bound whose endpoints fit in signed ``accumulator_bits``.
    """
    weight = torch.as_tensor(weight, dtype=torch.int64)
    bias = torch.as_tensor(bias, dtype=torch.int64)
    if weight.ndim != 2 or bias.ndim != 1 or weight.shape[0] != bias.shape[0]:
        raise ValueError("weight and bias shapes are inconsistent")
    bits = int(accumulator_bits)
    if bits < 2:
        raise ValueError("accumulator_bits must be at least 2")
    limit = (1 << (bits - 1)) - 1
    if bool(torch.any(bias < -limit) or torch.any(bias > limit)):
        return -1
    positive = torch.clamp(weight, min=0).sum(dim=1)
    negative = -torch.clamp(weight, max=0).sum(dim=1)
    bounds = []
    for row in range(weight.shape[0]):
        if int(positive[row]) > 0:
            bounds.append((limit - int(bias[row])) // int(positive[row]))
        if int(negative[row]) > 0:
            bounds.append((limit + int(bias[row])) // int(negative[row]))
    return min(bounds) if bounds else limit


def _as_dtype(value, dtype):
    return value.to(dtype=dtype)


def _fold_conv(conv, bn, dtype):
    weight = _as_dtype(conv.weight, dtype)
    gamma = _as_dtype(bn.weight, dtype)
    beta = _as_dtype(bn.bias, dtype)
    mean = _as_dtype(bn.running_mean, dtype)
    variance = _as_dtype(bn.running_var, dtype)
    scale = gamma / torch.sqrt(variance + float(bn.eps))
    folded_weight = weight * scale.reshape(
        (-1,) + (1,) * (weight.ndim - 1))
    folded_bias = beta - scale * mean
    if conv.bias is not None:
        folded_bias = folded_bias + _as_dtype(conv.bias, dtype) * scale
    return folded_weight, folded_bias


def _fold_stem_normalisation(weight, bias, mean, std, dtype):
    mean_t = torch.as_tensor(mean, dtype=dtype, device=weight.device)
    std_t = torch.as_tensor(std, dtype=dtype, device=weight.device)
    normalised_weight = weight / std_t.reshape(1, -1, 1, 1)
    normalised_bias = bias - (
        weight * (mean_t / std_t).reshape(1, -1, 1, 1)
    ).sum(dim=(1, 2, 3))
    return normalised_weight, normalised_bias


def _fake_integer_weight(weight, scale, qmax):
    quantized = round_ste(weight / float(scale))
    return clip_with_bounded_gradient(quantized, -int(qmax), int(qmax))


def _fake_integer_bias(bias, scale):
    return round_ste(bias / float(scale))


def _project_rows_ste(matrices, biases, activation_max, signed_limit):
    """Apply the exporter's exact row projection with identity gradients."""
    shapes = [matrix.shape for matrix in matrices]
    stacked = torch.cat(
        [matrix.reshape(matrix.shape[0], -1) for matrix in matrices], dim=1)
    combined_bias = sum(biases)
    with torch.no_grad():
        target_bias = torch.clamp(
            combined_bias.detach(), -int(signed_limit), int(signed_limit))
        positive = torch.clamp(stacked.detach(), min=0).sum(dim=1)
        negative = -torch.clamp(stacked.detach(), max=0).sum(dim=1)
        one = torch.ones_like(positive)
        positive_scale = torch.where(
            positive > 0,
            torch.clamp(
                (float(signed_limit) - target_bias)
                / (float(activation_max) * positive),
                min=0.0,
            ),
            one,
        )
        negative_scale = torch.where(
            negative > 0,
            torch.clamp(
                (float(signed_limit) + target_bias)
                / (float(activation_max) * negative),
                min=0.0,
            ),
            one,
        )
        row_scale = torch.minimum(
            one, torch.minimum(positive_scale, negative_scale))
        projected_value = torch.trunc(stacked.detach() * row_scale[:, None])
    projected = stacked + (projected_value - stacked).detach()
    projected_bias = combined_bias + (
        target_bias - combined_bias).detach()
    outputs = []
    cursor = 0
    for shape in shapes:
        width = math.prod(shape[1:])
        outputs.append(projected[:, cursor:cursor + width].reshape(shape))
        cursor += width
    return outputs, projected_bias


def make_quantization_state(weight_bits, activation_bits, accumulator_bits,
                            quantisation, normalise_mean, normalise_std):
    return {
        "weight_bits": int(weight_bits),
        "activation_bits": int(activation_bits),
        "accumulator_bits": int(accumulator_bits),
        "activation_max": (1 << int(activation_bits)) - 1,
        "signed_limit": (1 << (int(accumulator_bits) - 1)) - 1,
        "weight_scales": {
            str(key): float(value)
            for key, value in quantisation["weight_scales"].items()
        },
        "requant_scales": {
            str(key): float(value)
            for key, value in quantisation["requant_scales"].items()
        },
        "normalise_mean": [float(value) for value in normalise_mean],
        "normalise_std": [float(value) for value in normalise_std],
    }


def fake_quantized_forward(model, raw_images, state, exact=False,
                           return_integer=False):
    """Evaluate the simulator map with straight-through gradients.

    ``raw_images`` are NCHW values in ``[0,1]``. When ``return_integer`` is true,
    the returned tensor is the exact integer-logit tensor in exact mode. Otherwise
    it is multiplied by the final public scale before use in cross-entropy loss.
    """
    dtype = torch.float64 if exact else torch.float32
    images = raw_images.to(dtype=dtype)
    A = int(state["activation_max"])
    qmax = (1 << (int(state["weight_bits"]) - 1)) - 1
    limit = int(state["signed_limit"])
    weight_scales = state["weight_scales"]
    requant_scales = state["requant_scales"]

    activation = clip_with_bounded_gradient(round_ste(images * float(A)), 0, A)
    activation_scale = 1.0 / float(A)

    stem_weight, stem_bias = _fold_conv(model.conv1, model.bn1, dtype)
    stem_weight, stem_bias = _fold_stem_normalisation(
        stem_weight, stem_bias, state["normalise_mean"],
        state["normalise_std"], dtype)
    stem_scale = weight_scales["conv1"]
    stem_integer = _fake_integer_weight(stem_weight, stem_scale, qmax)
    stem_bias_integer = _fake_integer_bias(
        stem_bias, stem_scale * activation_scale)
    (stem_integer,), stem_bias_integer = _project_rows_ste(
        [stem_integer], [stem_bias_integer], A, limit)
    accumulator = F.conv2d(
        activation, stem_integer, stem_bias_integer, stride=1, padding=1)
    stem_eta = requant_scales["conv1"]
    activation = clip_with_bounded_gradient(
        round_ste(F.relu(accumulator) / stem_eta), 0, A)
    activation_scale = stem_scale * activation_scale * stem_eta

    for stage_index in (1, 2, 3):
        stage = getattr(model, "layer%d" % stage_index)
        for block_index, block in enumerate(stage):
            name = "layer%d.%d" % (stage_index, block_index)
            stride = 2 if name in ("layer2.0", "layer3.0") else 1

            weight1, bias1 = _fold_conv(block.conv1, block.bn1, dtype)
            scale1 = weight_scales[name + ".conv1"]
            integer1 = _fake_integer_weight(weight1, scale1, qmax)
            bias1_integer = _fake_integer_bias(
                bias1, scale1 * activation_scale)
            (integer1,), bias1_integer = _project_rows_ste(
                [integer1], [bias1_integer], A, limit)
            accumulator1 = F.conv2d(
                activation, integer1, bias1_integer,
                stride=stride, padding=1)
            eta1 = requant_scales[name + ".conv1"]
            activation1 = clip_with_bounded_gradient(
                round_ste(F.relu(accumulator1) / eta1), 0, A)
            activation1_scale = scale1 * activation_scale * eta1

            weight2, bias2 = _fold_conv(block.conv2, block.bn2, dtype)
            scale2 = weight_scales[name + ".conv2"]
            integer2 = _fake_integer_weight(weight2, scale2, qmax)
            bias2_integer = _fake_integer_bias(
                bias2, scale2 * activation1_scale)
            residual_scale = scale2 * activation1_scale

            if len(block.shortcut):
                shortcut_weight, shortcut_bias = _fold_conv(
                    block.shortcut[0], block.shortcut[1], dtype)
            else:
                shortcut_weight = torch.eye(
                    weight2.shape[0], activation.shape[1],
                    dtype=dtype, device=activation.device,
                ).reshape(weight2.shape[0], activation.shape[1], 1, 1)
                shortcut_bias = torch.zeros(
                    weight2.shape[0], dtype=dtype, device=activation.device)
            shortcut_integer = round_ste(
                shortcut_weight * (activation_scale / residual_scale))
            shortcut_bias_integer = _fake_integer_bias(
                shortcut_bias, residual_scale)
            (integer2, shortcut_integer), residual_bias = _project_rows_ste(
                [integer2, shortcut_integer],
                [bias2_integer, shortcut_bias_integer], A, limit)
            accumulator = (
                F.conv2d(activation1, integer2, None, stride=1, padding=1)
                + F.conv2d(
                    activation, shortcut_integer, None,
                    stride=stride, padding=0)
                + residual_bias.reshape(1, -1, 1, 1)
            )
            eta = requant_scales[name + ".block"]
            activation = clip_with_bounded_gradient(
                round_ste(F.relu(accumulator) / eta), 0, A)
            activation_scale = residual_scale * eta

    pooled = round_ste(activation.mean(dim=(2, 3)))
    classifier_weight = _as_dtype(model.fc.weight, dtype)
    classifier_bias = _as_dtype(model.fc.bias, dtype)
    classifier_scale = weight_scales["fc"]
    classifier_integer = _fake_integer_weight(
        classifier_weight, classifier_scale, qmax)
    classifier_bias_integer = _fake_integer_bias(
        classifier_bias, classifier_scale * activation_scale)
    (classifier_integer,), classifier_bias_integer = _project_rows_ste(
        [classifier_integer], [classifier_bias_integer], A, limit)
    integer_logits = F.linear(
        pooled, classifier_integer, classifier_bias_integer)
    if return_integer:
        return integer_logits
    return integer_logits * float(classifier_scale * activation_scale)
