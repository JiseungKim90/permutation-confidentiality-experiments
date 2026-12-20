#!/usr/bin/env python3
"""Regression tests for the exact fake-quantized training forward."""
import numpy as np
import torch
import torch.nn.functional as F

import _bootstrap  # noqa: F401
from lib.fmap import (forward_fmap_batched, project_accumulator_rows,
                      quantise_resnet_fmap)
from lib.models import build_cifar_resnet
from lib.qat import (certified_probe_max, certified_probe_max_for_matrix,
                     clip_with_bounded_gradient, fake_quantized_forward,
                     make_quantization_state)


def test_export_matches_simulator():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    model = build_cifar_resnet("resnet20")
    model.eval()
    images = rng.random((6, 3, 32, 32), dtype=np.float64)
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]
    unprojected, quantisation = quantise_resnet_fmap(
        model, 4, 4, images[:4], normalise=(mean, std))
    exported, guarantee = project_accumulator_rows(unprojected, 16)
    state = make_quantization_state(
        4, 4, 16, quantisation, mean, std)
    with torch.no_grad():
        fake = fake_quantized_forward(
            model, torch.from_numpy(images), state, exact=True,
            return_integer=True).cpu().numpy().astype(np.int64)
    simulator = forward_fmap_batched(exported, images, batch=3)
    assert np.array_equal(fake, simulator), int(np.abs(fake - simulator).max())
    assert guarantee["minimum_signed_bits"] <= 16
    assert guarantee["overflow_count"] == 0


def test_clipping_gradient():
    value = torch.tensor([-1.0, 0.5, 2.0], requires_grad=True)
    clip_with_bounded_gradient(value, 0.0, 1.0).sum().backward()
    assert torch.equal(value.grad, torch.tensor([0.0, 1.0, 0.0]))


def test_straight_through_gradient():
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    model = build_cifar_resnet("resnet20")
    model.eval()
    images = rng.random((4, 3, 32, 32), dtype=np.float64)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]
    _net, quantisation = quantise_resnet_fmap(
        model, 4, 4, images, normalise=(mean, std))
    state = make_quantization_state(
        4, 4, 16, quantisation, mean, std)
    logits = fake_quantized_forward(
        model, torch.from_numpy(images), state, exact=False,
        return_integer=False)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    gradient_sum = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.parameters()
        if parameter.grad is not None)
    assert np.isfinite(float(loss.detach()))
    assert gradient_sum > 0.0


def test_reply_range_bound():
    bits, dimension, coefficient_absmax, background_absmax = 12, 3, 7, 100
    query_max = certified_probe_max(
        bits, dimension, coefficient_absmax, background_absmax)
    limit = (1 << (bits - 1)) - 1
    assert background_absmax + dimension * coefficient_absmax * query_max <= limit
    assert background_absmax + dimension * coefficient_absmax * (query_max + 1) > limit
    weights = np.array([
        [7, 7, 7],
        [-7, -7, -7],
        [7, -7, 7],
    ], dtype=np.int64)
    biases = np.array([100, -100, 0], dtype=np.int64)
    corners = np.array([
        [0, 0, 0],
        [query_max, 0, query_max],
        [query_max, query_max, query_max],
    ], dtype=np.int64)
    replies = corners @ weights.T + biases
    assert int(np.abs(replies).max()) <= limit
    exact_query_max = certified_probe_max_for_matrix(
        bits, weights, biases)
    assert exact_query_max >= query_max
    exact_corners = np.array([
        [0, 0, 0],
        [exact_query_max, 0, exact_query_max],
        [exact_query_max, exact_query_max, exact_query_max],
    ], dtype=np.int64)
    exact_replies = exact_corners @ weights.T + biases
    assert int(np.abs(exact_replies).max()) <= limit


def main():
    test_export_matches_simulator()
    test_clipping_gradient()
    test_straight_through_gradient()
    test_reply_range_bound()
    print("fake-quantized export and reply-range tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
