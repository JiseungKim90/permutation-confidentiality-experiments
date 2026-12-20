#!/usr/bin/env python3
"""Exact tests for the predeclared E1 conditional probe range."""
import numpy as np

import _bootstrap  # noqa: F401
from lib.fmap_partial import declared_lta_probe_range


def check_width(bits, expected):
    activation_max = 15
    dimension = 3
    weight_bits = 4
    background_absmax = 42
    result = declared_lta_probe_range(
        activation_max, 3, bits, dimension, weight_bits,
        background_absmax, coefficient_bound_available=True)
    assert result["query_max"] == expected
    assert result["classification"] == "extractor-change"
    limit = (1 << (bits - 1)) - 1
    qmax = (1 << (weight_bits - 1)) - 1
    assert background_absmax + dimension * qmax * expected <= limit
    assert background_absmax + dimension * qmax * (expected + 1) > limit

    rows = np.array([
        [qmax, qmax, qmax],
        [-qmax, -qmax, -qmax],
        [qmax, -qmax, qmax],
    ], dtype=np.int64)
    biases = np.array([background_absmax, -background_absmax, 0], dtype=np.int64)
    corners = np.array([
        [0, 0, 0],
        [expected, 0, expected],
        [expected, expected, expected],
    ], dtype=np.int64)
    replies = corners @ rows.T + biases
    assert int(np.abs(replies).max()) <= limit


def main():
    check_width(16, 1558)
    check_width(12, 95)
    unchanged = declared_lta_probe_range(
        15, 3, 16, 3, 4, 42, coefficient_bound_available=False)
    assert unchanged["query_max"] == 15
    assert unchanged["classification"] == "tag-range"

    # Late conv2 line tracking varies at most 32 unknown channels per subset.
    # Contributions from prior subsets are exact certified background.
    subset = declared_lta_probe_range(15, 3, 16, 32, 4, 1234)
    assert subset["query_max"] == (32767 - 1234) // (32 * 7)
    assert 1234 + 32 * 7 * subset["query_max"] <= 32767
    assert 1234 + 32 * 7 * (subset["query_max"] + 1) > 32767
    print("conditional probe-range arithmetic: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
