#!/usr/bin/env python3
"""Exact regression for simulator accumulator row projection."""
import numpy as np

import _bootstrap  # noqa: F401
from lib.fmap import accumulator_range_report, project_accumulator_rows
from lib.resnet20 import IntResNet20


def main():
    stem = {
        "W": np.array([[500, -400], [-700, 300]], dtype=np.int64),
        "b": np.array([900, -800], dtype=np.int64),
        "eta": 1.0,
    }
    block = {
        "name": "layer1.0",
        "W1": np.array([[300, -200], [-100, 500]], dtype=np.int64),
        "b1": np.array([600, -700], dtype=np.int64),
        "eta1": 1.0,
        "W2": np.array([[200, -300], [450, -250]], dtype=np.int64),
        "b2": np.array([500, -400], dtype=np.int64),
        "S": np.array([[350, -150], [-300, 200]], dtype=np.int64),
        "bs": np.array([100, -200], dtype=np.int64),
        "eta": 1.0,
        "shortcut": "identity",
        "C_in": 2,
        "C_out": 2,
    }
    fc = {
        "W": np.array([[600, -500]], dtype=np.int64),
        "b": np.array([700], dtype=np.int64),
    }
    net = IntResNet20(stem, [block], fc, A=15)
    before = accumulator_range_report(net)
    projected, after = project_accumulator_rows(net, 12)
    assert before["minimum_signed_bits"] > 12
    assert after["minimum_signed_bits"] <= 12
    assert after["overflow_count"] == 0
    independent = accumulator_range_report(projected)
    assert independent["global_absmax"] <= (1 << 11) - 1
    assert any(item["coefficients_changed"]
               for item in after["projection_changes"])
    print("accumulator projection regression: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
