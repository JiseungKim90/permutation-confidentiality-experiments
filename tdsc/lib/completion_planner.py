"""Offline carrier planning, signed-width controls, and fresh verification."""

import hashlib

import numpy as np

from .completion_fixture import reply_counter


def choose_public_image(images, predict, source_values, spatial_area):
    """Select the exact least-contaminated image for constant source classes."""
    source_values = tuple(int(value) for value in source_values)
    if not source_values:
        raise ValueError("chosen-image planning requires a source value")
    if isinstance(spatial_area, dict):
        expected_counts = {
            int(value): int(count) for value, count in spatial_area.items()
        }
    else:
        expected_counts = {
            int(value): int(spatial_area) for value in source_values}
    rows = []
    for image_index, image in enumerate(images):
        image = np.asarray(image, dtype=np.int64)
        predicted = np.asarray(predict(image), dtype=np.int64)
        counts = {int(value): int(count) for value, count in zip(
            *np.unique(predicted.reshape(-1), return_counts=True))}
        contamination = {
            value: int(counts.get(value, 0) - expected_counts[value])
            for value in source_values}
        if any(value < 0 for value in contamination.values()):
            raise AssertionError("source-class accounting underflow")
        total = int(sum(contamination.values()))
        rows.append({
            "image_index": int(image_index),
            "image": image,
            "prediction": predicted,
            "contamination_by_value": contamination,
            "contamination": total,
            "clean": bool(total == 0),
        })
    if not rows:
        raise ValueError("chosen-image planning received no image")
    selected = min(rows, key=lambda row: (
        row["contamination"], row["image_index"]))
    return selected, rows


def control_limit(round_checks, activation_max, reply_bits=0):
    """Largest control satisfying every conservative affine-round check."""
    upper = int(activation_max)
    signed_limit = ((1 << (int(reply_bits) - 1)) - 1
                    if int(reply_bits) else None)
    normalized = []
    for check in round_checks:
        known = int(check["known_absmax"])
        coefficient = int(check["coefficient_abs_bound"])
        multiplicity = int(check["varied_input_l1_per_control"])
        if min(known, coefficient, multiplicity) < 0:
            raise ValueError("arithmetic envelope inputs must be nonnegative")
        if signed_limit is not None:
            slope = coefficient * multiplicity
            if known > signed_limit:
                local = 0
            elif slope:
                local = (signed_limit - known) // slope
            else:
                local = upper
            upper = min(upper, int(local))
        normalized.append({
            "round": str(check.get("round", "")),
            "known_absmax": known,
            "coefficient_abs_bound": coefficient,
            "varied_input_l1_per_control": multiplicity,
        })
    return {
        "U": int(max(0, upper)),
        "activation_max": int(activation_max),
        "reply_bits": int(reply_bits),
        "signed_limit": signed_limit,
        "round_checks": normalized,
        "admissible": bool(upper >= 1),
    }


def control_bank(maximum):
    maximum = int(maximum)
    if maximum < 1:
        return ()
    values = []
    exponent = 0
    while (1 << exponent) <= maximum:
        values.append(1 << exponent)
        exponent += 1
    values.append(maximum)
    return tuple(sorted(set(int(value) for value in values)))


def conservative_query_check(known, coefficient_bound, varied_inputs,
                             control, reply_bits):
    known = np.asarray(known, dtype=np.int64)
    varied_inputs = np.asarray(varied_inputs, dtype=np.int64)
    signed_limit = (1 << (int(reply_bits) - 1)) - 1
    bound = (int(np.abs(known).max())
             + int(coefficient_bound)
             * int(np.abs(varied_inputs).sum()) * int(control))
    return {"bound": int(bound), "limit": int(signed_limit),
            "success": bool(bound <= signed_limit)}


class FreshCarrierPool:
    """Reserve a distinct, unused carrier for each completed edge."""

    def __init__(self, rng, shape, minimum, maximum, used_digests=()):
        self.rng = rng
        self.shape = tuple(int(value) for value in shape)
        self.minimum = int(minimum)
        self.maximum = int(maximum)
        self.used = {str(value) for value in used_digests}
        self.records = []

    def reserve(self, edge_id, attempts=1024):
        for _attempt in range(int(attempts)):
            carrier = self.rng.integers(
                self.minimum, self.maximum + 1,
                size=self.shape, dtype=np.int64)
            digest = hashlib.sha256(
                np.ascontiguousarray(carrier).tobytes()).hexdigest()
            if digest in self.used:
                continue
            self.used.add(digest)
            record = {
                "edge_id": str(edge_id),
                "carrier": carrier,
                "carrier_sha256": digest,
                "reservation_index": len(self.records),
            }
            self.records.append(record)
            return record
        raise RuntimeError("fresh carrier reservation exhausted")


def fresh_verification_record(edge, reservation, maximum_control,
                              predictions, observations):
    controls = tuple(sorted(set((1, int(maximum_control)))))
    if set(int(value) for value in predictions) != set(controls):
        raise ValueError("fresh predictions do not cover {1,U}")
    if set(int(value) for value in observations) != set(controls):
        raise ValueError("fresh observations do not cover {1,U}")
    records = []
    for control in controls:
        predicted_counter = reply_counter(predictions[int(control)])
        observed_counter = reply_counter(observations[int(control)])
        records.append({
            "control": int(control),
            "predicted_counter": predicted_counter,
            "observed_counter": observed_counter,
            "success": bool(predicted_counter == observed_counter),
        })
    return {
        "edge_id": str(edge["edge_id"]),
        "carrier_sha256": str(reservation["carrier_sha256"]),
        "carrier_reservation_index": int(reservation["reservation_index"]),
        "controls": list(controls),
        "prediction_committed_before_query": True,
        "records": records,
        "success": bool(records and all(record["success"] for record in records)),
    }
