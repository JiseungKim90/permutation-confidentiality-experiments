#!/usr/bin/env python3
"""Verify fixed E2 denominators, isolation counters, and outcome class."""
import argparse
import json
import os
import sys


EXPECTED_RECORDS = {
    "resnet20": 29, "resnet32": 47, "resnet44": 65, "resnet56": 83}
EXPECTED_IMAGES = 10000
BINDING_KEYS = (
    "run_id", "checkpoint_sha256", "dataset_id",
    "configuration_hash", "code_commit")


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def positive_constant_sources(attacker_path):
    """Omitted sources with a positive public constant activation."""
    if not os.path.exists(attacker_path):
        return []
    attacker = read_json(attacker_path)
    found = []
    for record in attacker.get("records") or []:
        channels = record.get("dead_output_channels") or []
        values = record.get("dead_output_channel_constant_activation") or []
        for channel, value in zip(channels, values):
            if int(value) > 0:
                found.append((str(record.get("layer")), int(channel)))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=sorted(EXPECTED_RECORDS))
    parser.add_argument("extraction_result")
    parser.add_argument("--structural-result", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--checkpoint-sha256", default="")
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--configuration-hash", default="")
    parser.add_argument("--code-commit", default="")
    args = parser.parse_args()
    expected = EXPECTED_RECORDS[args.architecture]
    extraction = read_json(args.extraction_result)
    attacker = extraction.get("attacker") or {}
    evaluator = extraction.get("evaluator") or {}
    attacker_audit = attacker.get("attacker_view_audit")
    constant_sources = positive_constant_sources(os.path.join(
        os.path.dirname(os.path.abspath(args.extraction_result)),
        "attacker.json"))
    if constant_sources:
        # The extraction clone omits nonzero constant contributions; logits
        # are required only after completion, by the structural checks.
        exit_codes = extraction.get("process_exit_codes") or {}
        stage_checks = {
            "attacker_exit": exit_codes.get("attacker") == 0,
            "oracle_exit": exit_codes.get("oracle") == 0,
            "width_success": extraction.get("width_success") is True,
            "arithmetic_trace_success": (
                extraction.get("arithmetic_trace_success") is not False),
            "post_attack_expected_digest_match": (
                extraction.get("post_attack_expected_digest_match") is True),
            "structural_result_required": bool(args.structural_result),
        }
    else:
        stage_checks = {
            "success": extraction.get("success") is True,
            "identical_logit_vectors": evaluator.get(
                "identical_logit_vectors") == EXPECTED_IMAGES,
        }
    extraction_checks = dict(stage_checks)
    extraction_checks.update({
        "model_arch": extraction.get("model_arch") == args.architecture,
        "certified_records": attacker.get("client_certified_records") == expected,
        "records_total": attacker.get("records_total") == expected,
        "evaluation_images": evaluator.get("n_images") == EXPECTED_IMAGES,
        "attacker_forbidden_open_attempts": attacker.get("forbidden_open_attempts") == 0,
        "attacker_view_audit_present": isinstance(attacker_audit, dict),
        "private_config_keys": bool(
            isinstance(attacker_audit, dict)
            and attacker_audit.get("private_config_keys_present") == []),
        "private_environment_keys": bool(
            isinstance(attacker_audit, dict)
            and attacker_audit.get("private_environment_keys_present") == []),
    })
    extraction_pass = all(extraction_checks.values())
    structural = None
    structural_checks = None
    structural_successful = None
    structural_kind = None
    structural_complete = False
    if args.structural_result:
        structural = read_json(args.structural_result)
        structural_kind = structural.get("schema")
        structural_evaluator = structural.get("evaluator") or {}
        structural_attacker = structural.get("attacker") or {}
        structural_audit = structural_attacker.get("attacker_view_audit")
        structural_complete = bool(
            structural.get("status") == "complete"
            and structural_evaluator.get("status") == "complete")
        certificate = structural_evaluator.get("structural_certificate") or {}
        structural_successful = certificate.get("parameter_records_successful")
        structural_checks = {
            "model_arch": structural.get("model_arch") == args.architecture,
            "parameter_records_checked": certificate.get(
                "parameter_records_checked") == expected,
            "parameter_records_successful": structural_successful == expected,
            "identical_logit_vectors": structural_evaluator.get(
                "identical_logit_vectors") == EXPECTED_IMAGES,
            "evaluation_images": structural_evaluator.get("n_images") == EXPECTED_IMAGES,
            "attacker_forbidden_open_attempts": structural_attacker.get(
                "forbidden_open_attempts") == 0,
            "attacker_view_audit_present": isinstance(structural_audit, dict),
            "private_config_keys": bool(
                isinstance(structural_audit, dict)
                and structural_audit.get("private_config_keys_present") == []),
            "private_environment_keys": bool(
                isinstance(structural_audit, dict)
                and structural_audit.get("private_environment_keys_present") == []),
        }
    expected_binding = {
        "run_id": args.run_id,
        "checkpoint_sha256": args.checkpoint_sha256.lower(),
        "dataset_id": args.dataset_id,
        "configuration_hash": args.configuration_hash.lower(),
        "code_commit": args.code_commit,
    }
    binding_checks = {}
    for key in BINDING_KEYS:
        extraction_value = extraction.get(key)
        structural_value = structural.get(key) if structural is not None else extraction_value
        expected_value = expected_binding[key]
        binding_checks[key] = bool(
            extraction_value
            and structural_value == extraction_value
            and (not expected_value or extraction_value == expected_value))
    def nested_binding_matches(value):
        return bool(isinstance(value, dict) and all(
            value.get(key) == extraction.get(key) for key in BINDING_KEYS))

    for name in ("attacker", "oracle", "evaluator"):
        binding_checks["extraction_" + name] = nested_binding_matches(
            extraction.get(name))
    if structural is not None:
        binding_checks["structural_evaluator"] = nested_binding_matches(
            structural.get("evaluator"))
        for name in ("attacker", "oracle"):
            if name in structural:
                binding_checks["structural_" + name] = nested_binding_matches(
                    structural.get(name))
    binding_pass = all(binding_checks.values())
    if not binding_pass or not extraction_pass:
        outcome = "d_time_box_or_unresolved_failure"
    elif structural_checks is None:
        outcome = "a_extraction_records_and_logits"
    elif (structural_complete and structural.get("success") is True
            and structural_successful == expected
            and all(structural_checks.values())):
        outcome = "b_strict_structural_full"
    elif (structural_complete and isinstance(structural_successful, int)
            and 0 <= structural_successful < expected
            and all(value for key, value in structural_checks.items()
                    if key != "parameter_records_successful")):
        outcome = "c_structural_partial_tied_classes"
    else:
        outcome = "d_time_box_or_unresolved_failure"
    report = {
        **{key: extraction.get(key) for key in BINDING_KEYS},
        "schema": "p050-e2-verification-v2",
        "architecture": args.architecture,
        "expected_records": expected,
        "expected_images": EXPECTED_IMAGES,
        "extraction_checks": extraction_checks,
        "positive_constant_sources": [list(item) for item in constant_sources],
        "binding_checks": binding_checks,
        "run_binding": {key: extraction.get(key) for key in BINDING_KEYS},
        "structural_checks": structural_checks,
        "structural_result_schema": structural_kind,
        "outcome_class": outcome,
        "pass": outcome == "b_strict_structural_full",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
